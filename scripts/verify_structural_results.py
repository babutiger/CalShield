#!/usr/bin/env python3
"""Export and verify every policy, fixed role assignment, and failure witness."""

from __future__ import annotations

import itertools
import json
from collections import Counter, deque
from pathlib import Path

from calshield.lattice import (
    LatticeProperty,
    check_nesting as check_lattice_nesting,
    powerset,
    synthesize_roles as synthesize_lattice_roles,
)
from calshield.nesting import (
    check_nesting as check_categorical_nesting,
    synthesize_roles as synthesize_categorical_roles,
)
from calshield.specifications import CORPUS, within_event_order


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "structural_verification.json"


def run_word(prop, word, start=None):
    state = prop.q0 if start is None else start
    reached_bad = state == prop.bad
    for valuation in word:
        state = prop.step_val(state, valuation)
        reached_bad = reached_bad or state == prop.bad
    return state, reached_bad


def independent_prefix_distance(prop, target):
    """Independently reconstruct the shortest q0-to-target valuation distance."""
    if target == prop.q0:
        return 0
    valuations = powerset(prop.k)
    queue = deque([(prop.q0, 0)])
    seen = {prop.q0}
    while queue:
        state, distance = queue.popleft()
        for valuation in valuations:
            successor = prop.step_val(state, valuation)
            if successor == target:
                return distance + 1
            if successor not in seen:
                seen.add(successor)
                queue.append((successor, distance + 1))
    return None


def independent_separator_distance(prop, left, right):
    """Shortest suffix making the left path bad but not the right path."""
    if left == prop.bad and right != prop.bad:
        return 0
    valuations = powerset(prop.k)
    queue = deque([((left, right), 0)])
    seen = {(left, right)}
    while queue:
        (left_state, right_state), distance = queue.popleft()
        for valuation in valuations:
            left_next = prop.step_val(left_state, valuation)
            right_next = prop.step_val(right_state, valuation)
            if left_next == prop.bad and right_next != prop.bad:
                return distance + 1
            pair = (left_next, right_next)
            if pair not in seen:
                seen.add(pair)
                queue.append((pair, distance + 1))
    return None


def verify_witness(prop, roles, witness):
    state = int(witness["q"])
    prefix = witness["prefix"]
    left, right = witness["cover"]
    suffix = witness["u"]
    prefix_state, prefix_bad = run_word(prop, prefix)
    left_successor = prop.step_val(state, left)
    right_successor = prop.step_val(state, right)
    _, left_bad = run_word(prop, suffix, left_successor)
    _, right_bad = run_word(prop, suffix, right_successor)
    changed = set(left) ^ set(right)
    if len(changed) != 1:
        raise AssertionError("a cover must change one predicate")
    predicate = next(iter(changed))
    added = predicate in set(right)
    valid_cover = (added and roles[predicate] == 1) or (
        not added and roles[predicate] == -1
    )
    prefix_distance = independent_prefix_distance(prop, state)
    separator_distance = independent_separator_distance(
        prop, left_successor, right_successor
    )
    checks = {
        "reachable_state": prefix_state == state and not prefix_bad,
        "shortest_reaching_prefix": prefix_distance == len(prefix),
        "valid_cover": valid_cover,
        "left_transition": left_successor == int(witness["delta_qa"]),
        "right_transition": right_successor == int(witness["delta_qb"]),
        "separating_suffix": left_bad and not right_bad,
        "shortest_separating_suffix": separator_distance == len(suffix),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return checks


def role_names(bits, predicate_names):
    return {
        predicate_names[index]: "hazard" if bits[index] == 1 else "clearing"
        for index in range(len(bits))
    }


def main():
    saved = json.loads((ROOT / "results" / "structural_suite.json").read_text())
    saved_by_name = {row["spec"]: row for row in saved}
    class_counts = Counter()
    policies = []
    total_assignments = total_failures = formulation_agreements = 0

    for name, (builder, predicate_names, declared_class) in CORPUS.items():
        base = builder()
        order = within_event_order(name, base.k)
        prop = LatticeProperty.from_property(base, order=order)
        transitions = {
            str(state): {
                ",".join(map(str, sorted(valuation))) or "empty":
                prop.step_val(state, valuation)
                for valuation in powerset(prop.k)
            }
            for state in range(prop.n_q)
        }
        assignments = []
        passing = []
        for bits in itertools.product((1, -1), repeat=prop.k):
            total_assignments += 1
            roles = {index: bits[index] for index in range(prop.k)}
            passed, witness = check_lattice_nesting(prop, roles)
            categorical_passed, _ = check_categorical_nesting(base, roles)
            if categorical_passed != passed:
                raise AssertionError(
                    {
                        "spec": name,
                        "roles": roles,
                        "categorical": categorical_passed,
                        "lattice": passed,
                    }
                )
            formulation_agreements += 1
            record = {
                "roles": role_names(bits, predicate_names),
                "passes": passed,
                "categorical_passes": categorical_passed,
            }
            if passed:
                passing.append(roles)
            else:
                total_failures += 1
                record["witness"] = witness
                record["witness_checks"] = verify_witness(prop, roles, witness)
            assignments.append(record)

        all_hazard, _ = check_lattice_nesting(
            prop, {index: 1 for index in range(prop.k)}
        )
        categorical_all_hazard, _ = check_categorical_nesting(
            base, {index: 1 for index in range(base.k)}
        )
        if categorical_all_hazard != all_hazard:
            raise AssertionError(f"all-hazard formulation mismatch for {name}")
        synthesized, admissible = synthesize_lattice_roles(prop)
        categorical_synthesized, _ = synthesize_categorical_roles(base)
        if synthesized is None:
            machine_class = "no_global_polarity"
        elif all_hazard:
            machine_class = "all_hazard"
        else:
            machine_class = "needs_clearing"
        if categorical_synthesized is None:
            categorical_class = "no_global_polarity"
        elif categorical_all_hazard:
            categorical_class = "all_hazard"
        else:
            categorical_class = "needs_clearing"
        if categorical_class != machine_class:
            raise AssertionError(f"synthesis formulation mismatch for {name}")
        if machine_class != declared_class:
            raise AssertionError(f"class mismatch for {name}")
        if machine_class != saved_by_name[name]["machine_class"]:
            raise AssertionError(f"saved categorical mismatch for {name}")
        if machine_class != saved_by_name[name]["machine_class_lattice"]:
            raise AssertionError(f"saved-result mismatch for {name}")
        class_counts[machine_class] += 1
        policies.append(
            {
                "name": name,
                "states": base.n_q,
                "initial_state": base.q0,
                "bad_state": base.bad,
                "predicate_names": predicate_names,
                "within_event_order": [
                    predicate_names[index] for index in order
                ],
                "transition_table": transitions,
                "class": machine_class,
                "synthesized_roles": None
                if synthesized is None
                else {
                    predicate_names[index]:
                    "hazard" if synthesized[index] == 1 else "clearing"
                    for index in range(prop.k)
                },
                "admissible_roles": {
                    predicate_names[index]: sorted(admissible[index])
                    for index in range(prop.k)
                },
                "assignments": assignments,
            }
        )

    expected_classes = Counter(
        {"all_hazard": 6, "needs_clearing": 6, "no_global_polarity": 3}
    )
    if class_counts != expected_classes:
        raise AssertionError(class_counts)
    if total_assignments != 64 or total_failures != 52:
        raise AssertionError((total_assignments, total_failures))
    if formulation_agreements != total_assignments:
        raise AssertionError((formulation_agreements, total_assignments))

    report = {
        "status": "PASS",
        "policy_count": len(policies),
        "role_assignments_checked": total_assignments,
        "categorical_lattice_assignment_agreements": formulation_agreements,
        "failed_assignments_with_verified_witnesses": total_failures,
        "class_counts": dict(class_counts),
        "policies": policies,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in report if key != "policies"}))


if __name__ == "__main__":
    main()
