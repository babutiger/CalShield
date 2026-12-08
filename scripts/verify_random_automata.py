#!/usr/bin/env python3
"""Verify factorized role analysis on seeded random automata.

This executable counterpart to the randomized unit test expands every fixed
role assignment, compares it with the factorized admissible-role product, and
exports the seed, generated-domain counts, source hashes, and boundary-case
outcomes used by the supplementary material.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from calshield.lattice import (
    LatticeProperty,
    analyze_role_directions,
    check_nesting,
    synthesize_roles,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "random_automata_verification.json"
SEED = 20260725
RANDOM_AUTOMATA = 400


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def exhaustive_assignments(prop: LatticeProperty) -> set[tuple[int, ...]]:
    passing = set()
    for roles in itertools.product((+1, -1), repeat=prop.k):
        role_map = {predicate: roles[predicate] for predicate in range(prop.k)}
        if check_nesting(prop, role_map)[0]:
            passing.add(tuple(roles))
    return passing


def factorized_assignments(prop: LatticeProperty) -> set[tuple[int, ...]]:
    analysis = analyze_role_directions(prop)
    admissible = []
    for predicate in range(prop.k):
        roles = []
        if analysis[predicate]["hazard"]["passes"]:
            roles.append(+1)
        if analysis[predicate]["clearing"]["passes"]:
            roles.append(-1)
        admissible.append(roles)
    return set(itertools.product(*admissible))


def replay_witness(
    prop: LatticeProperty, roles: dict[int, int], witness: dict
) -> bool:
    state = prop.q0
    for valuation in witness["prefix"]:
        state = prop.step_val(state, valuation)
    if state != witness["q"]:
        return False
    left_valuation, right_valuation = witness["cover"]
    changed = set(left_valuation) ^ set(right_valuation)
    if len(changed) != 1:
        return False
    predicate = next(iter(changed))
    added = predicate in set(right_valuation)
    if (added and roles[predicate] != +1) or (
        not added and roles[predicate] != -1
    ):
        return False
    left = prop.step_val(state, left_valuation)
    right = prop.step_val(state, right_valuation)
    if left != witness["delta_qa"] or right != witness["delta_qb"]:
        return False
    for valuation in witness["u"]:
        left = prop.step_val(left, valuation)
        right = prop.step_val(right, valuation)
    return left == prop.bad and right != prop.bad


def boundary_cases() -> list[dict]:
    both = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: state,
        name="both_directions",
    )
    hazard_only = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or valuation else 0
        ),
        name="hazard_only",
    )
    clearing_only = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or not valuation else 0
        ),
        name="clearing_only",
    )

    def conflict_transition(state: int, valuation: frozenset) -> int:
        if state == 2:
            return 2
        for predicate in sorted(valuation):
            if predicate == 0:
                state = 1 - state
            elif predicate == 1 and state == 1:
                return 2
        return state

    neither = LatticeProperty.from_transition(
        k=2,
        n_q=3,
        q0=0,
        bad=2,
        transition=conflict_transition,
        name="neither_direction",
    )
    specifications = (
        (both, 0, True, True),
        (hazard_only, 0, True, False),
        (clearing_only, 0, False, True),
        (neither, 0, False, False),
    )
    records = []
    for prop, predicate, expected_hazard, expected_clearing in specifications:
        analysis = analyze_role_directions(prop)[predicate]
        observed = {
            "hazard": bool(analysis["hazard"]["passes"]),
            "clearing": bool(analysis["clearing"]["passes"]),
        }
        expected = {
            "hazard": expected_hazard,
            "clearing": expected_clearing,
        }
        if observed != expected:
            raise AssertionError((prop.name, observed, expected))
        witness_checks = {}
        for role_name, role in (("hazard", +1), ("clearing", -1)):
            witness = analysis[role_name]["witness"]
            if observed[role_name]:
                if witness is not None:
                    raise AssertionError("a passing direction returned a witness")
                witness_checks[role_name] = "not_applicable"
            else:
                roles = {
                    index: role if index == predicate else +1
                    for index in range(prop.k)
                }
                if witness is None or not replay_witness(prop, roles, witness):
                    raise AssertionError("a failed direction lacked a valid witness")
                witness_checks[role_name] = "replayed"
        records.append(
            {
                "case": prop.name,
                "predicate": predicate,
                "expected": expected,
                "observed": observed,
                "witness_checks": witness_checks,
            }
        )
    return records


def main() -> None:
    rng = np.random.default_rng(SEED)
    predicate_counts: Counter[int] = Counter()
    state_counts: Counter[int] = Counter()
    assignments_checked = 0
    passing_assignments = 0

    for _ in range(RANDOM_AUTOMATA):
        predicate_count = int(rng.integers(1, 5))
        state_count = int(rng.integers(2, 6))
        bad = state_count - 1
        table = {}
        for state in range(state_count):
            for mask in range(1 << predicate_count):
                valuation = frozenset(
                    predicate
                    for predicate in range(predicate_count)
                    if mask & (1 << predicate)
                )
                table[(state, valuation)] = (
                    bad if state == bad else int(rng.integers(state_count))
                )
        prop = LatticeProperty.from_transition(
            k=predicate_count,
            n_q=state_count,
            q0=0,
            bad=bad,
            transition=lambda state, valuation, table=table: table[
                (state, valuation)
            ],
            name="seeded_random",
        )
        exhaustive = exhaustive_assignments(prop)
        factorized = factorized_assignments(prop)
        if factorized != exhaustive:
            raise AssertionError(
                {
                    "predicate_count": predicate_count,
                    "state_count": state_count,
                    "exhaustive": sorted(exhaustive),
                    "factorized": sorted(factorized),
                }
            )
        synthesized, _ = synthesize_roles(prop)
        if (synthesized is None) != (not exhaustive):
            raise AssertionError("synthesis and exhaustive feasibility disagree")
        predicate_counts[predicate_count] += 1
        state_counts[state_count] += 1
        assignments_checked += 2**predicate_count
        passing_assignments += len(exhaustive)

    boundaries = boundary_cases()
    source_paths = (
        Path(__file__).resolve(),
        ROOT / "src" / "calshield" / "lattice.py",
        ROOT / "tests" / "test_role_factorization.py",
    )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "seeded_random_role_factorization_verification",
        "configuration": {
            "seed": SEED,
            "random_automata": RANDOM_AUTOMATA,
            "predicate_count_range": [1, 4],
            "state_count_range": [2, 5],
            "bad_state_absorbing": True,
            "comparison": (
                "complete fixed-role enumeration versus the Cartesian product "
                "of per-predicate admissible roles"
            ),
        },
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in source_paths
        },
        "random_automata_checked": RANDOM_AUTOMATA,
        "fixed_role_assignments_checked": assignments_checked,
        "passing_assignments_observed": passing_assignments,
        "predicate_count_histogram": {
            str(key): predicate_counts[key] for key in sorted(predicate_counts)
        },
        "state_count_histogram": {
            str(key): state_counts[key] for key in sorted(state_counts)
        },
        "passing_assignment_set_agreements": RANDOM_AUTOMATA,
        "boundary_cases": boundaries,
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "random_automata": RANDOM_AUTOMATA,
                "fixed_role_assignments": assignments_checked,
                "boundary_cases": len(boundaries),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
