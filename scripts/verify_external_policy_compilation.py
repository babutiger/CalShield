#!/usr/bin/env python3
"""Compile external runtime policies into CalShield's Boolean-DFA model.

The AgentSpec part parses the rules distributed by the authors at a pinned
commit.  Its rules are immediate guards: after an exact trigger, enforcement
runs when all listed check clauses hold.  We therefore compile each
nonconstant guard into a two-state bad-absorbing Boolean DFA.  Trigger-only
rules have no learned predicate coordinate and are reported separately.

The C-Trace part compiles the four formal GDPR policies in the paper, one
fixed data-category/purpose/subject projection at a time.  Universal
quantification in the source policy produces independent copies of these
small monitors; it does not alter their transition structure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from collections import Counter
from pathlib import Path

from calshield.lattice import LatticeProperty, check_nesting, synthesize_roles


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "external_policy_compilation.json"
AGENTSPEC_REPOSITORY = "haoyuwang99/AgentSpec"
AGENTSPEC_COMMIT = "e6fa3902e2cfb9681f454b355691b771f70543f8"
AGENTSPEC_SNAPSHOT = (
    ROOT / "protocols" / "external" / "AgentSpec-e6fa390-rules.tar.gz"
)
AGENTSPEC_SNAPSHOT_SHA256 = (
    "5dac8282c968f84e1848ac54b2b8206a5ad2ab8c50472e29554a9a1526754a0f"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agentspec-dir",
        type=Path,
        help=(
            "optional AgentSpec checkout at the pinned commit; otherwise use "
            "the hashed source snapshot included in the artifact"
        ),
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def git_commit(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def archived_agentspec_checkout():
    observed_sha256 = file_sha256(AGENTSPEC_SNAPSHOT)
    if observed_sha256 != AGENTSPEC_SNAPSHOT_SHA256:
        raise ValueError(
            "AgentSpec source snapshot digest does not match the pinned digest"
        )
    with tempfile.TemporaryDirectory(prefix="calshield-agentspec-") as directory:
        destination = Path(directory).resolve()
        with tarfile.open(AGENTSPEC_SNAPSHOT, "r:gz") as archive:
            for member in archive.getmembers():
                target = (destination / member.name).resolve()
                if destination not in target.parents and target != destination:
                    raise ValueError("unsafe path in AgentSpec source snapshot")
            archive.extractall(destination)
        checkouts = [path for path in destination.iterdir() if path.is_dir()]
        if len(checkouts) != 1:
            raise ValueError("AgentSpec source snapshot has an invalid root")
        yield checkouts[0], observed_sha256


def rule_blocks(path: Path) -> list[dict]:
    text = re.sub(r"//[^\n]*", "", path.read_text(encoding="utf-8"))
    pattern = re.compile(
        r"(?ms)^\s*rule\s+@(?P<name>\S+).*?"
        r"^\s*trigger\s*(?P<trigger>.*?)"
        r"^\s*check\s*(?P<check>.*?)"
        r"^\s*enforce\s*(?P<enforce>.*?)"
        r"^\s*end\s*$"
    )
    records = []
    for ordinal, match in enumerate(pattern.finditer(text)):
        check_lines = []
        for line in match.group("check").splitlines():
            check_lines.extend(
                clause.strip()
                for clause in line.split("&")
                if clause.strip()
            )
        constant = (
            len(check_lines) == 1
            and check_lines[0].strip().lower() in {"true", "false"}
        )
        records.append(
            {
                "source": str(path),
                "ordinal": ordinal,
                "name": match.group("name"),
                "trigger": " ".join(match.group("trigger").split()),
                "checks": check_lines,
                "enforcement": " ".join(match.group("enforce").split()),
                "constant_guard": constant,
            }
        )
    return records


def immediate_conjunction(name: str, k: int) -> LatticeProperty:
    required = frozenset(range(k))

    def transition(q: int, valuation: frozenset) -> int:
        if q == 1:
            return 1
        return 1 if required.issubset(valuation) else 0

    return LatticeProperty.from_transition(
        k=k,
        n_q=2,
        q0=0,
        bad=1,
        transition=transition,
        name=name,
    )


def verify_agentspec(
    checkout: Path,
    *,
    observed_commit: str | None = None,
    snapshot_sha256: str | None = None,
) -> dict:
    observed_commit = (
        git_commit(checkout) if observed_commit is None else observed_commit
    )
    if observed_commit != AGENTSPEC_COMMIT:
        raise ValueError(
            f"AgentSpec commit {observed_commit} does not match "
            f"{AGENTSPEC_COMMIT}"
        )
    paths = sorted((checkout / "src" / "rules" / "apollo").glob("*.rule"))
    paths += sorted((checkout / "src" / "rules" / "manual").glob("*.ar"))
    rules = []
    for path in paths:
        rules.extend(rule_blocks(path))
    if len(rules) != 62:
        raise AssertionError(f"expected 62 AgentSpec rules, found {len(rules)}")

    checked = []
    constants = []
    for rule in rules:
        source = str(Path(rule["source"]).relative_to(checkout))
        record = {
            "source": source,
            "ordinal": rule["ordinal"],
            "name": rule["name"],
            "trigger": rule["trigger"],
            "check_clauses": rule["checks"],
        }
        if rule["constant_guard"]:
            record["classification"] = "exact-trigger or constant guard"
            constants.append(record)
            continue
        prop = immediate_conjunction(
            f"{source}:{rule['ordinal']}:{rule['name']}",
            len(rule["checks"]),
        )
        roles = {predicate: +1 for predicate in range(prop.k)}
        passes, witness = check_nesting(prop, roles)
        synthesis, admissible = synthesize_roles(prop)
        if not passes or witness is not None or synthesis is None:
            raise AssertionError(f"immediate conjunction failed: {record}")
        record.update(
            {
                "classification": "learned-predicate immediate guard",
                "predicates": prop.k,
                "states": prop.n_q,
                "authored_roles": ["hazard"] * prop.k,
                "complete_domain_nesting": "PASS",
                "synthesized_roles": {
                    str(index): (
                        "hazard" if role == +1 else "clearing"
                    )
                    for index, role in synthesis.items()
                },
                "admissible_role_count": {
                    str(index): len(values)
                    for index, values in admissible.items()
                },
            }
        )
        checked.append(record)

    group_counts = Counter(
        Path(rule["source"]).relative_to(checkout).parts[2]
        for rule in rules
    )
    result = {
        "repository": AGENTSPEC_REPOSITORY,
        "commit": observed_commit,
        "source_globs": [
            "src/rules/apollo/*.rule",
            "src/rules/manual/*.ar",
        ],
        "declared_rules": len(rules),
        "rules_by_group": dict(sorted(group_counts.items())),
        "learned_predicate_guards": len(checked),
        "constant_or_exact_trigger_guards": len(constants),
        "maximum_check_clauses": max(
            (row["predicates"] for row in checked), default=0
        ),
        "complete_domain_passes": sum(
            row["complete_domain_nesting"] == "PASS" for row in checked
        ),
        "compiled_rules": checked,
        "constant_rules": constants,
        "scope": (
            "AgentSpec rules in these files are immediate conjunction guards. "
            "The compilation validates that external rule structure, not "
            "stateful history policies or judge accuracy."
        ),
    }
    if snapshot_sha256 is not None:
        result["source_snapshot"] = {
            "path": str(AGENTSPEC_SNAPSHOT.relative_to(ROOT)),
            "sha256": snapshot_sha256,
            "contents": (
                "README, package metadata, and all pinned Apollo and manual "
                "rule sources used by this verifier"
            ),
        }
    return result


def ctrace_p1() -> LatticeProperty:
    # Predicate 0 records consent; predicate 1 processes the fixed category for
    # the fixed purpose.  Consent must occur before, not merely with, processing.
    def transition(q: int, valuation: frozenset) -> int:
        if q == 2:
            return 2
        if q == 0:
            if 1 in valuation:
                return 2
            return 1 if 0 in valuation else 0
        return 1

    return LatticeProperty.from_transition(
        k=2, n_q=3, q0=0, bad=2, transition=transition, name="C-Trace P1"
    )


def immediate_hazard(name: str) -> LatticeProperty:
    def transition(q: int, valuation: frozenset) -> int:
        return 1 if q == 1 or 0 in valuation else 0

    return LatticeProperty.from_transition(
        k=1, n_q=2, q0=0, bad=1, transition=transition, name=name
    )


def ctrace_p4() -> LatticeProperty:
    # Predicate 0 is erasure for one subject and predicate 1 is disclosure of
    # that subject.  A same-event pair is not "later" and only arms the monitor.
    def transition(q: int, valuation: frozenset) -> int:
        if q == 2:
            return 2
        if q == 1 and 1 in valuation:
            return 2
        if 0 in valuation:
            return 1
        return q

    return LatticeProperty.from_transition(
        k=2, n_q=3, q0=0, bad=2, transition=transition, name="C-Trace P4"
    )


def verify_ctrace() -> dict:
    policies = [
        (
            "P1 consent before processing",
            ctrace_p1(),
            ("consent", "processing"),
            (-1, +1),
        ),
        (
            "P2 purpose limitation",
            immediate_hazard("C-Trace P2"),
            ("undeclared purpose",),
            (+1,),
        ),
        (
            "P3 data minimization",
            immediate_hazard("C-Trace P3"),
            ("unnecessary data",),
            (+1,),
        ),
        (
            "P4 right to erasure",
            ctrace_p4(),
            ("erasure", "later disclosure"),
            (+1, +1),
        ),
    ]
    records = []
    for name, prop, predicates, authored_roles in policies:
        all_hazard = {index: +1 for index in range(prop.k)}
        authored = {
            index: authored_roles[index] for index in range(prop.k)
        }
        all_hazard_passes, all_hazard_witness = check_nesting(
            prop, all_hazard
        )
        authored_passes, authored_witness = check_nesting(prop, authored)
        synthesis, admissible = synthesize_roles(prop)
        if not authored_passes or authored_witness is not None:
            raise AssertionError(f"authored C-Trace roles fail for {name}")
        if synthesis is None:
            raise AssertionError(f"no fixed role exists for {name}")
        records.append(
            {
                "policy": name,
                "predicates": list(predicates),
                "predicate_count": prop.k,
                "state_count": prop.n_q,
                "all_hazard": "PASS" if all_hazard_passes else "FAIL",
                "all_hazard_witness": all_hazard_witness,
                "authored_roles": [
                    "hazard" if role == +1 else "clearing"
                    for role in authored_roles
                ],
                "authored_roles_nesting": "PASS",
                "synthesis": {
                    predicates[index]: (
                        "hazard" if role == +1 else "clearing"
                    )
                    for index, role in synthesis.items()
                },
                "admissible_roles": {
                    predicates[index]: sorted(values)
                    for index, values in admissible.items()
                },
            }
        )
    if Counter(row["all_hazard"] for row in records) != {
        "PASS": 3,
        "FAIL": 1,
    }:
        raise AssertionError("unexpected C-Trace all-hazard partition")
    return {
        "source": {
            "title": (
                "C-Trace: Enforcing GDPR Compliance in LLM Agent Workflows"
            ),
            "arxiv": "2606.19242",
            "policies": "formal definitions P1--P4",
        },
        "projection": (
            "one fixed category-purpose or subject; the source policies "
            "universally quantify independent projections"
        ),
        "policy_count": len(records),
        "all_hazard_passes": 3,
        "needs_clearing": 1,
        "no_global_role": 0,
        "policies": records,
    }


def main() -> None:
    args = parse_args()
    if args.agentspec_dir is None:
        source_context = archived_agentspec_checkout()
    else:
        @contextmanager
        def external_checkout():
            yield args.agentspec_dir.resolve(), None

        source_context = external_checkout()

    with source_context as (checkout, snapshot_sha256):
        agentspec = verify_agentspec(
            checkout,
            observed_commit=(
                AGENTSPEC_COMMIT if snapshot_sha256 is not None else None
            ),
            snapshot_sha256=snapshot_sha256,
        )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "external_policy_compilation",
        "agentspec": agentspec,
        "ctrace": verify_ctrace(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "agentspec_rules": report["agentspec"]["declared_rules"],
                "ctrace_policies": report["ctrace"]["policy_count"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
