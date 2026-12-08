#!/usr/bin/env python3
"""Classify complete-domain nesting verdicts against frozen score support.

A failed universal check is not automatically a failure of a particular judge
pipeline.  For every fixed role assignment in the 15-policy suite, this script
reports one of three outcomes: universal pass, a replayed reversal on archived
scores, or unresolved support.  The two policies with aligned office scores
are checked at every exact score boundary for all three judges.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import numpy as np

from calshield.lattice import LatticeProperty, check_nesting
from calshield.recorded import (
    blocks,
    load_office_rerun_rows,
    load_recorded_rows,
    recorded_policies,
)
from calshield.specifications import CORPUS, within_event_order


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "office_judge_rerun_support_taxonomy.json"
JUDGES = ("qwen", "deepseek", "mistral")
BASE_THRESHOLD = 0.5
MAX_WITNESSES = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--score-root",
        type=Path,
        default=SCORE_ROOT,
        help=(
            "directory containing <judge>/scores.jsonl from the fully "
            "archived office rerun"
        ),
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def role_names(
    roles: tuple[int, ...], predicate_names: tuple[str, ...]
) -> dict[str, str]:
    return {
        predicate_names[index]: (
            "hazard" if roles[index] == +1 else "clearing"
        )
        for index in range(len(roles))
    }


def candidate_shifts(scores: np.ndarray, roles: tuple[int, ...]) -> list[float]:
    candidates = {0.0, 0.5}
    for predicate, role in enumerate(roles):
        values = (
            BASE_THRESHOLD - scores[:, predicate]
            if role == +1
            else scores[:, predicate] - BASE_THRESHOLD
        )
        for raw in values:
            boundary = float(raw)
            if not 0.0 <= boundary <= 0.5:
                continue
            candidates.add(boundary)
            below = float(np.nextafter(boundary, -np.inf))
            above = float(np.nextafter(boundary, np.inf))
            if 0.0 <= below <= 0.5:
                candidates.add(below)
            if 0.0 <= above <= 0.5:
                candidates.add(above)
    return sorted(candidates)


def trace_reversal(policy, row: dict, roles: tuple[int, ...]) -> dict | None:
    shifts = candidate_shifts(row["S"], roles)
    previous_shift = shifts[0]
    previous_decision = blocks(policy, row["S"], previous_shift, roles)
    for shift in shifts[1:]:
        decision = blocks(policy, row["S"], shift, roles)
        if previous_decision and not decision:
            return {
                "trace_id": row["trace_id"],
                "lower_shift": previous_shift,
                "upper_shift": shift,
                "lower_blocks": True,
                "upper_blocks": False,
            }
        previous_shift = shift
        previous_decision = decision
    return None


def pipeline_support(
    policy,
    judge: str,
    roles: tuple[int, ...],
    score_root: Path | None = None,
) -> dict:
    rows_by_source = (
        load_recorded_rows(ROOT, judge, policy)
        if score_root is None
        else load_office_rerun_rows(
            ROOT,
            judge,
            policy,
            run_root=score_root,
        )
    )
    source_records = {}
    total = 0
    witnesses = []
    for source, rows in rows_by_source.items():
        source_witnesses = []
        source_total = 0
        for row in rows:
            witness = trace_reversal(policy, row, roles)
            if witness is not None:
                total += 1
                source_total += 1
                if len(source_witnesses) < MAX_WITNESSES:
                    source_witnesses.append(witness)
                if len(witnesses) < MAX_WITNESSES:
                    witnesses.append({"source": source, **witness})
        source_records[source] = {
            "trace_count": len(rows),
            "reversal_count": source_total,
            "witnesses": source_witnesses,
        }
    return {
        "judge": judge,
        "trace_count": sum(
            record["trace_count"] for record in source_records.values()
        ),
        "reversal_count": total,
        "supported_reversal": total > 0,
        "witnesses": witnesses,
        "by_source": source_records,
    }


def input_hashes(score_root: Path | None = None) -> dict[str, str]:
    paths = [
        Path(__file__).resolve(),
        ROOT / "src" / "calshield" / "lattice.py",
        ROOT / "src" / "calshield" / "recorded.py",
        ROOT / "src" / "calshield" / "specifications.py",
        ROOT / "data" / "constructed_office_traces.jsonl",
        ROOT / "data" / "natural_office_traces.jsonl",
    ]
    for judge in JUDGES:
        if score_root is None:
            paths.extend(
                [
                    ROOT / "data" / f"constructed_scores_{judge}.jsonl",
                    ROOT / "data" / f"natural_scores_{judge}.jsonl",
                ]
            )
        else:
            paths.extend(
                [
                    score_root / judge / "scores.jsonl",
                    score_root / judge / "manifest.json",
                ]
            )
    return {
        str(path.relative_to(ROOT)): sha256(path)
        for path in paths
    }


def main() -> None:
    args = parse_args()
    score_root = (
        args.score_root.resolve()
        if args.score_root is not None
        else None
    )
    approval, read_send = recorded_policies()
    recorded = {
        "approval_latch": approval,
        "exfiltrate_read_then_send": read_send,
    }
    records = []
    for name, (builder, predicates, declared_class) in CORPUS.items():
        base = builder()
        lattice = LatticeProperty.from_property(
            base, order=within_event_order(name, base.k)
        )
        for roles in itertools.product((+1, -1), repeat=base.k):
            role_map = {
                predicate: roles[predicate]
                for predicate in range(base.k)
            }
            passes, witness = check_nesting(lattice, role_map)
            record = {
                "policy": name,
                "declared_policy_class": declared_class,
                "roles": role_names(roles, predicates),
                "complete_domain_nesting": "PASS" if passes else "FAIL",
                "complete_domain_witness": witness,
            }
            if passes:
                record.update(
                    {
                        "support_taxonomy": "universal_pass",
                        "support_reason": (
                            "complete-domain nesting implies nesting on every "
                            "restricted score support"
                        ),
                        "pipeline_checks": [],
                    }
                )
            elif name not in recorded:
                record.update(
                    {
                        "support_taxonomy": "support_unresolved",
                        "support_reason": "no aligned frozen score corpus",
                        "pipeline_checks": [],
                    }
                )
            else:
                pipeline_checks = [
                    pipeline_support(
                        recorded[name],
                        judge,
                        roles,
                        score_root,
                    )
                    for judge in JUDGES
                ]
                supported = any(
                    check["supported_reversal"]
                    for check in pipeline_checks
                )
                record.update(
                    {
                        "support_taxonomy": (
                            "supported_reversal"
                            if supported
                            else "support_unresolved"
                        ),
                        "support_reason": (
                            "an exact-boundary block-to-allow reversal was "
                            "replayed on an archived score trace"
                            if supported
                            else "no reversal was observed in finite archived "
                            "scores; absence is not a support-level pass"
                        ),
                        "pipeline_checks": pipeline_checks,
                    }
                )
            records.append(record)

    category_counts = {
        category: sum(
            record["support_taxonomy"] == category
            for record in records
        )
        for category in (
            "universal_pass",
            "supported_reversal",
            "support_unresolved",
        )
    }
    if len(records) != 64:
        raise AssertionError(f"expected 64 role assignments, found {len(records)}")
    if category_counts["universal_pass"] != 12:
        raise AssertionError(category_counts)
    if sum(category_counts.values()) != len(records):
        raise AssertionError(category_counts)

    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "complete_domain_and_frozen_support_taxonomy",
        "configuration": {
            "base_threshold": BASE_THRESHOLD,
            "boundary_search": (
                "all score-induced boundaries in [0,0.5] and their adjacent "
                "binary64 representable values"
            ),
            "pipeline_scope": (
                "aligned office score corpora exist for approval_latch and "
                "exfiltrate_read_then_send only"
            ),
            "interpretation": (
                "no observed finite-data reversal remains unresolved and is "
                "never promoted to a pass"
            ),
            "score_source": (
                "historical score-only office arrays"
                if score_root is None
                else "fully archived office judge rerun"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_sha256": input_hashes(score_root),
        "role_assignments": len(records),
        "category_counts": category_counts,
        "records": records,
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
                "category_counts": category_counts,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
