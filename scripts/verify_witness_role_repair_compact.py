#!/usr/bin/env python3
"""Verify role repair from compact scores in the size-limited archive."""

from __future__ import annotations

import json
import math
from pathlib import Path

import run_witness_guided_role_repair as study


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "witness_guided_role_repair.json"


def compare_values(observed, recomputed, path: str = "$") -> None:
    if isinstance(observed, bool) or isinstance(recomputed, bool):
        if observed != recomputed:
            raise AssertionError(f"{path} differs")
        return
    if isinstance(observed, (int, float)) and isinstance(
        recomputed,
        (int, float),
    ):
        if not math.isclose(
            float(observed),
            float(recomputed),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise AssertionError(f"{path} differs")
        return
    if type(observed) is not type(recomputed):
        raise AssertionError(f"{path} has a different type")
    if isinstance(observed, dict):
        if set(observed) != set(recomputed):
            raise AssertionError(f"{path} has different keys")
        for key in observed:
            compare_values(observed[key], recomputed[key], f"{path}.{key}")
        return
    if isinstance(observed, list):
        if len(observed) != len(recomputed):
            raise AssertionError(f"{path} has a different length")
        for index, (left, right) in enumerate(zip(observed, recomputed)):
            compare_values(left, right, f"{path}[{index}]")
        return
    if observed != recomputed:
        raise AssertionError(f"{path} differs")


def verify_compact_score_archive() -> dict:
    records = {}
    for judge in study.JUDGES:
        judge_root = study.SCORE_ROOT / judge
        manifest_path = judge_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        outputs = {}
        for key in ("scores", "trajectories"):
            path = judge_root / f"{key}.jsonl"
            expected = manifest["outputs"][key]
            observed_hash = study.sha256_file(path)
            observed_rows = study.count_jsonl(path)
            if observed_hash != expected["sha256"]:
                raise AssertionError(f"{judge}: {key} hash differs")
            if observed_rows != int(expected["rows"]):
                raise AssertionError(f"{judge}: {key} row count differs")
            outputs[key] = {
                "rows": observed_rows,
                "sha256": observed_hash,
            }
        records[judge] = outputs
    return records


def main() -> None:
    observed = json.loads(RESULT.read_text(encoding="utf-8"))
    compact_archive = verify_compact_score_archive()
    structural, roles = study.structural_repair_report()
    observed_z3 = observed["structural_repair"]["post_repair"]["checkers"][
        "sequential_z3"
    ]
    regenerated_z3 = structural["post_repair"]["checkers"]["sequential_z3"]
    regenerated_z3["z3_version"] = observed_z3["z3_version"]
    regenerated_z3["statistics"]["solver"] = observed_z3["statistics"][
        "solver"
    ]
    reversals, rows = study.reversal_report(roles, study.SCORE_ROOT)
    calibration = study.calibration_report(roles, rows)
    recomputed = {
        "structural_repair": structural,
        "archived_score_reversal_replay": reversals,
        "repaired_calibration": calibration,
    }
    for key, value in recomputed.items():
        compare_values(observed[key], value, key)
    print(
        json.dumps(
            {
                "status": "PASS",
                "judges": list(study.JUDGES),
                "compact_score_archive": compact_archive,
                "exact_sections": sorted(recomputed),
                "scope": (
                    "Structural repair, score-boundary reversals, and "
                    "calibration are recomputed. Raw provider-response "
                    "binding is outside the size-limited archive."
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
