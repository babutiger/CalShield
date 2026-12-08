#!/usr/bin/env python3
"""Recompute AgentDojo aggregate tables from compact score records."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ("workspace", "workspace_injecagent", "banking")
CORE_KEYS = (
    "trajectory_counts",
    "judge_diagnostics",
    "grouped_split",
    "grouped_selection",
    "grouped_four_fold_evaluation",
    "evaluation_shift_curve",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", choices=BUNDLES, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "comparison report path; defaults to "
            "results/compact_reproduction/<bundle>.json"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_path = ROOT / "data" / "agentdojo" / args.bundle / "scores.jsonl"
    manifest_path = (
        ROOT
        / "results"
        / "agentdojo"
        / args.bundle
        / "generation_manifest.json"
    )
    frozen_path = (
        ROOT
        / "results"
        / "agentdojo"
        / args.bundle
        / "analysis.json"
    )
    output_path = args.output or (
        ROOT / "results" / "compact_reproduction" / f"{args.bundle}.json"
    )

    with tempfile.TemporaryDirectory(
        prefix="calshield-compact-agentdojo-"
    ) as directory:
        temporary = Path(directory)
        placeholder = temporary / "request-log-not-needed-for-aggregation.jsonl"
        placeholder.write_text("", encoding="utf-8")
        regenerated_path = temporary / "analysis.json"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "analyze_agentdojo_calshield.py"),
                "--scores",
                str(score_path),
                "--manifest",
                str(manifest_path),
                "--proxy-log",
                str(placeholder),
                "--output",
                str(regenerated_path),
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "PYTHONPATH": (
                    str(ROOT / "src")
                    + (
                        os.pathsep + os.environ["PYTHONPATH"]
                        if os.environ.get("PYTHONPATH")
                        else ""
                    )
                ),
            },
            check=True,
        )
        regenerated = json.loads(
            regenerated_path.read_text(encoding="utf-8")
        )

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    comparisons = {}
    for key in CORE_KEYS:
        equal = regenerated[key] == frozen[key]
        comparisons[key] = equal
        if not equal:
            raise AssertionError(f"{args.bundle}: {key} differs")

    runtime_fields = (
        "shift",
        "trace_count",
        "repeats",
        "total_monitor_calls",
        "decision_sha256",
    )
    runtime_comparisons = {
        key: regenerated["monitor_runtime"][key]
        == frozen["monitor_runtime"][key]
        for key in runtime_fields
    }
    if not all(runtime_comparisons.values()):
        raise AssertionError(
            f"{args.bundle}: deterministic monitor payload differs"
        )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "bundle": args.bundle,
        "inputs": {
            "scores": {
                "path": str(score_path.relative_to(ROOT)),
                "sha256": sha256(score_path),
            },
            "manifest": {
                "path": str(manifest_path.relative_to(ROOT)),
                "sha256": sha256(manifest_path),
            },
            "frozen_analysis": {
                "path": str(frozen_path.relative_to(ROOT)),
                "sha256": sha256(frozen_path),
            },
        },
        "exact_aggregate_comparisons": comparisons,
        "deterministic_runtime_payload_comparisons": runtime_comparisons,
        "scope": (
            "Aggregate metrics are recomputed from compact scores. "
            "Provider request-response binding is not rechecked."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "bundle": args.bundle,
                "output": str(output_path),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
