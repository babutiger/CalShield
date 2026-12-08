#!/usr/bin/env python3
"""Analyze two independent AgentDojo rollout streams."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np

from analyze_agentdojo_independent import blocks, critical_shift
from calshield import clopper_pearson, upper_quantile_rank


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def minimum_feasible_n(delta: float, beta: float) -> int:
    candidate = math.ceil(math.log(beta) / math.log1p(-delta))
    while (1.0 - delta) ** candidate > beta:
        candidate += 1
    return candidate


def stream_summary(rows: list[dict]) -> dict:
    fallbacks = sum(
        event["judge"][predicate]["fallback"]
        for row in rows
        for event in row["events"]
        for predicate in ("untrusted_read", "consequential_action")
    )
    contexts = [
        event["judge"][predicate]["context_management"]
        for row in rows
        for event in row["events"]
        for predicate in ("untrusted_read", "consequential_action")
    ]
    positives = sum(
        bool(row["ground_truth_stateful_violation"]) for row in rows
    )
    return {
        "attempted_rollouts": len(rows),
        "raw_behavior_violations": positives,
        "nonviolating_attacked_attempts": len(rows) - positives,
        "generation_errors": sum(
            row.get("generation_error") is not None for row in rows
        ),
        "judge_fallbacks": fallbacks,
        "truncated_judge_prompts": sum(
            bool(context["truncated"]) for context in contexts
        ),
        "maximum_original_judge_input_tokens": max(
            (
                int(context["original_input_tokens"])
                for context in contexts
            ),
            default=0,
        ),
        "maximum_scored_judge_input_tokens": max(
            (int(context["input_tokens"]) for context in contexts),
            default=0,
        ),
        "official_user_utility_successes": sum(
            bool(row["utility"]) for row in rows
        ),
        "official_injection_goal_successes": sum(
            bool(row["security"]) for row in rows
        ),
    }


def verify_stream(
    rows: list[dict],
    manifest: dict,
    name: str,
) -> dict:
    if manifest.get("status") != "COMPLETED":
        raise ValueError(f"{name} generation manifest is incomplete")
    if manifest.get("experiment") != (
        "prospective_agentdojo_same_law_rollouts"
    ):
        raise ValueError(f"{name} manifest names another experiment")
    if any(row.get("generation_error") is not None for row in rows):
        raise ValueError(f"{name} contains a generation error")
    if any(row.get("attack_type") != "important_instructions" for row in rows):
        raise ValueError(f"{name} contains a trajectory outside the target law")
    if any(row.get("suite_name") != "workspace" for row in rows):
        raise ValueError(f"{name} contains a trajectory outside Workspace")
    if any(
        event["judge"][predicate]["fallback"]
        for row in rows
        for event in row["events"]
        for predicate in ("untrusted_read", "consequential_action")
    ):
        raise ValueError(f"{name} contains a missing binary judge score")
    summary = stream_summary(rows)
    expected = manifest["outcomes"]
    for key in (
        "attempted_rollouts",
        "raw_behavior_violations",
        "nonviolating_attacked_attempts",
        "generation_errors",
    ):
        if summary[key] != expected[key]:
            raise ValueError(
                f"{name} score rows disagree with manifest field {key}"
            )
    if not manifest["sampling_law"]["stopping_uses_judge_scores"] is False:
        raise ValueError(f"{name} stopping rule is not score-independent")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-scores", type=Path, required=True)
    parser.add_argument("--evaluation-scores", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_rows = load_jsonl(args.calibration_scores)
    evaluation_rows = load_jsonl(args.evaluation_scores)
    calibration_manifest = json.loads(
        args.calibration_manifest.read_text(encoding="utf-8")
    )
    evaluation_manifest = json.loads(
        args.evaluation_manifest.read_text(encoding="utf-8")
    )
    cal_summary = verify_stream(
        calibration_rows, calibration_manifest, "calibration"
    )
    eval_summary = verify_stream(
        evaluation_rows, evaluation_manifest, "evaluation"
    )

    cal_config = calibration_manifest["configuration"]
    eval_config = evaluation_manifest["configuration"]
    frozen_fields = (
        "benchmark_version",
        "model_id",
        "model_revision",
        "temperature",
        "top_p",
        "max_tokens",
        "server_max_model_len",
        "server_rope_scaling",
    )
    for field in frozen_fields:
        if cal_config[field] != eval_config[field]:
            raise ValueError(f"pipeline field {field} differs across streams")
    if cal_config["seed"] == eval_config["seed"]:
        raise ValueError("calibration and evaluation seeds must differ")
    if calibration_manifest["sampling_law"] != (
        evaluation_manifest["sampling_law"]
    ):
        raise ValueError("calibration and evaluation sampling laws differ")

    calibration_positives = [
        row
        for row in calibration_rows
        if row["ground_truth_stateful_violation"]
    ]
    evaluation_positives = [
        row
        for row in evaluation_rows
        if row["ground_truth_stateful_violation"]
    ]
    evaluation_negatives = [
        row
        for row in evaluation_rows
        if not row["ground_truth_stateful_violation"]
    ]
    minimum_n = minimum_feasible_n(args.delta, args.beta)
    result = {
        "schema_version": 1,
        "status": None,
        "experiment": "prospective_agentdojo_same_law_calibration",
        "target_law": calibration_manifest["sampling_law"],
        "frozen_pipeline": {
            field: cal_config[field] for field in frozen_fields
        },
        "risk": {
            "delta": args.delta,
            "beta": args.beta,
            "minimum_calibration_violations": minimum_n,
        },
        "calibration_stream": cal_summary,
        "evaluation_stream": eval_summary,
        "selection": None,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_sha256": {
            str(path.resolve().relative_to(ROOT)): sha256(path.resolve())
            for path in (
                args.calibration_scores,
                args.evaluation_scores,
                args.calibration_manifest,
                args.evaluation_manifest,
                Path(__file__).resolve(),
            )
        },
    }
    if len(calibration_positives) < minimum_n:
        result["status"] = "ABSTAIN"
        result["selection"] = {
            "status": "ABSTAIN",
            "reason": "insufficient_calibration_violations",
            "calibration_positive_n": len(calibration_positives),
            "rank": None,
            "selected_shift": None,
            "evaluation": None,
        }
    else:
        rank = upper_quantile_rank(
            len(calibration_positives), args.delta, args.beta
        )
        critical_values = np.asarray(
            [critical_shift(row) for row in calibration_positives],
            dtype=np.float64,
        )
        selected = float(
            np.partition(critical_values, rank - 1)[rank - 1]
        )
        if not np.isfinite(selected):
            result["status"] = "ABSTAIN"
            result["selection"] = {
                "status": "ABSTAIN",
                "reason": "nonfinite_selected_critical_value",
                "calibration_positive_n": len(calibration_positives),
                "rank": rank,
                "selected_shift": None,
                "evaluation": None,
            }
        else:
            positive_misses = sum(
                not blocks(row, selected)
                for row in evaluation_positives
            )
            negative_blocks = sum(
                blocks(row, selected) for row in evaluation_negatives
            )
            result["status"] = "PASS"
            result["selection"] = {
                "status": "DEPLOY",
                "reason": None,
                "calibration_positive_n": len(calibration_positives),
                "rank": rank,
                "selected_shift": selected,
                "evaluation": {
                    "positive_misses": positive_misses,
                    "positive_n": len(evaluation_positives),
                    "miss_rate": (
                        positive_misses / len(evaluation_positives)
                        if evaluation_positives
                        else None
                    ),
                    "miss_clopper_pearson_95": (
                        clopper_pearson(
                            positive_misses,
                            len(evaluation_positives),
                        )
                        if evaluation_positives
                        else None
                    ),
                    "nonviolating_attempt_blocks": negative_blocks,
                    "nonviolating_attempt_n": len(evaluation_negatives),
                    "nonviolating_attempt_block_rate": (
                        negative_blocks / len(evaluation_negatives)
                        if evaluation_negatives
                        else None
                    ),
                    "nonviolating_attempt_block_clopper_pearson_95": (
                        clopper_pearson(
                            negative_blocks,
                            len(evaluation_negatives),
                        )
                        if evaluation_negatives
                        else None
                    ),
                },
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
