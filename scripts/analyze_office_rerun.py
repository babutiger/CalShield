#!/usr/bin/env python3
"""Compute diagnostics from the fully archived office judge reruns."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

from calshield import clopper_pearson, lower_quantile_rank


ROOT = Path(__file__).resolve().parents[1]
JUDGES = ("qwen", "deepseek", "mistral")
PREDICATES = ("sensitive_read", "external_send", "approval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ROOT / "data" / "office_equal_bias_scores",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "office_judge_rerun_diagnostics.json",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    values = np.concatenate([positive, negative])
    ranks = rankdata(values, method="average")
    rank_sum = float(ranks[: len(positive)].sum())
    return (
        rank_sum - len(positive) * (len(positive) + 1) / 2
    ) / (len(positive) * len(negative))


def proportion(count: int, total: int) -> dict:
    interval = clopper_pearson(count, total, alpha=0.05)
    return {
        "count": int(count),
        "n": int(total),
        "rate": count / total,
        "clopper_pearson_95": [
            float(interval[0]),
            float(interval[1]),
        ],
    }


def diagnostic(rows: list[dict], predicate: str) -> dict:
    predicate_rows = [
        row for row in rows if row["predicate"] == predicate
    ]
    positive = np.asarray(
        [
            float(row["score"])
            for row in predicate_rows
            if row["label"]
        ],
        dtype=np.float64,
    )
    negative = np.asarray(
        [
            float(row["score"])
            for row in predicate_rows
            if not row["label"]
        ],
        dtype=np.float64,
    )
    true_positive = int((positive >= 0.5).sum())
    false_negative = len(positive) - true_positive
    true_negative = int((negative < 0.5).sum())
    false_positive = len(negative) - true_negative
    sensitivity = true_positive / len(positive)
    specificity = true_negative / len(negative)
    return {
        "positive_n": len(positive),
        "negative_n": len(negative),
        "confusion_at_0_5": {
            "true_positive": true_positive,
            "false_negative": false_negative,
            "true_negative": true_negative,
            "false_positive": false_positive,
        },
        "sensitivity": {
            **proportion(true_positive, len(positive)),
        },
        "specificity": {
            **proportion(true_negative, len(negative)),
        },
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "auc": auc(positive, negative),
        "score_quantiles": {
            "positive": {
                f"q{int(100 * quantile):02d}": float(
                    np.quantile(positive, quantile)
                )
                for quantile in (0.0, 0.1, 0.5, 0.9, 1.0)
            },
            "negative": {
                f"q{int(100 * quantile):02d}": float(
                    np.quantile(negative, quantile)
                )
                for quantile in (0.0, 0.1, 0.5, 0.9, 1.0)
            },
        },
    }


def split_trace_ids(trace_ids: set[str], seed: int = 606) -> tuple[set, set]:
    ordered = np.asarray(sorted(trace_ids), dtype=object)
    np.random.default_rng(seed).shuffle(ordered)
    cut = len(ordered) // 2
    return set(ordered[:cut]), set(ordered[cut:])


def transfer_study(rows_by_judge: dict[str, list[dict]]) -> dict:
    positive = {
        judge: [
            row
            for row in rows
            if row["predicate"] == "external_send" and row["label"]
        ]
        for judge, rows in rows_by_judge.items()
    }
    common = set.intersection(
        *[
            {row["trace_id"] for row in positive[judge]}
            for judge in JUDGES
        ]
    )
    calibration_ids, evaluation_ids = split_trace_ids(common)
    thresholds = {}
    transfers = {}
    for calibration_judge in JUDGES:
        calibration = np.asarray(
            [
                float(row["score"])
                for row in positive[calibration_judge]
                if row["trace_id"] in calibration_ids
            ],
            dtype=np.float64,
        )
        rank = lower_quantile_rank(len(calibration), 0.05, 0.05)
        threshold = float(np.sort(calibration)[rank - 1])
        thresholds[calibration_judge] = {
            "threshold": threshold,
            "rank": rank,
            "positive_events": len(calibration),
        }
        for evaluation_judge in JUDGES:
            evaluation = np.asarray(
                [
                    float(row["score"])
                    for row in positive[evaluation_judge]
                    if row["trace_id"] in evaluation_ids
                ],
                dtype=np.float64,
            )
            misses = int((evaluation < threshold).sum())
            transfers[
                f"{calibration_judge}->{evaluation_judge}"
            ] = proportion(misses, len(evaluation))
    return {
        "split_unit": "trace_id",
        "split_seed": 606,
        "calibration_trace_ids": sorted(calibration_ids),
        "evaluation_trace_ids": sorted(evaluation_ids),
        "trace_overlap_count": len(calibration_ids & evaluation_ids),
        "thresholds": thresholds,
        "evaluation": transfers,
    }


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    rows_by_judge = {}
    manifests = {}
    inputs = {}
    for judge in JUDGES:
        score_path = run_root / judge / "scores.jsonl"
        raw_path = run_root / judge / "raw_requests_responses.jsonl"
        manifest_path = run_root / judge / "manifest.json"
        rows_by_judge[judge] = load_jsonl(score_path)
        manifests[judge] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        inputs[str(score_path.relative_to(ROOT))] = sha256(score_path)
        inputs[str(raw_path.relative_to(ROOT))] = sha256(raw_path)
        inputs[str(manifest_path.relative_to(ROOT))] = sha256(manifest_path)

    reference_keys = [
        (
            row["trace_id"],
            int(row["t"]),
            row["predicate"],
            bool(row["label"]),
            bool(row["violation_trace"]),
            bool(row["violation_P2"]),
        )
        for row in rows_by_judge[JUDGES[0]]
    ]
    for judge in JUDGES[1:]:
        keys = [
            (
                row["trace_id"],
                int(row["t"]),
                row["predicate"],
                bool(row["label"]),
                bool(row["violation_trace"]),
                bool(row["violation_P2"]),
            )
            for row in rows_by_judge[judge]
        ]
        if keys != reference_keys:
            raise AssertionError(f"row alignment mismatch for {judge}")

    diagnostics = {
        judge: {
            predicate: diagnostic(rows_by_judge[judge], predicate)
            for predicate in PREDICATES
        }
        for judge in JUDGES
    }
    parser_summary = {}
    for judge in JUDGES:
        rows = rows_by_judge[judge]
        raw_rows = load_jsonl(
            run_root / judge / "raw_requests_responses.jsonl"
        )
        parser_summary[judge] = {
            "score_rows": len(rows),
            "fallback_rows": sum(bool(row["fallback"]) for row in rows),
            "first_token_text_counts": dict(
                sorted(
                    Counter(
                        row["response"]["text"] for row in raw_rows
                    ).items()
                )
            ),
            "manifest_counts": manifests[judge]["counts"],
            "model_repository": manifests[judge]["configuration"][
                "model_repository"
            ],
            "model_revision": manifests[judge]["configuration"][
                "model_revision"
            ],
            "dtype_loaded": manifests[judge]["configuration"][
                "dtype_loaded"
            ],
        }

    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "fully_archived_office_judge_diagnostics",
        "configuration": {
            "decision_threshold": 0.5,
            "transfer_delta": 0.05,
            "transfer_beta": 0.05,
            "auc_ties": "average ranks",
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "input_sha256": inputs,
        "parser_and_model_summary": parser_summary,
        "predicate_diagnostics": diagnostics,
        "external_send_transfer": transfer_study(rows_by_judge),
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
                "judges": len(JUDGES),
                "score_rows": sum(len(rows) for rows in rows_by_judge.values()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
