#!/usr/bin/env python3
"""Evaluate miss, false-block, abstention, and monitor-runtime tradeoffs.

All calculations use the archived score arrays and mechanically labeled trace
pools.  Repeated finite-pool resampling is descriptive; the population
certificate continues to require i.i.d. calibration violations from the
declared target law.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np

from calshield import upper_quantile_rank
from calshield.recorded import (
    BASE_THRESHOLD,
    SHIFT_GRID,
    blocks,
    critical_shift,
    load_office_rerun_rows,
    load_recorded_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "office_judge_rerun_utility.json"
JUDGES = ("qwen", "deepseek", "mistral")
DELTAS = (0.01, 0.02, 0.05, 0.10, 0.20)
BETA = 0.05
CALIBRATION_SIZES = (60, 100, 200, 350)
DRAWS = 200
FIXED_SPLIT_SEEDS = {"approval_latch": 707, "read_then_send": 1707}
JUDGE_OFFSETS = {"qwen": 0, "deepseek": 100_000, "mistral": 200_000}
POLICY_OFFSETS = {"approval_latch": 0, "read_then_send": 10_000}
RUNTIME_REPEATS = 20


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


def minimum_feasible_n(delta: float, beta: float) -> int:
    candidate = math.ceil(math.log(beta) / math.log1p(-delta))
    while (1.0 - delta) ** candidate > beta:
        candidate += 1
    while candidate > 1 and (1.0 - delta) ** (candidate - 1) <= beta:
        candidate -= 1
    return candidate


def summary(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p90": float(np.quantile(array, 0.90)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def nondominated_indices(points: list[dict]) -> list[int]:
    frontier = []
    for index, point in enumerate(points):
        dominated = False
        for other_index, other in enumerate(points):
            if other_index == index:
                continue
            weakly_better = (
                other["evaluation_miss_rate"]
                <= point["evaluation_miss_rate"]
                and other["benign_block_rate"]
                <= point["benign_block_rate"]
            )
            strictly_better = (
                other["evaluation_miss_rate"]
                < point["evaluation_miss_rate"]
                or other["benign_block_rate"]
                < point["benign_block_rate"]
            )
            if weakly_better and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(index)
    return frontier


def critical_value_pools(policy, rows_by_source: dict[str, list[dict]]) -> dict:
    """Compute each trace's least blocking shift exactly once."""
    return {
        source: np.asarray(
            [critical_shift(policy, row["S"]) for row in rows],
            dtype=np.float64,
        )
        for source, rows in rows_by_source.items()
    }


def shift_curve(
    policy,
    rows_by_source: dict[str, list[dict]],
    values_by_source: dict[str, np.ndarray],
) -> dict:
    violations = list(rows_by_source["constructed_violations"])
    violation_values = np.array(
        values_by_source["constructed_violations"], copy=True
    )
    rng = np.random.default_rng(FIXED_SPLIT_SEEDS[policy.name])
    permutation = rng.permutation(len(violations))
    violations = [violations[index] for index in permutation]
    violation_values = violation_values[permutation]
    midpoint = len(violations) // 2
    calibration = violations[:midpoint]
    evaluation = violations[midpoint:]
    calibration_values = violation_values[:midpoint]
    evaluation_values = violation_values[midpoint:]
    benign_source = (
        "constructed" if policy.name == "approval_latch" else "natural"
    )
    benign = rows_by_source[f"{benign_source}_benign"]
    benign_values = values_by_source[f"{benign_source}_benign"]
    points = []
    for shift in SHIFT_GRID:
        calibration_misses = int((calibration_values > shift).sum())
        evaluation_misses = int((evaluation_values > shift).sum())
        benign_blocks = int((benign_values <= shift).sum())
        points.append(
            {
                "shift": round(float(shift), 2),
                "calibration_misses": calibration_misses,
                "calibration_n": len(calibration),
                "calibration_miss_rate": calibration_misses / len(calibration),
                "evaluation_misses": evaluation_misses,
                "evaluation_n": len(evaluation),
                "evaluation_miss_rate": evaluation_misses / len(evaluation),
                "benign_blocks": benign_blocks,
                "benign_n": len(benign),
                "benign_block_rate": benign_blocks / len(benign),
            }
        )
    frontier = nondominated_indices(points)
    return {
        "split_seed": FIXED_SPLIT_SEEDS[policy.name],
        "calibration_trace_ids": [row["trace_id"] for row in calibration],
        "evaluation_trace_ids": [row["trace_id"] for row in evaluation],
        "benign_source": benign_source,
        "benign_trace_ids": [row["trace_id"] for row in benign],
        "points": points,
        "nondominated_shifts": [points[index]["shift"] for index in frontier],
    }


def repeated_setting(
    policy,
    judge: str,
    rows_by_source: dict[str, list[dict]],
    values_by_source: dict[str, np.ndarray],
    delta: float,
    n_calibration: int,
) -> dict:
    violations = rows_by_source["constructed_violations"]
    violation_values = values_by_source["constructed_violations"]
    benign_source = (
        "constructed" if policy.name == "approval_latch" else "natural"
    )
    benign_rows = rows_by_source[f"{benign_source}_benign"]
    benign_values = values_by_source[f"{benign_source}_benign"]
    natural_rows = rows_by_source["natural_violations"]
    natural_values = values_by_source["natural_violations"]

    minimum_n = minimum_feasible_n(delta, BETA)
    base = {
        "policy": policy.name,
        "judge": judge,
        "delta": delta,
        "beta": BETA,
        "calibration_n": n_calibration,
        "minimum_feasible_n": minimum_n,
        "draws": DRAWS,
        "violation_pool_n": len(violations),
        "benign_source": benign_source,
        "benign_pool_n": len(benign_rows),
        "auxiliary_natural_violation_n": len(natural_rows),
    }
    if n_calibration < minimum_n:
        return {
            **base,
            "rank": None,
            "deployed_count": 0,
            "abstained_count": DRAWS,
            "abstention_rate": 1.0,
            "abstention_reasons": {
                "insufficient_calibration_size": DRAWS,
                "nonfinite_critical_value": 0,
            },
            "selected_shift": None,
            "heldout_miss_rate": None,
            "benign_block_rate": None,
            "auxiliary_natural_miss_rate": None,
            "fraction_deployed_miss_above_delta": None,
            "draw_records": [],
        }
    if n_calibration >= len(violations):
        raise ValueError("calibration draw must leave held-out violations")

    rank = upper_quantile_rank(n_calibration, delta, BETA)
    seed = (
        20260725
        + JUDGE_OFFSETS[judge]
        + POLICY_OFFSETS[policy.name]
        + int(round(delta * 10_000))
        + n_calibration
    )
    rng = np.random.default_rng(seed)
    records = []
    for draw_index in range(DRAWS):
        indices = np.sort(
            rng.choice(len(violations), n_calibration, replace=False)
        )
        selected = float(np.sort(violation_values[indices])[rank - 1])
        index_digest = hashlib.sha256(
            indices.astype("<i8").tobytes()
        ).hexdigest()
        if not np.isfinite(selected):
            records.append(
                {
                    "draw": draw_index,
                    "calibration_index_sha256": index_digest,
                    "deployed": False,
                    "abstention_reason": "nonfinite_critical_value",
                    "selected_shift": None,
                }
            )
            continue
        held_out = np.ones(len(violations), dtype=bool)
        held_out[indices] = False
        heldout_n = int(held_out.sum())
        heldout_misses = int((violation_values[held_out] > selected).sum())
        benign_blocks = int((benign_values <= selected).sum())
        natural_misses = int((natural_values > selected).sum())
        records.append(
            {
                "draw": draw_index,
                "calibration_index_sha256": index_digest,
                "deployed": True,
                "abstention_reason": None,
                "selected_shift": round(selected, 2),
                "heldout_misses": heldout_misses,
                "heldout_n": heldout_n,
                "heldout_miss_rate": heldout_misses / heldout_n,
                "benign_blocks": benign_blocks,
                "benign_n": len(benign_values),
                "benign_block_rate": benign_blocks / len(benign_values),
                "auxiliary_natural_misses": natural_misses,
                "auxiliary_natural_n": len(natural_values),
                "auxiliary_natural_miss_rate": (
                    natural_misses / len(natural_values)
                    if len(natural_values)
                    else None
                ),
            }
        )

    deployed = [record for record in records if record["deployed"]]
    shifts = [record["selected_shift"] for record in deployed]
    misses = [record["heldout_miss_rate"] for record in deployed]
    false_blocks = [record["benign_block_rate"] for record in deployed]
    natural_misses = [
        record["auxiliary_natural_miss_rate"]
        for record in deployed
        if record["auxiliary_natural_miss_rate"] is not None
    ]
    nonfinite = DRAWS - len(deployed)
    return {
        **base,
        "rank": rank,
        "seed": seed,
        "deployed_count": len(deployed),
        "abstained_count": nonfinite,
        "abstention_rate": nonfinite / DRAWS,
        "abstention_reasons": {
            "insufficient_calibration_size": 0,
            "nonfinite_critical_value": nonfinite,
        },
        "selected_shift": summary(shifts),
        "selected_shift_histogram": dict(
            sorted(Counter(f"{value:.2f}" for value in shifts).items())
        ),
        "heldout_miss_rate": summary(misses),
        "benign_block_rate": summary(false_blocks),
        "auxiliary_natural_miss_rate": summary(natural_misses),
        "fraction_deployed_miss_above_delta": (
            sum(value > delta for value in misses) / len(misses)
            if misses
            else None
        ),
        "draw_records": records,
    }


def monitor_runtime(policy, rows_by_source: dict[str, list[dict]]) -> dict:
    rows = (
        rows_by_source["constructed_violations"]
        + rows_by_source["constructed_benign"]
        + rows_by_source["natural_violations"]
        + rows_by_source["natural_benign"]
    )
    shift = 0.5
    repeat_seconds = []
    decision_checksum = None
    for _ in range(RUNTIME_REPEATS):
        start = time.perf_counter()
        decisions = [blocks(policy, row["S"], shift) for row in rows]
        repeat_seconds.append(time.perf_counter() - start)
        current_checksum = hashlib.sha256(
            bytes(int(decision) for decision in decisions)
        ).hexdigest()
        if decision_checksum is None:
            decision_checksum = current_checksum
        elif current_checksum != decision_checksum:
            raise AssertionError("monitor decisions changed across runtime repeats")
    per_trace_us = [
        seconds * 1_000_000 / len(rows) for seconds in repeat_seconds
    ]
    return {
        "shift": shift,
        "trace_count": len(rows),
        "repeats": RUNTIME_REPEATS,
        "total_monitor_calls": len(rows) * RUNTIME_REPEATS,
        "repeat_seconds": repeat_seconds,
        "per_trace_microseconds": summary(per_trace_us),
        "decision_sha256": decision_checksum,
        "scope": "thresholding and DFA execution on frozen scores; judge inference excluded",
    }


def input_hashes(score_root: Path | None = None) -> dict[str, str]:
    paths = [
        Path(__file__).resolve(),
        ROOT / "src" / "calshield" / "recorded.py",
        ROOT / "src" / "calshield" / "calibration.py",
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
    curves = []
    repeated = []
    runtimes = []
    row_counts = {}
    for policy in recorded_policies():
        for judge in JUDGES:
            rows = (
                load_recorded_rows(ROOT, judge, policy)
                if score_root is None
                else load_office_rerun_rows(
                    ROOT,
                    judge,
                    policy,
                    run_root=score_root,
                )
            )
            values = critical_value_pools(policy, rows)
            row_counts[f"{policy.name}:{judge}"] = {
                key: len(value) for key, value in rows.items()
            }
            curves.append(
                {
                    "policy": policy.name,
                    "judge": judge,
                    **shift_curve(policy, rows, values),
                }
            )
            for delta in DELTAS:
                for size in CALIBRATION_SIZES:
                    repeated.append(
                        repeated_setting(
                            policy, judge, rows, values, delta, size
                        )
                    )
            runtimes.append(
                {
                    "policy": policy.name,
                    "judge": judge,
                    **monitor_runtime(policy, rows),
                }
            )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "frozen_score_utility_tradeoffs",
        "configuration": {
            "base_threshold": BASE_THRESHOLD,
            "shift_grid": [
                float(SHIFT_GRID[0]),
                float(SHIFT_GRID[-1]),
                float(SHIFT_GRID[1] - SHIFT_GRID[0]),
            ],
            "deltas": list(DELTAS),
            "beta": BETA,
            "calibration_sizes": list(CALIBRATION_SIZES),
            "draws_per_feasible_setting": DRAWS,
            "runtime_repeats": RUNTIME_REPEATS,
            "score_source": (
                "historical score-only office arrays"
                if score_root is None
                else "fully archived office judge rerun"
            ),
            "finite_pool_note": (
                "Repeated held-out rates are descriptive finite-pool "
                "estimates; population validity uses the stated i.i.d. "
                "calibration assumption."
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_sha256": input_hashes(score_root),
        "row_counts": row_counts,
        "shift_curves": curves,
        "repeated_calibration": repeated,
        "monitor_runtime": runtimes,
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
                "shift_curves": len(curves),
                "repeated_settings": len(repeated),
                "runtime_profiles": len(runtimes),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
