#!/usr/bin/env python3
"""Compare continuous calibration with prespecified finite threshold grids."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from calshield import upper_quantile_rank
from calshield.recorded import (
    RecordedPolicy,
    blocks,
    continuous_critical_shift,
    load_office_rerun_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "confirmatory_continuous_grid.json"
JUDGES = ("qwen", "deepseek", "mistral")
DELTA = 0.05
BETA = 0.05
TIMING_REPEATS = 30
POLICY_SEEDS = {"approval_latch": 2718, "read_then_send": 3141}
JUDGE_OFFSETS = {"qwen": 0, "deepseek": 100_000, "mistral": 200_000}
CALIBRATION_SIZES = {"approval_latch": 350, "read_then_send": 700}
FIXED_GRID_SIZES = (11, 51, 501)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-root", type=Path, default=SCORE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_rows(
    rows: list[dict],
    *,
    seed: int,
    fit_count: int,
    calibration_count: int | None = None,
) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    shuffled = [rows[index] for index in order]
    fit = shuffled[:fit_count]
    remaining = shuffled[fit_count:]
    if calibration_count is None:
        return {"fit": fit, "evaluation": remaining}
    if calibration_count >= len(remaining):
        raise ValueError("calibration split must leave evaluation rows")
    return {
        "fit": fit,
        "calibration": remaining[:calibration_count],
        "evaluation": remaining[calibration_count:],
    }


def critical_values(
    policy: RecordedPolicy,
    rows: list[dict],
) -> np.ndarray:
    return np.asarray(
        [
            continuous_critical_shift(
                policy,
                row["S"],
                policy.roles,
            )
            for row in rows
        ],
        dtype=np.float64,
    )


@lru_cache(maxsize=None)
def lower_tail(n: int, misses: int) -> Fraction:
    probability = Fraction(str(DELTA))
    complement = 1 - probability
    return sum(
        Fraction(math.comb(n, index))
        * probability**index
        * complement ** (n - index)
        for index in range(misses + 1)
    )


def fixed_grid(size: int) -> np.ndarray:
    if size < 2:
        raise ValueError("a fixed grid needs at least two points")
    decimal_places = {11: 2, 51: 2, 501: 3}[size]
    return np.asarray(
        [
            round(index * 0.5 / (size - 1), decimal_places)
            for index in range(size)
        ],
        dtype=np.float64,
    )


def fit_breakpoint_grid(values: np.ndarray) -> np.ndarray:
    candidates = {0.0, 0.5}
    candidates.update(
        float(value)
        for value in values
        if np.isfinite(value) and 0.0 <= value <= 0.5
    )
    return np.asarray(sorted(candidates), dtype=np.float64)


def continuous_selection(
    calibration_values: np.ndarray,
    rank: int,
) -> float:
    return float(np.partition(calibration_values, rank - 1)[rank - 1])


def finite_sequence_selection(
    calibration_values: np.ndarray,
    candidates: np.ndarray,
) -> float | None:
    """Run the natural-order exact-binomial sequence on a fixed grid."""

    certified = []
    n = len(calibration_values)
    sorted_values = np.sort(calibration_values)
    beta = Fraction(str(BETA))
    for candidate in candidates[::-1]:
        misses = n - int(
            np.searchsorted(
                sorted_values,
                candidate,
                side="right",
            )
        )
        if lower_tail(n, misses) <= beta:
            certified.append(float(candidate))
        else:
            break
    return min(certified) if certified else None


def median_runtime(operation) -> float:
    durations = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        operation()
        durations.append(time.perf_counter() - start)
    return float(np.median(np.asarray(durations, dtype=np.float64)))


def evaluate(
    policy: RecordedPolicy,
    selected: float | None,
    calibration: list[dict],
    evaluation: list[dict],
    benign: list[dict],
) -> dict:
    if selected is None or not np.isfinite(selected):
        return {
            "status": "ABSTAIN",
            "selected_shift": None,
            "calibration_misses": None,
            "calibration_n": len(calibration),
            "evaluation_misses": None,
            "evaluation_n": len(evaluation),
            "benign_blocks": None,
            "benign_n": len(benign),
        }
    return {
        "status": "DEPLOY",
        "selected_shift": selected,
        "calibration_misses": sum(
            not blocks(policy, row["S"], selected, policy.roles)
            for row in calibration
        ),
        "calibration_n": len(calibration),
        "evaluation_misses": sum(
            not blocks(policy, row["S"], selected, policy.roles)
            for row in evaluation
        ),
        "evaluation_n": len(evaluation),
        "benign_blocks": sum(
            blocks(policy, row["S"], selected, policy.roles)
            for row in benign
        ),
        "benign_n": len(benign),
    }


def one_setting(
    policy: RecordedPolicy,
    judge: str,
    score_root: Path,
) -> dict:
    rows = load_office_rerun_rows(
        ROOT,
        judge,
        policy,
        run_root=score_root,
    )
    violation_rows = rows["constructed_violations"]
    benign_source = (
        "constructed_benign"
        if policy.name == "approval_latch"
        else "natural_benign"
    )
    benign_rows = rows[benign_source]
    seed = POLICY_SEEDS[policy.name] + JUDGE_OFFSETS[judge]
    violation_split = split_rows(
        violation_rows,
        seed=seed,
        fit_count=len(violation_rows) // 5,
        calibration_count=CALIBRATION_SIZES[policy.name],
    )
    benign_split = split_rows(
        benign_rows,
        seed=seed + 17,
        fit_count=len(benign_rows) // 2,
    )

    fit_values = critical_values(policy, violation_split["fit"])
    calibration_values = critical_values(
        policy, violation_split["calibration"]
    )
    rank = upper_quantile_rank(len(calibration_values), DELTA, BETA)
    selected_continuous = continuous_selection(calibration_values, rank)
    continuous_time = median_runtime(
        lambda: continuous_selection(calibration_values, rank)
    )
    methods = {
        "continuous": {
            "candidate_count": None,
            "rounding_gap": 0.0,
            "selection_seconds_median": continuous_time,
            **evaluate(
                policy,
                selected_continuous,
                violation_split["calibration"],
                violation_split["evaluation"],
                benign_split["evaluation"],
            ),
        }
    }

    candidate_sets = {
        f"fixed_{size}": fixed_grid(size)
        for size in FIXED_GRID_SIZES
    }
    candidate_sets["fit_breakpoints"] = fit_breakpoint_grid(fit_values)
    for name, candidates in candidate_sets.items():
        selected = finite_sequence_selection(
            calibration_values, candidates
        )
        selection_time = median_runtime(
            lambda candidates=candidates: finite_sequence_selection(
                calibration_values, candidates
            )
        )
        expected = next(
            (
                float(candidate)
                for candidate in candidates
                if candidate >= selected_continuous
            ),
            None,
        )
        if selected != expected:
            raise AssertionError(
                {
                    "policy": policy.name,
                    "judge": judge,
                    "method": name,
                    "selected": selected,
                    "expected": expected,
                }
            )
        rounding_gap = (
            None
            if selected is None
            else selected - selected_continuous
        )
        if rounding_gap is not None and abs(rounding_gap) < 1e-12:
            rounding_gap = 0.0
        methods[name] = {
            "candidate_count": int(len(candidates)),
            "rounding_gap": rounding_gap,
            "selection_seconds_median": selection_time,
            **evaluate(
                policy,
                selected,
                violation_split["calibration"],
                violation_split["evaluation"],
                benign_split["evaluation"],
            ),
        }

    return {
        "policy": policy.name,
        "judge": judge,
        "seed": seed,
        "benign_source": benign_source,
        "rank": rank,
        "fit_n": len(violation_split["fit"]),
        "calibration_n": len(violation_split["calibration"]),
        "evaluation_n": len(violation_split["evaluation"]),
        "benign_fit_n": len(benign_split["fit"]),
        "benign_evaluation_n": len(benign_split["evaluation"]),
        "methods": methods,
        "split_trace_ids": {
            "fit": [
                row["trace_id"] for row in violation_split["fit"]
            ],
            "calibration": [
                row["trace_id"]
                for row in violation_split["calibration"]
            ],
            "evaluation": [
                row["trace_id"]
                for row in violation_split["evaluation"]
            ],
            "benign_fit": [
                row["trace_id"] for row in benign_split["fit"]
            ],
            "benign_evaluation": [
                row["trace_id"]
                for row in benign_split["evaluation"]
            ],
        },
    }


def aggregate(settings: list[dict]) -> dict:
    methods = (
        "fixed_11",
        "fixed_51",
        "fixed_501",
        "fit_breakpoints",
    )
    return {
        method: {
            "cells": len(settings),
            "same_shift_as_continuous": sum(
                row["methods"][method]["rounding_gap"] == 0.0
                for row in settings
            ),
            "cells_with_extra_benign_blocks": sum(
                row["methods"][method]["status"] == "DEPLOY"
                and row["methods"]["continuous"]["status"] == "DEPLOY"
                and row["methods"][method]["benign_blocks"]
                > row["methods"]["continuous"]["benign_blocks"]
                for row in settings
            ),
            "total_extra_benign_blocks": sum(
                (
                    row["methods"][method]["benign_blocks"]
                    - row["methods"]["continuous"]["benign_blocks"]
                )
                for row in settings
                if row["methods"][method]["status"] == "DEPLOY"
                and row["methods"]["continuous"]["status"] == "DEPLOY"
            ),
        }
        for method in methods
    }


def main() -> None:
    args = parse_args()
    score_root = args.score_root.resolve()
    settings = [
        one_setting(policy, judge, score_root)
        for policy in recorded_policies()
        for judge in JUDGES
    ]
    input_paths = [
        Path(__file__).resolve(),
        ROOT / "data" / "constructed_office_traces.jsonl",
        ROOT / "data" / "natural_office_traces.jsonl",
        ROOT / "src" / "calshield" / "__init__.py",
        ROOT / "src" / "calshield" / "automaton.py",
        ROOT / "src" / "calshield" / "recorded.py",
        ROOT / "src" / "calshield" / "calibration.py",
        ROOT / "src" / "calshield" / "io.py",
    ]
    for judge in JUDGES:
        input_paths.extend(
            [
                score_root / judge / "scores.jsonl",
                score_root / judge / "manifest.json",
            ]
        )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "continuous_versus_fixed_grid_calibration",
        "configuration": {
            "delta": DELTA,
            "beta": BETA,
            "fixed_grid_sizes": list(FIXED_GRID_SIZES),
            "interval": [0.0, 0.5],
            "fit_fraction_of_constructed_violations": 0.20,
            "calibration_sizes": CALIBRATION_SIZES,
            "policy_seeds": POLICY_SEEDS,
            "judge_offsets": JUDGE_OFFSETS,
            "timing_repeats": TIMING_REPEATS,
            "fit_breakpoint_rule": (
                "all distinct finite fit-set critical values in [0,0.5], "
                "plus endpoints; frozen before calibration"
            ),
            "finite_selection": (
                "natural-order exact-binomial fixed sequence"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in input_paths
        },
        "settings": settings,
        "aggregate": aggregate(settings),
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
                "settings": len(settings),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
