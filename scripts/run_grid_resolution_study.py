#!/usr/bin/env python3
"""Measure the statistical cost of generic finite-grid calibration.

All methods receive the same frozen scores, fixed calibration split, candidate
grid, target risk, and confidence level.  CalShield's structural certificate
permits the exact natural-order test of a nested family.  Bonferroni and Holm
remain valid without nesting but pay for simultaneous finite-family testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

from calshield import upper_quantile_rank
from calshield.recorded import (
    RecordedPolicy,
    blocks,
    critical_shift,
    load_office_rerun_rows,
    load_recorded_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "office_judge_rerun_grid_resolution.json"
JUDGES = ("qwen", "deepseek", "mistral")
DELTA = 0.05
BETA = 0.05
GRID_STEPS = (0.10, 0.05, 0.02, 0.01)
SPLIT_SEEDS = {"approval_latch": 707, "read_then_send": 1707}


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


def grid(step: float) -> tuple[float, ...]:
    count = int(round(0.50 / step))
    values = tuple(round(index * step, 2) for index in range(count + 1))
    if values[0] != 0.0 or values[-1] != 0.5:
        raise AssertionError("grid must cover [0.00, 0.50]")
    return values


def method_selections(rows: list[dict]) -> dict[str, set[float]]:
    beta = Fraction(str(BETA))

    fixed = []
    for row in reversed(rows):
        if row["pvalue_exact"] <= beta:
            fixed.append(row["shift"])
        else:
            break

    bonferroni_level = beta / len(rows)
    bonferroni = {
        row["shift"]
        for row in rows
        if row["pvalue_exact"] <= bonferroni_level
    }

    ordered = sorted(rows, key=lambda row: (row["pvalue_exact"], row["shift"]))
    holm = set()
    for index, row in enumerate(ordered):
        level = beta / (len(rows) - index)
        if row["pvalue_exact"] <= level:
            holm.add(row["shift"])
        else:
            break
    return {
        "calshield_nested": set(fixed),
        "holm": holm,
        "bonferroni": bonferroni,
    }


def evaluate_selected(rows: list[dict], certified: set[float]) -> dict:
    if not certified:
        return {
            "deployed": False,
            "selected_shift": None,
            "evaluation_misses": None,
            "evaluation_n": rows[0]["evaluation_n"],
            "benign_blocks": None,
            "benign_n": rows[0]["benign_n"],
        }
    selected = min(certified)
    row = next(row for row in rows if row["shift"] == selected)
    return {
        "deployed": True,
        "selected_shift": selected,
        "calibration_misses": row["calibration_misses"],
        "evaluation_misses": row["evaluation_misses"],
        "evaluation_n": row["evaluation_n"],
        "benign_blocks": row["benign_blocks"],
        "benign_n": row["benign_n"],
        "certified_grid_points": len(certified),
    }


def one_setting(
    policy: RecordedPolicy,
    judge: str,
    roles: tuple[int, ...],
    step: float,
    score_root: Path | None,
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
    violations = list(rows_by_source["constructed_violations"])
    rng = np.random.default_rng(SPLIT_SEEDS[policy.name])
    rng.shuffle(violations)
    midpoint = len(violations) // 2
    calibration = violations[:midpoint]
    evaluation = violations[midpoint:]
    benign = (
        rows_by_source["constructed_benign"]
        if policy.name == "approval_latch"
        else rows_by_source["natural_benign"]
    )

    candidates = []
    for shift in grid(step):
        calibration_misses = sum(
            not blocks(policy, row["S"], shift, roles)
            for row in calibration
        )
        candidates.append(
            {
                "shift": shift,
                "calibration_misses": calibration_misses,
                "pvalue_exact": lower_tail(
                    len(calibration), calibration_misses
                ),
                "evaluation_misses": sum(
                    not blocks(policy, row["S"], shift, roles)
                    for row in evaluation
                ),
                "evaluation_n": len(evaluation),
                "benign_blocks": sum(
                    blocks(policy, row["S"], shift, roles) for row in benign
                ),
                "benign_n": len(benign),
            }
        )
    selections = method_selections(candidates)

    critical_values = np.sort(
        [critical_shift(policy, row["S"], roles) for row in calibration]
    )
    rank = upper_quantile_rank(len(calibration), DELTA, BETA)
    continuous = float(critical_values[rank - 1])
    expected_grid = (
        None
        if not np.isfinite(continuous)
        else next(
            (
                candidate
                for candidate in grid(step)
                if candidate + 1e-12 >= continuous
            ),
            None,
        )
    )
    nested = evaluate_selected(candidates, selections["calshield_nested"])
    if nested["selected_shift"] != expected_grid:
        raise AssertionError(
            {
                "policy": policy.name,
                "judge": judge,
                "step": step,
                "order_statistic": continuous,
                "expected_grid": expected_grid,
                "fixed_sequence": nested["selected_shift"],
            }
        )

    serialized_candidates = [
        {
            **{key: value for key, value in row.items() if key != "pvalue_exact"},
            "pvalue": float(row["pvalue_exact"]),
        }
        for row in candidates
    ]
    return {
        "policy": policy.name,
        "judge": judge,
        "roles": list(roles),
        "grid_step": step,
        "grid_points": len(candidates),
        "calibration_n": len(calibration),
        "evaluation_n": len(evaluation),
        "benign_n": len(benign),
        "order_statistic_rank": rank,
        "continuous_selected_shift": (
            continuous if np.isfinite(continuous) else None
        ),
        "methods": {
            method: evaluate_selected(candidates, certified)
            for method, certified in selections.items()
        },
        "candidate_rows": serialized_candidates,
    }


def aggregate(settings: list[dict]) -> dict:
    comparisons = {}
    for baseline in ("holm", "bonferroni"):
        paired = []
        for setting in settings:
            nested = setting["methods"]["calshield_nested"]
            generic = setting["methods"][baseline]
            if nested["deployed"] and generic["deployed"]:
                paired.append(
                    {
                        "policy": setting["policy"],
                        "judge": setting["judge"],
                        "grid_points": setting["grid_points"],
                        "shift_gain": (
                            generic["selected_shift"]
                            - nested["selected_shift"]
                        ),
                        "benign_blocks_avoided": (
                            generic["benign_blocks"]
                            - nested["benign_blocks"]
                        ),
                        "evaluation_miss_difference": (
                            nested["evaluation_misses"]
                            - generic["evaluation_misses"]
                        ),
                    }
                )
        comparisons[baseline] = {
            "paired_deployments": len(paired),
            "nested_lower_shift": sum(
                row["shift_gain"] > 0 for row in paired
            ),
            "nested_avoids_benign_blocks": sum(
                row["benign_blocks_avoided"] > 0 for row in paired
            ),
            "total_benign_blocks_avoided": sum(
                row["benign_blocks_avoided"] for row in paired
            ),
            "total_additional_evaluation_misses": sum(
                row["evaluation_miss_difference"] for row in paired
            ),
            "paired_rows": paired,
        }
    return comparisons


def main() -> None:
    args = parse_args()
    score_root = (
        args.score_root.resolve()
        if args.score_root is not None
        else None
    )
    settings = []
    for policy in recorded_policies():
        for judge in JUDGES:
            for step in GRID_STEPS:
                settings.append(
                    one_setting(
                        policy,
                        judge,
                        policy.roles,
                        step,
                        score_root,
                    )
                )
    input_paths = [Path(__file__).resolve()]
    if score_root is None:
        for judge in JUDGES:
            input_paths.extend(
                [
                    ROOT / "data" / f"constructed_scores_{judge}.jsonl",
                    ROOT / "data" / f"natural_scores_{judge}.jsonl",
                ]
            )
    else:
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
        "experiment": "matched_grid_resolution_and_fwer_study",
        "configuration": {
            "delta": DELTA,
            "beta": BETA,
            "grid_interval": [0.0, 0.5],
            "grid_steps": list(GRID_STEPS),
            "split_seeds": SPLIT_SEEDS,
            "selection": (
                "least aggressive certified shift; all methods use the same "
                "scores, split, candidates, and exact binomial p-values"
            ),
            "score_source": (
                "historical archived score rows"
                if score_root is None
                else "fully archived office judge rerun"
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
