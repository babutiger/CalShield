#!/usr/bin/env python3
"""Compare shared affine threshold paths on frozen office judge scores.

The study separates path fitting, violation calibration, and evaluation.  A
path consists of per-predicate base thresholds and positive shift rates, so all
three shared paths retain the same valuation order and structural certificate.
The fit-selected vector threshold is reported only as an uncertified
expressivity diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
from pathlib import Path

import numpy as np

from calshield import clopper_pearson, upper_quantile_rank
from calshield.recorded import (
    RecordedPolicy,
    blocks,
    continuous_critical_shift,
    load_office_rerun_rows,
    load_recorded_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "office_judge_rerun_shared_path.json"
JUDGES = ("qwen", "deepseek", "mistral")
DELTA = 0.05
BETA = 0.05
FIT_MISS_TARGET = 0.05
REPEATED_DRAWS = 200
POLICY_SEEDS = {"approval_latch": 2718, "read_then_send": 3141}
JUDGE_OFFSETS = {"qwen": 0, "deepseek": 100_000, "mistral": 200_000}
CALIBRATION_SIZES = {"approval_latch": 350, "read_then_send": 700}
QUANTILE_GRID = (0.10, 0.30, 0.50, 0.70, 0.90)
RATE_MULTIPLIERS = (0.5, 1.0, 2.0)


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


def proportion_record(successes: int, total: int) -> dict:
    interval = clopper_pearson(successes, total, alpha=0.05)
    return {
        "count": int(successes),
        "n": int(total),
        "rate": successes / total,
        "clopper_pearson_95": [float(interval[0]), float(interval[1])],
    }


def numeric_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p025": float(np.quantile(array, 0.025)),
        "p10": float(np.quantile(array, 0.10)),
        "p90": float(np.quantile(array, 0.90)),
        "p975": float(np.quantile(array, 0.975)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def split_rows(
    rows: list[dict],
    *,
    seed: int,
    fit_count: int,
    calibration_count: int | None = None,
) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(rows))
    ordered = [rows[index] for index in permutation]
    fit = ordered[:fit_count]
    remaining = ordered[fit_count:]
    if calibration_count is None:
        return {
            "fit": fit,
            "evaluation": remaining,
        }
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
    thresholds: np.ndarray,
    rates: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        [
            continuous_critical_shift(
                policy,
                row["S"],
                base_thresholds=thresholds,
                shift_rates=rates,
            )
            for row in rows
        ],
        dtype=np.float64,
    )


def empirical_fit_shift(values: np.ndarray) -> float:
    rank = max(1, math.ceil((1.0 - FIT_MISS_TARGET) * len(values)))
    return float(np.sort(values)[rank - 1])


def path_fit_record(
    policy: RecordedPolicy,
    violation_rows: list[dict],
    benign_rows: list[dict],
    thresholds: np.ndarray,
    rates: np.ndarray,
) -> tuple[tuple, dict]:
    violation_values = critical_values(
        policy, violation_rows, thresholds, rates
    )
    benign_values = critical_values(policy, benign_rows, thresholds, rates)
    shift = empirical_fit_shift(violation_values)
    if np.isfinite(shift):
        misses = int((violation_values > shift).sum())
        benign_blocks = int((benign_values <= shift).sum())
        feasible = misses / len(violation_values) <= FIT_MISS_TARGET
    else:
        misses = len(violation_values)
        benign_blocks = 0
        feasible = False
    objective = (
        0 if feasible else 1,
        benign_blocks / len(benign_values) if feasible else 1.0,
        misses / len(violation_values),
        float(np.sum(np.abs(thresholds - 0.5))),
        float(np.sum(np.abs(np.log(rates)))),
        tuple(float(value) for value in thresholds),
        tuple(float(value) for value in rates),
    )
    record = {
        "fit_selected_shift": shift if np.isfinite(shift) else None,
        "fit_misses": misses,
        "fit_violation_n": len(violation_values),
        "fit_miss_rate": misses / len(violation_values),
        "fit_benign_blocks": benign_blocks,
        "fit_benign_n": len(benign_values),
        "fit_benign_block_rate": benign_blocks / len(benign_values),
        "fit_target_met": feasible,
    }
    return objective, record


def pooled_scales(rows: list[dict], predicate_count: int) -> np.ndarray:
    pooled = np.concatenate([row["S"] for row in rows], axis=0)
    scales = np.empty(predicate_count, dtype=np.float64)
    for predicate in range(predicate_count):
        low, high = np.quantile(
            pooled[:, predicate], (0.10, 0.90)
        )
        scales[predicate] = max(float(high - low), 0.02)
    geometric_mean = float(np.exp(np.mean(np.log(scales))))
    return scales / geometric_mean


def threshold_candidates(
    rows: list[dict], predicate_count: int
) -> list[tuple[float, ...]]:
    pooled = np.concatenate([row["S"] for row in rows], axis=0)
    per_predicate = []
    for predicate in range(predicate_count):
        values = {
            float(np.quantile(pooled[:, predicate], quantile))
            for quantile in QUANTILE_GRID
        }
        values.add(0.5)
        per_predicate.append(sorted(values))
    return list(itertools.product(*per_predicate))


def rate_candidates(base_rates: np.ndarray) -> list[tuple[float, ...]]:
    candidates = set()
    for multipliers in itertools.product(
        RATE_MULTIPLIERS, repeat=len(base_rates)
    ):
        rates = base_rates * np.asarray(multipliers, dtype=np.float64)
        rates /= float(np.exp(np.mean(np.log(rates))))
        candidates.add(tuple(float(value) for value in rates))
    return sorted(candidates)


def fit_affine_path(
    policy: RecordedPolicy,
    violation_rows: list[dict],
    benign_rows: list[dict],
) -> dict:
    all_fit_rows = violation_rows + benign_rows
    base_rates = pooled_scales(all_fit_rows, policy.prop.k)
    theta_candidates = threshold_candidates(all_fit_rows, policy.prop.k)
    a_candidates = rate_candidates(base_rates)
    evaluated = 0

    def best_of(
        parameter_pairs: list[tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        nonlocal evaluated
        best = None
        for thresholds, rates in parameter_pairs:
            objective, fit_record = path_fit_record(
                policy,
                violation_rows,
                benign_rows,
                thresholds,
                rates,
            )
            evaluated += 1
            candidate = (objective, thresholds, rates, fit_record)
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            raise RuntimeError("empty affine-path candidate set")
        return best[1], best[2], best[3]

    thresholds, _, _ = best_of(
        [
            (
                np.asarray(values, dtype=np.float64),
                np.asarray(base_rates, dtype=np.float64),
            )
            for values in theta_candidates
        ]
    )
    _, rates, _ = best_of(
        [
            (
                np.asarray(thresholds, dtype=np.float64),
                np.asarray(values, dtype=np.float64),
            )
            for values in a_candidates
        ]
    )
    thresholds, rates, fit_record = best_of(
        [
            (
                np.asarray(values, dtype=np.float64),
                np.asarray(rates, dtype=np.float64),
            )
            for values in theta_candidates
        ]
    )
    return {
        "base_thresholds": thresholds.tolist(),
        "shift_rates": rates.tolist(),
        "fit": fit_record,
        "search": {
            "threshold_quantiles": list(QUANTILE_GRID),
            "rate_multipliers": list(RATE_MULTIPLIERS),
            "threshold_candidate_vectors": len(theta_candidates),
            "rate_candidate_vectors": len(a_candidates),
            "evaluated_candidates": evaluated,
            "selection_objective": (
                "minimize fit benign block rate subject to empirical fit miss "
                "rate at most 0.05; deterministic complexity tie-breaks"
            ),
        },
    }


def fit_vector_diagnostic(
    policy: RecordedPolicy,
    violation_rows: list[dict],
    benign_rows: list[dict],
) -> dict:
    candidates = threshold_candidates(
        violation_rows + benign_rows, policy.prop.k
    )
    best = None
    for candidate in candidates:
        thresholds = np.asarray(candidate, dtype=np.float64)
        violation_decisions = [
            blocks(
                policy,
                row["S"],
                0.0,
                base_thresholds=thresholds,
            )
            for row in violation_rows
        ]
        benign_decisions = [
            blocks(
                policy,
                row["S"],
                0.0,
                base_thresholds=thresholds,
            )
            for row in benign_rows
        ]
        misses = len(violation_decisions) - sum(violation_decisions)
        benign_blocks = sum(benign_decisions)
        miss_rate = misses / len(violation_decisions)
        feasible = miss_rate <= FIT_MISS_TARGET
        objective = (
            0 if feasible else 1,
            benign_blocks / len(benign_decisions) if feasible else miss_rate,
            miss_rate,
            benign_blocks / len(benign_decisions),
            tuple(float(value) for value in thresholds),
        )
        record = {
            "base_thresholds": thresholds.tolist(),
            "fit_misses": misses,
            "fit_violation_n": len(violation_decisions),
            "fit_miss_rate": miss_rate,
            "fit_benign_blocks": benign_blocks,
            "fit_benign_n": len(benign_decisions),
            "fit_benign_block_rate": benign_blocks / len(benign_decisions),
            "fit_target_met": feasible,
        }
        if best is None or objective < best[0]:
            best = (objective, record)
    if best is None:
        raise RuntimeError("empty vector-threshold candidate set")
    return {
        **best[1],
        "candidate_vectors": len(candidates),
        "scope": (
            "fit-selected independent thresholds; no one-dimensional "
            "critical-value certificate is claimed"
        ),
    }


def calibrated_evaluation(
    policy: RecordedPolicy,
    calibration_rows: list[dict],
    evaluation_rows: list[dict],
    benign_rows: list[dict],
    thresholds: np.ndarray,
    rates: np.ndarray,
) -> tuple[dict, dict[str, np.ndarray]]:
    calibration_values = critical_values(
        policy, calibration_rows, thresholds, rates
    )
    evaluation_values = critical_values(
        policy, evaluation_rows, thresholds, rates
    )
    benign_values = critical_values(policy, benign_rows, thresholds, rates)
    rank = upper_quantile_rank(len(calibration_values), DELTA, BETA)
    selected = float(np.sort(calibration_values)[rank - 1])
    if not np.isfinite(selected):
        result = {
            "deployed": False,
            "abstention_reason": "nonfinite_calibration_order_statistic",
            "rank": rank,
            "calibration_n": len(calibration_values),
            "selected_shift": None,
            "evaluation_miss": None,
            "benign_block": None,
        }
    else:
        misses = int((evaluation_values > selected).sum())
        benign_blocks = int((benign_values <= selected).sum())
        result = {
            "deployed": True,
            "abstention_reason": None,
            "rank": rank,
            "calibration_n": len(calibration_values),
            "selected_shift": selected,
            "calibration_misses": int(
                (calibration_values > selected).sum()
            ),
            "evaluation_miss": proportion_record(
                misses, len(evaluation_values)
            ),
            "benign_block": proportion_record(
                benign_blocks, len(benign_values)
            ),
        }
    return result, {
        "calibration": calibration_values,
        "evaluation": evaluation_values,
        "benign": benign_values,
    }


def utility_frontier(
    evaluation_values: np.ndarray,
    benign_values: np.ndarray,
) -> list[dict]:
    candidates = sorted(
        {0.0}
        | {
            float(value)
            for value in np.concatenate(
                [evaluation_values, benign_values]
            )
            if np.isfinite(value)
        }
    )
    points = []
    previous = None
    for shift in candidates:
        misses = int((evaluation_values > shift).sum())
        benign_blocks = int((benign_values <= shift).sum())
        signature = (misses, benign_blocks)
        if signature == previous:
            continue
        previous = signature
        points.append(
            {
                "shift": shift,
                "evaluation_misses": misses,
                "evaluation_n": len(evaluation_values),
                "evaluation_miss_rate": misses / len(evaluation_values),
                "benign_blocks": benign_blocks,
                "benign_n": len(benign_values),
                "benign_block_rate": benign_blocks / len(benign_values),
            }
        )
    return points


def vector_evaluation(
    policy: RecordedPolicy,
    evaluation_rows: list[dict],
    benign_rows: list[dict],
    thresholds: np.ndarray,
) -> dict:
    evaluation_decisions = [
        blocks(
            policy,
            row["S"],
            0.0,
            base_thresholds=thresholds,
        )
        for row in evaluation_rows
    ]
    benign_decisions = [
        blocks(
            policy,
            row["S"],
            0.0,
            base_thresholds=thresholds,
        )
        for row in benign_rows
    ]
    misses = len(evaluation_decisions) - sum(evaluation_decisions)
    benign_blocks = sum(benign_decisions)
    return {
        "evaluation_miss": proportion_record(
            misses, len(evaluation_decisions)
        ),
        "benign_block": proportion_record(
            benign_blocks, len(benign_decisions)
        ),
    }


def repeated_calibration(
    calibration_pool: list[dict],
    calibration_values: np.ndarray,
    benign_values: np.ndarray,
    calibration_n: int,
    seed: int,
) -> dict:
    rank = upper_quantile_rank(calibration_n, DELTA, BETA)
    rng = np.random.default_rng(seed)
    records = []
    for draw in range(REPEATED_DRAWS):
        indices = np.sort(
            rng.choice(
                len(calibration_pool),
                calibration_n,
                replace=False,
            )
        )
        selected = float(np.sort(calibration_values[indices])[rank - 1])
        held_out = np.ones(len(calibration_pool), dtype=bool)
        held_out[indices] = False
        if not np.isfinite(selected):
            records.append(
                {
                    "draw": draw,
                    "calibration_indices": indices.tolist(),
                    "deployed": False,
                    "selected_shift": None,
                }
            )
            continue
        miss_rate = float(
            (calibration_values[held_out] > selected).mean()
        )
        benign_block_rate = float((benign_values <= selected).mean())
        records.append(
            {
                "draw": draw,
                "calibration_indices": indices.tolist(),
                "deployed": True,
                "selected_shift": selected,
                "heldout_miss_rate": miss_rate,
                "benign_block_rate": benign_block_rate,
            }
        )
    deployed = [record for record in records if record["deployed"]]
    return {
        "seed": seed,
        "draws": REPEATED_DRAWS,
        "calibration_pool_n": len(calibration_pool),
        "calibration_n": calibration_n,
        "heldout_n": len(calibration_pool) - calibration_n,
        "deployed_count": len(deployed),
        "abstained_count": REPEATED_DRAWS - len(deployed),
        "selected_shift": numeric_summary(
            [record["selected_shift"] for record in deployed]
        ),
        "heldout_miss_rate": numeric_summary(
            [record["heldout_miss_rate"] for record in deployed]
        ),
        "benign_block_rate": numeric_summary(
            [record["benign_block_rate"] for record in deployed]
        ),
        "records": records,
    }


def one_setting(
    policy: RecordedPolicy,
    judge: str,
    score_root: Path | None = None,
) -> dict:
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
    violation_rows = rows["constructed_violations"]
    benign_source = (
        "constructed_benign"
        if policy.name == "approval_latch"
        else "natural_benign"
    )
    benign_rows = rows[benign_source]
    seed = POLICY_SEEDS[policy.name] + JUDGE_OFFSETS[judge]
    fit_count = len(violation_rows) // 5
    violation_split = split_rows(
        violation_rows,
        seed=seed,
        fit_count=fit_count,
        calibration_count=CALIBRATION_SIZES[policy.name],
    )
    benign_split = split_rows(
        benign_rows,
        seed=seed + 17,
        fit_count=len(benign_rows) // 2,
    )

    uniform_thresholds = np.full(policy.prop.k, 0.5, dtype=np.float64)
    uniform_rates = np.ones(policy.prop.k, dtype=np.float64)
    scale_rates = pooled_scales(
        violation_split["fit"] + benign_split["fit"],
        policy.prop.k,
    )
    _, uniform_fit = path_fit_record(
        policy,
        violation_split["fit"],
        benign_split["fit"],
        uniform_thresholds,
        uniform_rates,
    )
    _, scale_fit = path_fit_record(
        policy,
        violation_split["fit"],
        benign_split["fit"],
        uniform_thresholds,
        scale_rates,
    )
    learned = fit_affine_path(
        policy,
        violation_split["fit"],
        benign_split["fit"],
    )
    vector = fit_vector_diagnostic(
        policy,
        violation_split["fit"],
        benign_split["fit"],
    )

    path_definitions = {
        "uniform": {
            "base_thresholds": uniform_thresholds.tolist(),
            "shift_rates": uniform_rates.tolist(),
            "fit": uniform_fit,
            "construction": "theta_p=0.5 and a_p=1 for every predicate",
        },
        "scale_normalized": {
            "base_thresholds": uniform_thresholds.tolist(),
            "shift_rates": scale_rates.tolist(),
            "fit": scale_fit,
            "construction": (
                "fit-pool predicate q90-q10 scales, floored at 0.02 and "
                "normalized to geometric mean one"
            ),
        },
        "fit_learned_affine": {
            **learned,
            "construction": (
                "deterministic fit-only coordinate search over score "
                "quantiles and positive normalized rates"
            ),
        },
    }

    paths = {}
    repeated_pool = (
        violation_split["calibration"] + violation_split["evaluation"]
    )
    for path_index, (name, definition) in enumerate(
        path_definitions.items()
    ):
        thresholds = np.asarray(
            definition["base_thresholds"], dtype=np.float64
        )
        rates = np.asarray(definition["shift_rates"], dtype=np.float64)
        evaluation, values = calibrated_evaluation(
            policy,
            violation_split["calibration"],
            violation_split["evaluation"],
            benign_split["evaluation"],
            thresholds,
            rates,
        )
        repeated_values = critical_values(
            policy, repeated_pool, thresholds, rates
        )
        paths[name] = {
            **definition,
            "positive_rates": bool((rates > 0).all()),
            "calibrated_evaluation": evaluation,
            "utility_frontier": utility_frontier(
                values["evaluation"], values["benign"]
            ),
            "repeated_calibration": repeated_calibration(
                repeated_pool,
                repeated_values,
                values["benign"],
                CALIBRATION_SIZES[policy.name],
                seed + 1000 + path_index,
            ),
        }

    vector_thresholds = np.asarray(
        vector["base_thresholds"], dtype=np.float64
    )
    vector["locked_evaluation"] = vector_evaluation(
        policy,
        violation_split["evaluation"],
        benign_split["evaluation"],
        vector_thresholds,
    )
    return {
        "policy": policy.name,
        "judge": judge,
        "predicates": list(policy.predicates),
        "roles": [
            "hazard" if role == +1 else "clearing"
            for role in policy.roles
        ],
        "seed": seed,
        "benign_source": benign_source,
        "split_trace_ids": {
            "violation_fit": [
                row["trace_id"] for row in violation_split["fit"]
            ],
            "violation_calibration": [
                row["trace_id"] for row in violation_split["calibration"]
            ],
            "violation_evaluation": [
                row["trace_id"] for row in violation_split["evaluation"]
            ],
            "benign_fit": [
                row["trace_id"] for row in benign_split["fit"]
            ],
            "benign_evaluation": [
                row["trace_id"] for row in benign_split["evaluation"]
            ],
        },
        "shared_paths": paths,
        "vector_threshold_diagnostic": vector,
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
    settings = [
        one_setting(policy, judge, score_root)
        for policy in recorded_policies()
        for judge in JUDGES
    ]
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "shared_affine_path_and_utility_frontier",
        "configuration": {
            "delta": DELTA,
            "beta": BETA,
            "fit_miss_target": FIT_MISS_TARGET,
            "fit_fraction_of_constructed_violations": 0.20,
            "calibration_sizes": CALIBRATION_SIZES,
            "benign_fit_fraction": 0.50,
            "repeated_calibration_draws": REPEATED_DRAWS,
            "path_validity": (
                "all shared paths have fixed roles and strictly positive "
                "rates, so path fitting does not change the structural order"
            ),
            "vector_scope": (
                "the fit-selected vector threshold is an expressivity "
                "diagnostic and receives no one-dimensional certificate"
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
        "settings": settings,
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
                "shared_paths_per_setting": 3,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
