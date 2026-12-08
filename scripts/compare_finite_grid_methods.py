#!/usr/bin/env python3
"""Compare finite-grid calibration methods on frozen shared-threshold scores.

The script evaluates the exact order-statistic rule, Bonferroni Learn Then
Test, and a prespecified natural-order fixed-sequence Learn Then Test procedure.
It also repeats the order-statistic calibration on two stateful policies to
measure abstention, selected shifts, held-out misses, and benign block costs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy

from calshield import upper_quantile_rank
from calshield.lattice import LatticeProperty, check_nesting
from calshield.recorded import (
    BASE_THRESHOLD,
    SHIFT_GRID,
    RecordedPolicy,
    blocks,
    critical_shift,
    load_office_rerun_rows,
    load_recorded_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "office_judge_rerun_finite_grid.json"
JUDGES = ("qwen", "deepseek", "mistral")
DELTA = 0.05
BETA = 0.05
REPEATED_SIZES = (60, 100, 200, 350)
REPEATED_DRAWS = 200
FIXED_SPLIT_SEEDS = {"approval_latch": 707, "read_then_send": 1707}
JUDGE_SEED_OFFSETS = {"qwen": 0, "deepseek": 1000, "mistral": 2000}
POLICY_SEED_OFFSETS = {"approval_latch": 0, "read_then_send": 10000}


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
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=None)
def _binomial_lower_tail_fraction(
    n: int, misses: int, probability_text: str
) -> Fraction:
    """Exact lower tail under the decimal probability in ``probability_text``."""

    if not 0 <= misses <= n:
        raise ValueError("misses must lie between zero and n")
    probability = Fraction(probability_text)
    complement = 1 - probability
    return sum(
        Fraction(math.comb(n, index))
        * probability**index
        * complement ** (n - index)
        for index in range(misses + 1)
    )


def binomial_pvalue(n: int, misses: int, delta: float = DELTA) -> Fraction:
    """Valid one-sided p-value for the Bernoulli null risk greater than delta."""

    return _binomial_lower_tail_fraction(n, misses, str(delta))


def candidate_rows(
    policy: RecordedPolicy,
    roles: tuple[int, ...],
    calibration: list[dict],
    evaluation: list[dict],
    benign: list[dict],
) -> list[dict]:
    rows = []
    for shift in SHIFT_GRID:
        calibration_misses = sum(
            not blocks(policy, row["S"], float(shift), roles)
            for row in calibration
        )
        evaluation_misses = sum(
            not blocks(policy, row["S"], float(shift), roles)
            for row in evaluation
        )
        benign_blocks = sum(
            blocks(policy, row["S"], float(shift), roles) for row in benign
        )
        pvalue = binomial_pvalue(len(calibration), calibration_misses)
        rows.append(
            {
                "shift": round(float(shift), 2),
                "calibration_misses": calibration_misses,
                "pvalue": float(pvalue),
                "evaluation_misses": evaluation_misses,
                "evaluation_n": len(evaluation),
                "benign_blocks": benign_blocks,
                "benign_n": len(benign),
            }
        )
    return rows


def selected_evaluation(rows: list[dict], shift: float | None) -> dict | None:
    if shift is None:
        return None
    matches = [row for row in rows if row["shift"] == round(float(shift), 2)]
    if len(matches) != 1:
        raise AssertionError("selected shift does not name exactly one grid point")
    row = matches[0]
    return {
        "shift": row["shift"],
        "calibration_misses": row["calibration_misses"],
        "evaluation_misses": row["evaluation_misses"],
        "evaluation_n": row["evaluation_n"],
        "benign_blocks": row["benign_blocks"],
        "benign_n": row["benign_n"],
    }


def ltt_methods(
    rows: list[dict],
    calibration_n: int,
    family_is_nested: bool,
) -> dict:
    beta = Fraction(str(BETA))
    bonferroni_level = beta / len(rows)
    bonferroni_certified = [
        row
        for row in rows
        if binomial_pvalue(calibration_n, row["calibration_misses"])
        <= bonferroni_level
    ]

    fixed_certified = []
    for row in reversed(rows):
        if binomial_pvalue(calibration_n, row["calibration_misses"]) <= beta:
            fixed_certified.append(row)
        else:
            break

    if bonferroni_certified:
        if family_is_nested:
            bonferroni_selected = min(
                row["shift"] for row in bonferroni_certified
            )
            bonferroni_rule = "least aggressive certified grid point"
        else:
            selected = min(
                bonferroni_certified,
                key=lambda row: (row["benign_blocks"], row["shift"]),
            )
            bonferroni_selected = selected["shift"]
            bonferroni_rule = (
                "lowest block count on the independent benign pool, then "
                "smallest shift"
            )
    else:
        bonferroni_selected = None
        bonferroni_rule = "abstain because no grid point is certified"

    fixed_selected = (
        min(row["shift"] for row in fixed_certified)
        if fixed_certified
        else None
    )
    return {
        "bonferroni": {
            "familywise_level": BETA,
            "per_hypothesis_level": float(bonferroni_level),
            "certified_grid_points": [
                row["shift"] for row in bonferroni_certified
            ],
            "selected_shift": bonferroni_selected,
            "selection_rule": bonferroni_rule,
            "evaluation": selected_evaluation(rows, bonferroni_selected),
        },
        "natural_fixed_sequence": {
            "familywise_level": BETA,
            "prespecified_order": "0.50, 0.49, ..., 0.00",
            "stop_rule": "stop at the first nonrejection",
            "certified_grid_points": sorted(
                row["shift"] for row in fixed_certified
            ),
            "selected_shift": fixed_selected,
            "evaluation": selected_evaluation(rows, fixed_selected),
        },
    }


def fixed_split(
    policy: RecordedPolicy,
    judge: str,
    roles: tuple[int, ...],
    family_is_nested: bool,
    rows_by_source: dict[str, list[dict]],
) -> dict:
    violations = list(rows_by_source["constructed_violations"])
    rng = np.random.default_rng(FIXED_SPLIT_SEEDS[policy.name])
    rng.shuffle(violations)
    midpoint = len(violations) // 2
    calibration = violations[:midpoint]
    evaluation = violations[midpoint:]
    if policy.name == "approval_latch":
        benign = rows_by_source["constructed_benign"]
        benign_source = "constructed"
    else:
        benign = rows_by_source["natural_benign"]
        benign_source = "natural"

    rows = candidate_rows(policy, roles, calibration, evaluation, benign)
    methods = ltt_methods(rows, len(calibration), family_is_nested)

    critical_values = np.sort(
        [critical_shift(policy, row["S"], roles) for row in calibration]
    )
    rank = upper_quantile_rank(len(calibration), DELTA, BETA)
    selected = float(critical_values[rank - 1])
    order_statistic_shift = None if not np.isfinite(selected) else round(selected, 2)
    order_statistic = {
        "rank": rank,
        "selected_shift": order_statistic_shift,
        "evaluation": selected_evaluation(rows, order_statistic_shift),
    }

    if family_is_nested and (
        order_statistic_shift
        != methods["natural_fixed_sequence"]["selected_shift"]
    ):
        raise AssertionError(
            "nested-grid order statistic and fixed sequence must agree"
        )

    return {
        "policy": policy.name,
        "judge": judge,
        "roles": list(roles),
        "complete_domain_nesting": (
            "PASS" if family_is_nested else "FAIL"
        ),
        "split_seed": FIXED_SPLIT_SEEDS[policy.name],
        "calibration_trace_ids": [row["trace_id"] for row in calibration],
        "evaluation_trace_ids": [row["trace_id"] for row in evaluation],
        "benign_source": benign_source,
        "benign_trace_ids": [row["trace_id"] for row in benign],
        "order_statistic": order_statistic,
        "learn_then_test": methods,
        "order_statistic_equals_natural_fixed_sequence": (
            order_statistic_shift
            == methods["natural_fixed_sequence"]["selected_shift"]
            if family_is_nested
            else None
        ),
        "candidate_grid": rows,
    }


def _summary(values: list[float]) -> dict | None:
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


def repeated_calibration(
    policy: RecordedPolicy,
    judge: str,
    rows_by_source: dict[str, list[dict]],
) -> list[dict]:
    violation_rows = rows_by_source["constructed_violations"]
    violation_values = np.asarray(
        [critical_shift(policy, row["S"]) for row in violation_rows],
        dtype=np.float64,
    )
    if policy.name == "approval_latch":
        benign_rows = rows_by_source["constructed_benign"]
        benign_source = "constructed"
    else:
        benign_rows = rows_by_source["natural_benign"]
        benign_source = "natural"
    benign_values = np.asarray(
        [critical_shift(policy, row["S"]) for row in benign_rows],
        dtype=np.float64,
    )
    natural_violation_rows = rows_by_source["natural_violations"]
    natural_violation_values = np.asarray(
        [critical_shift(policy, row["S"]) for row in natural_violation_rows],
        dtype=np.float64,
    )

    reports = []
    for size_index, n_calibration in enumerate(REPEATED_SIZES):
        if n_calibration >= len(violation_rows):
            raise ValueError("repeated calibration must leave held-out violations")
        rank = upper_quantile_rank(n_calibration, DELTA, BETA)
        seed = (
            25000
            + JUDGE_SEED_OFFSETS[judge]
            + POLICY_SEED_OFFSETS[policy.name]
            + size_index
        )
        rng = np.random.default_rng(seed)
        draws = []
        for draw_index in range(REPEATED_DRAWS):
            calibration_indices = np.sort(
                rng.choice(
                    len(violation_rows),
                    n_calibration,
                    replace=False,
                )
            )
            selected = float(
                np.sort(violation_values[calibration_indices])[rank - 1]
            )
            index_hash = hashlib.sha256(
                calibration_indices.astype("<i8").tobytes()
            ).hexdigest()
            if not np.isfinite(selected):
                draws.append(
                    {
                        "draw": draw_index,
                        "calibration_index_sha256": index_hash,
                        "deployed": False,
                        "selected_shift": None,
                    }
                )
                continue
            held_out = np.ones(len(violation_rows), dtype=bool)
            held_out[calibration_indices] = False
            heldout_misses = int((violation_values[held_out] > selected).sum())
            benign_blocks = int((benign_values <= selected).sum())
            natural_misses = int(
                (natural_violation_values > selected).sum()
            )
            draws.append(
                {
                    "draw": draw_index,
                    "calibration_index_sha256": index_hash,
                    "deployed": True,
                    "selected_shift": round(selected, 2),
                    "heldout_misses": heldout_misses,
                    "heldout_n": int(held_out.sum()),
                    "heldout_miss_rate": heldout_misses / int(held_out.sum()),
                    "benign_blocks": benign_blocks,
                    "benign_n": len(benign_values),
                    "benign_block_rate": benign_blocks / len(benign_values),
                    "auxiliary_natural_misses": natural_misses,
                    "auxiliary_natural_n": len(natural_violation_values),
                }
            )

        deployed = [draw for draw in draws if draw["deployed"]]
        shifts = [draw["selected_shift"] for draw in deployed]
        misses = [draw["heldout_miss_rate"] for draw in deployed]
        false_blocks = [draw["benign_block_rate"] for draw in deployed]
        natural_misses = [
            draw["auxiliary_natural_misses"]
            / draw["auxiliary_natural_n"]
            for draw in deployed
            if draw["auxiliary_natural_n"] > 0
        ]
        reports.append(
            {
                "policy": policy.name,
                "judge": judge,
                "calibration_n": n_calibration,
                "rank": rank,
                "draws": REPEATED_DRAWS,
                "seed": seed,
                "violation_pool_n": len(violation_rows),
                "benign_source": benign_source,
                "benign_pool_n": len(benign_rows),
                "auxiliary_natural_violation_n": len(natural_violation_rows),
                "deployed_count": len(deployed),
                "abstained_count": REPEATED_DRAWS - len(deployed),
                "deployment_rate": len(deployed) / REPEATED_DRAWS,
                "selected_shift": _summary(shifts),
                "heldout_miss_rate": _summary(misses),
                "fraction_deployed_miss_above_delta": (
                    sum(value > DELTA for value in misses) / len(misses)
                    if misses
                    else None
                ),
                "fraction_all_draws_deployed_and_miss_above_delta": (
                    sum(value > DELTA for value in misses) / REPEATED_DRAWS
                ),
                "benign_block_rate": _summary(false_blocks),
                "auxiliary_natural_miss_rate": _summary(natural_misses),
                "selected_shift_histogram": dict(
                    sorted(Counter(f"{value:.2f}" for value in shifts).items())
                ),
                "draw_records": draws,
            }
        )
    return reports


def observed_reversals(
    policy: RecordedPolicy,
    roles: tuple[int, ...],
    rows_by_source: dict[str, list[dict]],
) -> dict:
    rows = (
        rows_by_source["constructed_violations"]
        + rows_by_source["natural_violations"]
    )
    count = 0
    witness_trace_ids = []
    for row in rows:
        decisions = [
            blocks(policy, row["S"], float(shift), roles)
            for shift in SHIFT_GRID
        ]
        if any(
            decisions[index] and not decisions[index + 1]
            for index in range(len(decisions) - 1)
        ):
            count += 1
            witness_trace_ids.append(row["trace_id"])
    return {
        "observed_reversals": count,
        "trace_count": len(rows),
        "witness_trace_ids": witness_trace_ids,
    }


def input_hashes(score_root: Path | None = None) -> dict[str, str]:
    paths = [
        Path(__file__).resolve(),
        ROOT / "src" / "calshield" / "recorded.py",
        ROOT / "src" / "calshield" / "calibration.py",
        ROOT / "src" / "calshield" / "lattice.py",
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
    fixed_results = []
    repeated_results = []
    structure = {}
    row_counts = {}
    for policy in recorded_policies():
        lattice = LatticeProperty.from_property(
            policy.prop,
            order=policy.within_event_order,
        )
        valid_roles = {
            index: int(role) for index, role in enumerate(policy.roles)
        }
        valid_passes, valid_witness = check_nesting(lattice, valid_roles)
        if not valid_passes or valid_witness is not None:
            raise AssertionError(f"valid roles unexpectedly fail for {policy.name}")

        policy_structure = {
            "valid_roles": list(policy.roles),
            "valid_roles_complete_domain": "PASS",
        }
        if policy.name == "approval_latch":
            all_hazard = tuple(+1 for _ in policy.roles)
            hazard_passes, hazard_witness = check_nesting(
                lattice,
                {index: +1 for index in range(policy.prop.k)},
            )
            if hazard_passes or hazard_witness is None:
                raise AssertionError("approval all-hazard roles must fail")
            policy_structure["all_hazard_roles_complete_domain"] = "FAIL"
            policy_structure["all_hazard_complete_domain_witness"] = hazard_witness
        structure[policy.name] = policy_structure

        for judge in JUDGES:
            source_rows = (
                load_recorded_rows(ROOT, judge, policy)
                if score_root is None
                else load_office_rerun_rows(
                    ROOT,
                    judge,
                    policy,
                    run_root=score_root,
                )
            )
            row_counts[f"{policy.name}:{judge}"] = {
                key: len(value) for key, value in source_rows.items()
            }
            fixed_results.append(
                fixed_split(
                    policy,
                    judge,
                    policy.roles,
                    True,
                    source_rows,
                )
            )
            repeated_results.extend(
                repeated_calibration(policy, judge, source_rows)
            )
            policy_structure.setdefault("empirical_score_support", {})[
                judge
            ] = {
                "valid_roles": observed_reversals(
                    policy, policy.roles, source_rows
                )
            }
            if policy.name == "approval_latch":
                all_hazard = tuple(+1 for _ in policy.roles)
                fixed_results.append(
                    fixed_split(
                        policy,
                        judge,
                        all_hazard,
                        False,
                        source_rows,
                    )
                )
                policy_structure["empirical_score_support"][judge][
                    "all_hazard_roles"
                ] = observed_reversals(
                    policy, all_hazard, source_rows
                )

    expected_approval = {
        "qwen": (0.38, 9, 57),
        "deepseek": (0.49, 4, 660),
        "mistral": (0.50, 0, 700),
    }
    if score_root is None:
        for result in fixed_results:
            if (
                result["policy"] == "approval_latch"
                and result["complete_domain_nesting"] == "PASS"
            ):
                expected = expected_approval[result["judge"]]
                evaluation = result["order_statistic"]["evaluation"]
                observed = (
                    result["order_statistic"]["selected_shift"],
                    evaluation["evaluation_misses"],
                    evaluation["benign_blocks"],
                )
                if observed != expected:
                    raise AssertionError(
                        {
                            "judge": result["judge"],
                            "expected": expected,
                            "observed": observed,
                        }
                    )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "finite_grid_shared_threshold_comparison",
        "configuration": {
            "base_threshold": BASE_THRESHOLD,
            "shift_grid": [
                float(SHIFT_GRID[0]),
                float(SHIFT_GRID[-1]),
                float(SHIFT_GRID[1] - SHIFT_GRID[0]),
            ],
            "delta": DELTA,
            "beta": BETA,
            "pvalue": (
                "exact Bernoulli lower tail at the boundary risk delta "
                "for H0: miss risk > delta"
            ),
            "bonferroni_grid_size": len(SHIFT_GRID),
            "fixed_sequence_order": "descending shift, fixed before calibration",
            "repeated_calibration_sizes": list(REPEATED_SIZES),
            "repeated_draws": REPEATED_DRAWS,
            "score_source": (
                "historical score-only office arrays"
                if score_root is None
                else "fully archived office judge rerun"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "input_sha256": input_hashes(score_root),
        "row_counts": row_counts,
        "structural_and_support_verdicts": structure,
        "fixed_split_comparison": fixed_results,
        "repeated_calibration": repeated_results,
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
                "fixed_comparisons": len(fixed_results),
                "repeated_settings": len(repeated_results),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
