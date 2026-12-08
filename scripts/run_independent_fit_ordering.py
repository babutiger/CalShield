#!/usr/bin/env python3
"""Compare independent-fit ordering with prespecified baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy

from calshield import clopper_pearson, upper_quantile_rank
from calshield.recorded import (
    RecordedPolicy,
    continuous_critical_shift,
    load_office_rerun_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
OUTPUT = ROOT / "results" / "independent_fit_ordering.json"
PROTOCOL = ROOT / "protocols" / "structural_repair_and_ordering.md"
JUDGES = ("qwen", "deepseek", "mistral")
DELTA = 0.05
BETA = 0.05
CI_ALPHA = 0.05
POLICY_SEEDS = {"approval_latch": 2718, "read_then_send": 3141}
CALIBRATION_SIZES = {"approval_latch": 350, "read_then_send": 700}
GRID_SIZES = (11, 51, 501)
METHODS = (
    "bonferroni",
    "holm",
    "natural_fixed_sequence",
    "independent_fit_fixed_sequence",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-root", type=Path, default=SCORE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fixed_grid(size: int) -> tuple[float, ...]:
    if size not in GRID_SIZES:
        raise ValueError(f"grid size must be one of {GRID_SIZES}")
    denominator = 2 * (size - 1)
    return tuple(float(Fraction(index, denominator)) for index in range(size))


@lru_cache(maxsize=None)
def binomial_lower_tail(
    n: int,
    misses: int,
    probability_text: str = "0.05",
) -> Fraction:
    if not isinstance(n, int) or not isinstance(misses, int):
        raise TypeError("n and misses must be integers")
    if n < 1 or not 0 <= misses <= n:
        raise ValueError("require n >= 1 and 0 <= misses <= n")
    probability = Fraction(probability_text)
    complement = 1 - probability
    return sum(
        Fraction(math.comb(n, index))
        * probability**index
        * complement ** (n - index)
        for index in range(misses + 1)
    )


def split_trace_ids(
    trace_ids: Sequence[str],
    *,
    seed: int,
    fit_count: int,
    calibration_count: int | None,
) -> dict[str, tuple[str, ...]]:
    normalized = tuple(trace_ids)
    if len(normalized) != len(set(normalized)):
        raise ValueError("trace IDs must be unique before splitting")
    if not 0 < fit_count < len(normalized):
        raise ValueError("fit split must be nonempty and leave held-out rows")
    order = np.random.default_rng(seed).permutation(len(normalized))
    permuted = tuple(normalized[int(index)] for index in order)
    fit = permuted[:fit_count]
    remaining = permuted[fit_count:]
    if calibration_count is None:
        parts = {"fit": fit, "evaluation": remaining}
    else:
        if not 0 < calibration_count < len(remaining):
            raise ValueError(
                "calibration split must be nonempty and leave evaluation rows"
            )
        parts = {
            "fit": fit,
            "calibration": remaining[:calibration_count],
            "evaluation": remaining[calibration_count:],
        }
    sets = [set(values) for values in parts.values()]
    if any(
        sets[left] & sets[right]
        for left in range(len(sets))
        for right in range(left + 1, len(sets))
    ):
        raise AssertionError("split trace IDs overlap")
    if sum(len(values) for values in parts.values()) != len(normalized):
        raise AssertionError("split does not partition the trace IDs")
    return parts


def split_record(parts: dict[str, tuple[str, ...]]) -> dict:
    return {
        name: {
            "n": len(trace_ids),
            "trace_ids": list(trace_ids),
            "trace_id_sha256": canonical_sha256(list(trace_ids)),
        }
        for name, trace_ids in parts.items()
    }


def rows_for_ids(
    rows: Sequence[dict],
    trace_ids: Sequence[str],
) -> list[dict]:
    row_map = {row["trace_id"]: row for row in rows}
    if len(row_map) != len(rows):
        raise ValueError("source rows contain duplicate trace IDs")
    missing = [trace_id for trace_id in trace_ids if trace_id not in row_map]
    if missing:
        raise ValueError(f"split names missing trace IDs: {missing[:3]}")
    return [row_map[trace_id] for trace_id in trace_ids]


def critical_values(
    policy: RecordedPolicy,
    rows: Sequence[dict],
) -> np.ndarray:
    return np.asarray(
        [
            continuous_critical_shift(policy, row["S"], policy.roles)
            for row in rows
        ],
        dtype=np.float64,
    )


def miss_count(values: np.ndarray, shift: float) -> int:
    return int(np.count_nonzero(values > float(shift)))


def block_count(values: np.ndarray, shift: float) -> int:
    return int(np.count_nonzero(values <= float(shift)))


def make_fit_order(
    candidates: Sequence[float],
    fit_violation_values: np.ndarray,
    fit_benign_values: np.ndarray,
) -> tuple[float, ...]:
    """Freeze the protocol's fit-only candidate order."""

    n_fit = len(fit_violation_values)
    if n_fit < 1 or len(fit_benign_values) < 1:
        raise ValueError("fit violation and benign splits must be nonempty")
    evidence = {}
    for shift in candidates:
        misses = miss_count(fit_violation_values, shift)
        evidence[float(shift)] = (
            binomial_lower_tail(n_fit, misses),
            block_count(fit_benign_values, shift),
        )
    return tuple(
        sorted(
            (float(shift) for shift in candidates),
            key=lambda shift: (
                evidence[shift][0],
                evidence[shift][1],
                shift,
            ),
        )
    )


def calibration_pvalues(
    candidates: Sequence[float],
    calibration_values: np.ndarray,
) -> dict[float, Fraction]:
    n = len(calibration_values)
    if n < 1:
        raise ValueError("calibration split must be nonempty")
    return {
        float(shift): binomial_lower_tail(
            n,
            miss_count(calibration_values, shift),
        )
        for shift in candidates
    }


def select_bonferroni(
    candidates: Sequence[float],
    pvalues: dict[float, Fraction],
) -> tuple[float | None, tuple[float, ...], int]:
    level = Fraction("0.05") / len(candidates)
    rejected = tuple(
        float(shift)
        for shift in candidates
        if pvalues[float(shift)] <= level
    )
    return (min(rejected) if rejected else None, rejected, len(candidates))


def select_holm(
    candidates: Sequence[float],
    pvalues: dict[float, Fraction],
) -> tuple[float | None, tuple[float, ...], int]:
    order = tuple(
        sorted(
            (float(shift) for shift in candidates),
            key=lambda shift: (pvalues[shift], shift),
        )
    )
    rejected = []
    tested = 0
    for index, shift in enumerate(order):
        tested += 1
        if pvalues[shift] <= Fraction("0.05") / (len(order) - index):
            rejected.append(shift)
        else:
            break
    frozen = tuple(rejected)
    return (min(frozen) if frozen else None, frozen, tested)


def select_fixed_sequence(
    order: Sequence[float],
    pvalues: dict[float, Fraction],
) -> tuple[float | None, tuple[float, ...], int]:
    rejected = []
    tested = 0
    for raw_shift in order:
        shift = float(raw_shift)
        tested += 1
        if pvalues[shift] <= Fraction("0.05"):
            rejected.append(shift)
        else:
            break
    frozen = tuple(rejected)
    return (min(frozen) if frozen else None, frozen, tested)


def proportion_record(count: int | None, n: int) -> dict:
    if n < 1:
        raise ValueError("evaluation sample must be nonempty")
    if count is None:
        return {"count": None, "n": n, "rate": None, "ci95": None}
    lower, upper = clopper_pearson(count, n, alpha=CI_ALPHA)
    return {
        "count": int(count),
        "n": int(n),
        "rate": count / n,
        "ci95": [lower, upper],
    }


def evaluation_record(
    selected: float | None,
    calibration_values: np.ndarray,
    evaluation_values: np.ndarray,
    benign_evaluation_values: np.ndarray,
) -> dict:
    if selected is None or not np.isfinite(selected):
        return {
            "status": "ABSTAIN",
            "selected_shift": None,
            "calibration_misses": None,
            "calibration_n": len(calibration_values),
            "heldout_violation": proportion_record(
                None, len(evaluation_values)
            ),
            "heldout_benign_blocks": proportion_record(
                None, len(benign_evaluation_values)
            ),
        }
    shift = float(selected)
    return {
        "status": "DEPLOY",
        "selected_shift": shift,
        "calibration_misses": miss_count(calibration_values, shift),
        "calibration_n": len(calibration_values),
        "heldout_violation": proportion_record(
            miss_count(evaluation_values, shift),
            len(evaluation_values),
        ),
        "heldout_benign_blocks": proportion_record(
            block_count(benign_evaluation_values, shift),
            len(benign_evaluation_values),
        ),
    }


def method_record(
    selected: float | None,
    rejected: Sequence[float],
    tested: int,
    pvalues: dict[float, Fraction],
    calibration_values: np.ndarray,
    evaluation_values: np.ndarray,
    benign_evaluation_values: np.ndarray,
) -> dict:
    selected_pvalue = (
        None if selected is None else float(pvalues[float(selected)])
    )
    return {
        "tested_candidates": int(tested),
        "rejected_candidates": len(rejected),
        "rejected_shift_sha256": canonical_sha256(list(rejected)),
        "selected_calibration_pvalue": selected_pvalue,
        **evaluation_record(
            selected,
            calibration_values,
            evaluation_values,
            benign_evaluation_values,
        ),
    }


def validate_global_disjointness(
    violation_parts: dict[str, tuple[str, ...]],
    benign_parts: dict[str, tuple[str, ...]],
) -> None:
    named = {
        f"violation_{name}": set(values)
        for name, values in violation_parts.items()
    }
    named.update(
        {
            f"benign_{name}": set(values)
            for name, values in benign_parts.items()
        }
    )
    names = tuple(named)
    overlaps = {
        f"{names[left]}:{names[right]}": sorted(
            named[names[left]] & named[names[right]]
        )
        for left in range(len(names))
        for right in range(left + 1, len(names))
        if named[names[left]] & named[names[right]]
    }
    if overlaps:
        raise AssertionError(f"fit/calibration/evaluation IDs overlap: {overlaps}")


def policy_splits(
    policy: RecordedPolicy,
    reference_rows: dict[str, list[dict]],
) -> tuple[
    str,
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    violations = reference_rows["constructed_violations"]
    benign_source = (
        "constructed_benign"
        if policy.name == "approval_latch"
        else "natural_benign"
    )
    benign = reference_rows[benign_source]
    seed = POLICY_SEEDS[policy.name]
    violation_parts = split_trace_ids(
        [row["trace_id"] for row in violations],
        seed=seed,
        fit_count=len(violations) // 5,
        calibration_count=CALIBRATION_SIZES[policy.name],
    )
    benign_parts = split_trace_ids(
        [row["trace_id"] for row in benign],
        seed=seed + 17,
        fit_count=len(benign) // 2,
        calibration_count=None,
    )
    validate_global_disjointness(violation_parts, benign_parts)
    return benign_source, violation_parts, benign_parts


def judge_setting(
    policy: RecordedPolicy,
    judge: str,
    rows: dict[str, list[dict]],
    benign_source: str,
    violation_parts: dict[str, tuple[str, ...]],
    benign_parts: dict[str, tuple[str, ...]],
) -> dict:
    violation_rows = rows["constructed_violations"]
    benign_rows = rows[benign_source]
    fit_violation_values = critical_values(
        policy,
        rows_for_ids(violation_rows, violation_parts["fit"]),
    )
    fit_benign_values = critical_values(
        policy,
        rows_for_ids(benign_rows, benign_parts["fit"]),
    )

    # Lock all fit-only orders before computing any calibration/evaluation
    # quantity. The ordering objects below are immutable tuples.
    fit_orders = {
        size: make_fit_order(
            fixed_grid(size),
            fit_violation_values,
            fit_benign_values,
        )
        for size in GRID_SIZES
    }

    calibration_values = critical_values(
        policy,
        rows_for_ids(violation_rows, violation_parts["calibration"]),
    )
    evaluation_values = critical_values(
        policy,
        rows_for_ids(violation_rows, violation_parts["evaluation"]),
    )
    benign_evaluation_values = critical_values(
        policy,
        rows_for_ids(benign_rows, benign_parts["evaluation"]),
    )

    rank = upper_quantile_rank(
        len(calibration_values),
        DELTA,
        BETA,
    )
    continuous_selected = float(
        np.partition(calibration_values, rank - 1)[rank - 1]
    )
    if not np.isfinite(continuous_selected):
        continuous_selected = None

    grid_records = {}
    for size in GRID_SIZES:
        candidates = fixed_grid(size)
        pvalues = calibration_pvalues(candidates, calibration_values)
        bonferroni = select_bonferroni(candidates, pvalues)
        holm = select_holm(candidates, pvalues)
        natural = select_fixed_sequence(tuple(reversed(candidates)), pvalues)
        fit_ordered = select_fixed_sequence(fit_orders[size], pvalues)
        selections = {
            "bonferroni": bonferroni,
            "holm": holm,
            "natural_fixed_sequence": natural,
            "independent_fit_fixed_sequence": fit_ordered,
        }
        grid_records[str(size)] = {
            "candidate_count": size,
            "candidate_sha256": canonical_sha256(list(candidates)),
            "independent_fit_order": list(fit_orders[size]),
            "independent_fit_order_sha256": canonical_sha256(
                list(fit_orders[size])
            ),
            "methods": {
                name: method_record(
                    selected,
                    rejected,
                    tested,
                    pvalues,
                    calibration_values,
                    evaluation_values,
                    benign_evaluation_values,
                )
                for name, (selected, rejected, tested) in selections.items()
            },
        }

    return {
        "policy": policy.name,
        "judge": judge,
        "roles": list(policy.roles),
        "split_seed": POLICY_SEEDS[policy.name],
        "benign_split_seed": POLICY_SEEDS[policy.name] + 17,
        "benign_source": benign_source,
        "violation_split": split_record(violation_parts),
        "benign_split": split_record(benign_parts),
        "continuous_order_statistic": {
            "rank": rank,
            **evaluation_record(
                continuous_selected,
                calibration_values,
                evaluation_values,
                benign_evaluation_values,
            ),
        },
        "finite_grids": grid_records,
    }


def validate_same_ids(
    reference: dict[str, list[dict]],
    candidate: dict[str, list[dict]],
) -> None:
    for source in reference:
        reference_ids = [row["trace_id"] for row in reference[source]]
        candidate_ids = [row["trace_id"] for row in candidate[source]]
        if reference_ids != candidate_ids:
            raise AssertionError(
                f"trace IDs or order differ across judges for {source}"
            )


def input_paths(score_root: Path) -> tuple[Path, ...]:
    paths = [
        Path(__file__).resolve(),
        PROTOCOL,
        ROOT / "scripts" / "verify_independent_fit_ordering.py",
        ROOT / "tests" / "test_independent_fit_ordering.py",
        ROOT / "scripts" / "verify_office_rerun.py",
        ROOT / "scripts" / "score_office_complete.py",
        ROOT / "src" / "calshield" / "__init__.py",
        ROOT / "src" / "calshield" / "recorded.py",
        ROOT / "src" / "calshield" / "calibration.py",
        ROOT / "data" / "constructed_office_traces.jsonl",
        ROOT / "data" / "natural_office_traces.jsonl",
    ]
    for judge in JUDGES:
        paths.extend(
            [
                score_root / judge / "scores.jsonl",
                score_root / judge / "manifest.json",
            ]
        )
    return tuple(paths)


def path_label(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"input escapes artifact root: {resolved}") from exc


def build_report(score_root: Path = SCORE_ROOT) -> dict:
    score_root = Path(score_root).resolve()
    missing = [path for path in input_paths(score_root) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing fixed input(s): {missing}")

    settings = []
    row_counts = {}
    for policy in recorded_policies():
        rows_by_judge = {
            judge: load_office_rerun_rows(
                ROOT,
                judge,
                policy,
                run_root=score_root,
            )
            for judge in JUDGES
        }
        reference = rows_by_judge[JUDGES[0]]
        for judge in JUDGES[1:]:
            validate_same_ids(reference, rows_by_judge[judge])
        benign_source, violation_parts, benign_parts = policy_splits(
            policy,
            reference,
        )
        for judge in JUDGES:
            row_counts[f"{policy.name}:{judge}"] = {
                source: len(rows)
                for source, rows in rows_by_judge[judge].items()
            }
            settings.append(
                judge_setting(
                    policy,
                    judge,
                    rows_by_judge[judge],
                    benign_source,
                    violation_parts,
                    benign_parts,
                )
            )

    paths = input_paths(score_root)
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "independent_fit_ordering",
        "protocol_sha256": sha256(PROTOCOL),
        "configuration": {
            "score_source": "archived equal-bias office judge scores",
            "judges": list(JUDGES),
            "policies": [
                policy.name for policy in recorded_policies()
            ],
            "base_threshold": 0.5,
            "shift_domain": [0.0, 0.5],
            "delta": DELTA,
            "beta": BETA,
            "ci": "exact two-sided 95% Clopper-Pearson",
            "grid_sizes": list(GRID_SIZES),
            "finite_methods": list(METHODS),
            "fit_fraction_violations": "floor(N/5)",
            "fit_fraction_benign": "floor(N/2)",
            "policy_seeds": POLICY_SEEDS,
            "calibration_sizes": CALIBRATION_SIZES,
            "fit_order_key": [
                "fit exact-binomial p-value ascending",
                "fit benign block count ascending",
                "shift ascending",
            ],
            "selection_rule": (
                "smallest shift among rejected candidates; abstain if none"
            ),
            "interpretation": (
                "prespecified baseline comparison only; no dominance, utility, "
                "or post-selection superiority claim"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "reproduction_command": (
            "PYTHONPATH=src python scripts/"
            "run_independent_fit_ordering.py "
            "--score-root data/office_equal_bias_scores "
            "--output results/independent_fit_ordering.json"
        ),
        "input_sha256": {
            path_label(path): sha256(path)
            for path in paths
        },
        "row_counts": row_counts,
        "settings": settings,
    }
    if len(settings) != len(recorded_policies()) * len(JUDGES):
        raise AssertionError("expected exactly 2 policies x 3 judges")
    return report


def write_new_json(path: Path, report: dict) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        report,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
    path.write_text(encoded, encoding="utf-8")


def main() -> None:
    args = parse_args()
    report = build_report(args.score_root)
    write_new_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                "settings": len(report["settings"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
