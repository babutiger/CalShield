from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from calshield import upper_quantile_rank
from calshield.lattice import check_nesting, synthesize_roles
from calshield.recorded import (
    SHIFT_GRID,
    critical_shift,
    load_recorded_rows,
    recorded_policies,
)


ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_exact_binomial_feasibility_boundary():
    comparison = load_script("compare_finite_grid_methods.py")
    assert comparison.binomial_pvalue(59, 0) <= comparison.Fraction("0.05")
    assert comparison.binomial_pvalue(58, 0) > comparison.Fraction("0.05")


def test_order_statistic_matches_natural_fixed_sequence_with_ties():
    comparison = load_script("compare_finite_grid_methods.py")
    n = 100
    values = np.asarray(
        [0.10] * 30 + [0.25] * 55 + [0.40] * 13 + [float("inf")] * 2
    )
    rank = upper_quantile_rank(n, 0.05, 0.05)
    selected = float(np.sort(values)[rank - 1])
    rows = []
    for shift in SHIFT_GRID:
        misses = int((values > shift).sum())
        rows.append(
            {
                "shift": round(float(shift), 2),
                "calibration_misses": misses,
                "pvalue": float(comparison.binomial_pvalue(n, misses)),
                "evaluation_misses": 0,
                "evaluation_n": 1,
                "benign_blocks": 0,
                "benign_n": 1,
            }
        )
    result = comparison.ltt_methods(rows, n, True)
    expected = None if not np.isfinite(selected) else selected
    assert result["natural_fixed_sequence"]["selected_shift"] == expected


def test_recorded_policy_pool_counts_and_archived_qwen_threshold():
    approval, read_send = recorded_policies()
    approval_rows = load_recorded_rows(ROOT, "qwen", approval)
    read_send_rows = load_recorded_rows(ROOT, "qwen", read_send)
    assert {
        key: len(value) for key, value in approval_rows.items()
    } == {
        "constructed_violations": 700,
        "constructed_benign": 700,
        "natural_violations": 6,
        "natural_benign": 693,
    }
    assert {
        key: len(value) for key, value in read_send_rows.items()
    } == {
        "constructed_violations": 1400,
        "constructed_benign": 0,
        "natural_violations": 54,
        "natural_benign": 645,
    }

    violations = list(approval_rows["constructed_violations"])
    rng = np.random.default_rng(707)
    rng.shuffle(violations)
    calibration = violations[:350]
    values = np.sort(
        [critical_shift(approval, row["S"]) for row in calibration]
    )
    rank = upper_quantile_rank(350, 0.05, 0.05)
    assert rank == 340
    assert values[rank - 1] == 0.38


def test_scaling_families_have_the_declared_logical_outcomes():
    scaling = load_script("benchmark_checker_scaling.py")
    passing = scaling.passing_property(4, 8)
    failing = scaling.failing_property(4, 8)
    roles = {predicate: +1 for predicate in range(4)}
    assert check_nesting(passing, roles)[0]
    failed, witness = check_nesting(failing, roles)
    assert not failed
    assert witness is not None
    assert synthesize_roles(passing)[0] is not None
    assert synthesize_roles(failing)[0] is None
