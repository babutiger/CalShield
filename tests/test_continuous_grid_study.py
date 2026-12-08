import importlib.util
from pathlib import Path

import numpy as np

from calshield.recorded import recorded_policies

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_continuous_grid_study.py"
)
SPEC = importlib.util.spec_from_file_location(
    "run_continuous_grid_study",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_critical_values_are_continuous_not_rounded_to_default_grid():
    read_then_send = recorded_policies()[1]
    rows = [
        {
            "S": np.asarray(
                [
                    [0.123, 0.0],
                    [0.0, 0.234],
                ],
                dtype=np.float64,
            )
        }
    ]
    values = MODULE.critical_values(read_then_send, rows)
    assert values.tolist() == [0.377]


def test_binary_search_fixed_sequence_matches_direct_miss_counts():
    rng = np.random.default_rng(20260727)
    values = rng.choice(
        np.asarray([0.0, 0.1, 0.23, 0.5, np.inf]),
        size=100,
        replace=True,
    )
    candidates = np.linspace(0.0, 0.5, 51)
    direct_certified = []
    for candidate in candidates[::-1]:
        misses = int((values > candidate).sum())
        if MODULE.lower_tail(len(values), misses) <= MODULE.Fraction(
            str(MODULE.BETA)
        ):
            direct_certified.append(float(candidate))
        else:
            break
    expected = min(direct_certified) if direct_certified else None
    assert MODULE.finite_sequence_selection(values, candidates) == expected
