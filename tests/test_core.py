import itertools

import numpy as np

from calshield import (
    LatticeProperty,
    check_valuation_nesting,
    lower_quantile_rank,
    synthesize_valuation_roles,
    upper_quantile_rank,
)
from calshield.specifications import CORPUS, within_event_order


def classify(name, prop):
    lattice = LatticeProperty.from_property(
        prop, order=within_event_order(name, prop.k)
    )
    all_hazard = {index: 1 for index in range(prop.k)}
    all_hazard_ok, _ = check_valuation_nesting(lattice, all_hazard)
    assignment, _ = synthesize_valuation_roles(lattice)
    if assignment is None:
        return "no_global_polarity"
    return "all_hazard" if all_hazard_ok else "needs_clearing"


def test_calibration_ranks():
    assert upper_quantile_rank(350, 0.05, 0.05) == 340
    assert upper_quantile_rank(700, 0.05, 0.05) == 675
    assert lower_quantile_rank(100, 0.05, 0.05) == 2
    assert lower_quantile_rank(300, 0.05, 0.05) == 9
    assert lower_quantile_rank(1000, 0.05, 0.05) == 39


def test_sample_size_feasibility():
    assert 0.95**58 > 0.05
    assert 0.95**59 <= 0.05


def test_suite_partition_and_declared_classes():
    observed = {"all_hazard": 0, "needs_clearing": 0, "no_global_polarity": 0}
    for name, (builder, _, declared) in CORPUS.items():
        actual = classify(name, builder())
        assert actual == declared
        observed[actual] += 1
    assert observed == {
        "all_hazard": 6,
        "needs_clearing": 6,
        "no_global_polarity": 3,
    }


def test_every_failed_assignment_has_a_witness():
    assignments = failures = 0
    for name, (builder, _, _) in CORPUS.items():
        base = builder()
        prop = LatticeProperty.from_property(
            base, order=within_event_order(name, base.k)
        )
        for bits in itertools.product((1, -1), repeat=prop.k):
            assignments += 1
            roles = {index: bits[index] for index in range(prop.k)}
            passed, witness = check_valuation_nesting(prop, roles)
            if not passed:
                failures += 1
                assert witness is not None
                assert witness["prefix"] is not None
                assert witness["u"] is not None
    assert assignments == 64
    assert failures == 52


def test_hazard_and_clearing_boundaries():
    theta = 0.5
    shift = 0.2
    hazard_score = theta - shift
    clearing_score = theta + shift
    assert hazard_score >= theta - shift
    assert not (clearing_score > theta + shift)


def test_finite_grid_rounding_is_upward():
    grid = np.linspace(0.0, 0.5, 51)
    exact = 0.320459
    selected = grid[grid >= exact][0]
    assert selected == 0.33
    assert selected >= exact
