import numpy as np
import pytest

from calshield import (
    Property,
    RecordedPolicy,
    recorded_blocks,
    recorded_continuous_critical_shift,
    recorded_critical_shift,
    recorded_policies,
)


def test_archived_scalar_rule_is_affine_special_case():
    rng = np.random.default_rng(20260725)
    for policy in recorded_policies():
        for _ in range(20):
            scores = rng.random((5, policy.prop.k))
            for shift in (0.0, 0.1, 0.3, 0.5):
                default = recorded_blocks(policy, scores, shift)
                affine = recorded_blocks(
                    policy,
                    scores,
                    shift,
                    base_thresholds=[0.5] * policy.prop.k,
                    shift_rates=[1.0] * policy.prop.k,
                )
                assert affine is default


def test_heterogeneous_affine_hazard_boundaries():
    _, policy = recorded_policies()
    base_thresholds = [0.25, 0.75]
    shift_rates = [0.5, 2.0]
    scores = np.asarray(
        [
            [0.1875, 0.0],
            [0.0, 0.5],
        ]
    )

    assert not recorded_blocks(
        policy,
        scores,
        0.124,
        base_thresholds=base_thresholds,
        shift_rates=shift_rates,
    )
    assert recorded_blocks(
        policy,
        scores,
        0.125,
        base_thresholds=base_thresholds,
        shift_rates=shift_rates,
    )
    assert recorded_critical_shift(
        policy,
        scores,
        grid=np.asarray([0.0, 0.124, 0.125]),
        base_thresholds=base_thresholds,
        shift_rates=shift_rates,
    ) == pytest.approx(0.125)


def test_heterogeneous_affine_clearing_boundary_is_strict():
    policy, _ = recorded_policies()
    base_thresholds = [0.25, 0.75, 0.25]
    shift_rates = [0.5, 2.0, 1.5]
    boundary_scores = np.asarray(
        [
            [0.1875, 0.0, 0.0],
            [0.0, 0.0, 0.4375],
            [0.0, 0.5, 0.0],
        ]
    )

    assert recorded_blocks(
        policy,
        boundary_scores,
        0.125,
        base_thresholds=base_thresholds,
        shift_rates=shift_rates,
    )
    clearing_scores = boundary_scores.copy()
    clearing_scores[1, 2] = np.nextafter(0.4375, np.inf)
    assert not recorded_blocks(
        policy,
        clearing_scores,
        0.125,
        base_thresholds=base_thresholds,
        shift_rates=shift_rates,
    )


@pytest.mark.parametrize(
    ("base_thresholds", "shift_rates"),
    (
        ([0.5], [1.0, 1.0]),
        ([0.5, np.inf], [1.0, 1.0]),
        ([0.5, 0.5], [1.0]),
        ([0.5, 0.5], [1.0, 0.0]),
        ([0.5, 0.5], [1.0, -1.0]),
        ([0.5, 0.5], [1.0, np.nan]),
    ),
)
def test_affine_threshold_parameters_are_validated(
    base_thresholds,
    shift_rates,
):
    _, policy = recorded_policies()
    with pytest.raises(ValueError):
        recorded_blocks(
            policy,
            np.zeros((1, 2)),
            0.0,
            base_thresholds=base_thresholds,
            shift_rates=shift_rates,
        )


def test_empty_trace_blocks_when_initial_state_is_bad():
    prop = Property(
        k=1,
        n_q=1,
        q0=0,
        bad=0,
        step=lambda state, predicate: 0,
    )
    policy = RecordedPolicy(
        name="initial_bad",
        prop=prop,
        predicates=("hazard",),
        roles=(+1,),
        within_event_order=(0,),
        violation_key="violation",
    )
    scores = np.empty((0, 1), dtype=np.float64)
    assert recorded_blocks(policy, scores, 0.0)
    assert recorded_critical_shift(
        policy, scores, grid=np.asarray([0.0, 0.1])
    ) == 0.0


def test_affine_critical_boundary_is_evaluated_without_reconstruction():
    _, policy = recorded_policies()
    thresholds = np.asarray([0.3, 0.7])
    rates = np.asarray([0.7, 1.3])
    scores = np.asarray([[0.1, 0.0], [0.0, 0.2]])
    required = max(
        (thresholds[0] - scores[0, 0]) / rates[0],
        (thresholds[1] - scores[1, 1]) / rates[1],
    )
    assert recorded_blocks(
        policy,
        scores,
        required,
        base_thresholds=thresholds,
        shift_rates=rates,
    )
    assert recorded_continuous_critical_shift(
        policy,
        scores,
        base_thresholds=thresholds,
        shift_rates=rates,
    ) == required


def test_continuous_critical_shift_matches_dense_grid_when_on_grid():
    _, policy = recorded_policies()
    scores = np.asarray([[0.2, 0.0], [0.0, 0.3]])
    exact = recorded_continuous_critical_shift(policy, scores)
    assert exact == pytest.approx(0.3)
    grid = np.linspace(0.0, 0.5, 51)
    assert recorded_critical_shift(policy, scores, grid=grid) == exact
