import numpy as np
import pytest
import calshield

from calshield import (
    LatticeProperty,
    Property,
    belief_blocks,
    check_valuation_nesting,
    critical_c,
    evaluate_threshold,
    forward_bad_posterior,
    lower_quantile_rank,
    read_then_send,
    RecordedPolicy,
    recorded_blocks,
    recorded_continuous_critical_shift,
    recorded_critical_shift,
    strict_precedence_blocks,
    strict_precedence_critical_shift,
    strict_precedence_grid_critical_shift,
    upper_quantile_rank,
)
from calshield.specifications import approval_latch, within_event_order


def other_reaches_bad():
    def step(state, symbol):
        if state == 1:
            return 1
        return 1 if symbol == -1 else 0

    return Property(k=1, n_q=2, q0=0, bad=1, step=step)


def test_exact_feasibility_equality_attains_endpoint_ranks():
    beta = 0.5**4
    assert lower_quantile_rank(4, 0.5, beta) == 1
    assert upper_quantile_rank(4, 0.5, beta) == 4


def test_zero_length_initial_bad_case():
    prop = Property(k=1, n_q=1, q0=0, bad=0, step=lambda state, symbol: 0)
    scores = np.empty((1, 0, 1), dtype=float)
    assert belief_blocks(prop, scores, 0.0, np.ones(1)).tolist() == [True]
    assert critical_c(prop, scores, np.ones(1)).tolist() == [0.0]


def test_critical_boundary_is_attained_by_blocker():
    prop = other_reaches_bad()
    scores = np.asarray([[[0.998]]])
    critical = critical_c(prop, scores, np.asarray([0.1]), theta=0.0)
    assert critical[0] == (0.998 / 0.1)
    assert belief_blocks(
        prop, scores, critical, np.asarray([0.1]), theta=0.0
    ).tolist() == [True]


def test_recorded_monitor_applies_other_when_no_predicate_fires():
    policy = RecordedPolicy(
        name="other_reaches_bad",
        prop=other_reaches_bad(),
        predicates=("hazard",),
        roles=(+1,),
        within_event_order=(0,),
        violation_key="violation",
    )
    scores = np.asarray([[0.0]])
    grid = np.asarray([0.0, 0.1])
    assert recorded_blocks(policy, scores, 0.0)
    assert recorded_critical_shift(policy, scores, grid=grid) == 0.0
    assert recorded_continuous_critical_shift(policy, scores) == 0.0


def test_recorded_monitor_rejects_malformed_roles_and_event_order():
    policy = RecordedPolicy(
        name="two_predicates",
        prop=Property(
            k=2,
            n_q=2,
            q0=0,
            bad=1,
            step=lambda state, symbol: 1 if state == 1 or symbol == 1 else 0,
        ),
        predicates=("first", "second"),
        roles=(+1, +1),
        within_event_order=(0, 1),
        violation_key="violation",
    )
    scores = np.asarray([[1.0, 1.0]])
    with pytest.raises(ValueError, match="roles"):
        recorded_blocks(policy, scores, 0.0, roles=(1.9, 1.1))

    malformed_order = RecordedPolicy(
        name=policy.name,
        prop=policy.prop,
        predicates=policy.predicates,
        roles=policy.roles,
        within_event_order=(0,),
        violation_key=policy.violation_key,
    )
    with pytest.raises(ValueError, match="within-event order"):
        recorded_blocks(malformed_order, scores, 0.0)


def test_zero_other_prior_is_exact_and_invalid_prior_is_rejected():
    prop = other_reaches_bad()
    scores = np.asarray([[[0.0]]])
    posterior = forward_bad_posterior(
        prop,
        scores,
        mu_t=np.asarray([0.0]),
        mu_f=np.asarray([0.0]),
        sig=np.asarray([1.0]),
        p_act=np.asarray([1.0]),
    )
    assert posterior.tolist() == [0.0]
    with pytest.raises(ValueError):
        forward_bad_posterior(
            prop,
            scores,
            mu_t=np.asarray([0.0]),
            mu_f=np.asarray([0.0]),
            sig=np.asarray([1.0]),
            p_act=np.asarray([1.1]),
        )


def test_boolean_synergy_and_declared_approval_order():
    def synergy(state, valuation):
        if state == 1:
            return 1
        return 1 if valuation == frozenset({0, 1}) else 0

    lattice = LatticeProperty.from_transition(
        k=2, n_q=2, q0=0, bad=1, transition=synergy
    )
    assert lattice.step_val(0, frozenset({0})) == 0
    assert lattice.step_val(0, frozenset({1})) == 0
    assert lattice.step_val(0, frozenset({0, 1})) == 1

    base = approval_latch()
    declared = LatticeProperty.from_property(
        base, order=within_event_order("approval_latch", base.k)
    )
    default = LatticeProperty.from_property(base)
    valuation = frozenset({0, 1, 2})
    assert declared.step_val(base.q0, valuation) == 3
    assert default.step_val(base.q0, valuation) == base.bad


def test_role_and_numeric_validation():
    prop = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or valuation else 0
        ),
    )
    with pytest.raises(ValueError):
        check_valuation_nesting(prop, {0: 0})
    with pytest.raises(TypeError):
        check_valuation_nesting(prop, {0: 1}, reachable=set())
    with pytest.raises(ValueError):
        critical_c(other_reaches_bad(), np.zeros((1, 1, 1)), [0.0])
    with pytest.raises(ValueError):
        evaluate_threshold(
            np.asarray([0.0, -np.inf]),
            np.asarray([0.0]),
            delta=0.5,
            beta=0.5,
            n_cal=1,
            n_draws=1,
            higher_is_hazard=False,
            rng=np.random.default_rng(1),
        )


def test_strict_precedence_point_monitor_and_infinity():
    scores = np.asarray([[0.179541], [0.6]])
    scores = np.column_stack([scores[:, 0], np.asarray([0.0, 0.8])])
    exact = strict_precedence_critical_shift(scores)
    assert np.isclose(exact, 0.320459)
    assert strict_precedence_blocks(scores, exact)
    grid = np.linspace(0.0, 0.5, 51)
    assert strict_precedence_grid_critical_shift(scores, grid) == 0.33
    assert np.isposinf(
        strict_precedence_grid_critical_shift(np.zeros((1, 2)), grid)
    )


def test_stable_binomial_tail_at_large_n():
    assert upper_quantile_rank(10_000, 0.95, 0.990580520275) == 451


def test_extreme_delta_fails_with_declared_exception():
    with pytest.raises(ValueError, match="required sample size"):
        upper_quantile_rank(1, np.nextafter(0.0, 1.0), 0.5)


def test_valuation_and_builder_prior_validation():
    lattice = LatticeProperty.from_transition(
        k=2,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or valuation else 0
        ),
    )
    with pytest.raises(ValueError, match="outside the alphabet"):
        lattice.step_val(0, [0, 2])
    with pytest.raises(ValueError, match="duplicate"):
        lattice.step_val(0, [0, 0])
    with pytest.raises(ValueError, match="positive integer"):
        read_then_send(0)
    with pytest.raises(ValueError, match="sum to at most one"):
        read_then_send(1)


def test_top_level_api_does_not_hide_event_semantics():
    assert not hasattr(calshield, "check_nesting")
    assert hasattr(calshield, "check_categorical_nesting")
    assert hasattr(calshield, "check_valuation_nesting")

    def cofiring_reversal(state, valuation):
        if state == 1:
            return 1
        return 1 if valuation == frozenset({0}) else 0

    lattice = LatticeProperty.from_transition(
        k=2,
        n_q=2,
        q0=0,
        bad=1,
        transition=cofiring_reversal,
    )
    passes, witness = calshield.check_valuation_nesting(
        lattice, {0: +1, 1: +1}
    )
    assert not passes
    assert witness["cover"] == ([0], [0, 1])
