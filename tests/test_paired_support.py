from itertools import product

import pytest

from calshield import (
    LatticeProperty,
    PairedSupportDFA,
    check_paired_support_nesting,
    check_valuation_nesting,
)


EMPTY = frozenset()
FIRES = frozenset({0})
PAIRED_ALPHABET = tuple(product((EMPTY, FIRES), repeat=2))


def one_predicate_monitor(on_empty: int, on_fires: int) -> LatticeProperty:
    def transition(state, valuation):
        if state == 1:
            return 1
        return on_fires if 0 in valuation else on_empty

    return LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=transition,
        name="one-predicate monitor",
    )


def replay(prop, word):
    lower_state = prop.q0
    upper_state = prop.q0
    for lower, upper in word:
        lower_state = prop.step_val(lower_state, lower)
        upper_state = prop.step_val(upper_state, upper)
    return lower_state == prop.bad and upper_state != prop.bad


def deserialize_witness(witness):
    return [
        (frozenset(symbol["lower"]), frozenset(symbol["upper"]))
        for symbol in witness
    ]


def test_synchronized_support_can_pass_when_cartesian_marginals_fail():
    prop = one_predicate_monitor(on_empty=0, on_fires=1)
    synchronized = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(EMPTY, EMPTY)], [(FIRES, FIRES)]],
    )
    result = check_paired_support_nesting(prop, synchronized)
    assert result["status"] == "PASS"
    assert result["certified"] is True

    cartesian_marginals = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(lower, upper)] for lower, upper in PAIRED_ALPHABET],
    )
    result = check_paired_support_nesting(prop, cartesian_marginals)
    assert result["status"] == "FAIL"
    assert replay(prop, deserialize_witness(result["witness"]))


def test_overapproximation_failure_is_unresolved_not_a_counterexample():
    prop = one_predicate_monitor(on_empty=0, on_fires=1)
    support = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(FIRES, EMPTY)]],
        exact=False,
    )
    result = check_paired_support_nesting(prop, support)
    assert result["status"] == "UNRESOLVED_OVERAPPROXIMATION"
    assert result["passes"] is False
    assert result["certified"] is False
    assert replay(prop, deserialize_witness(result["witness"]))


def test_overapproximation_pass_is_a_sound_certificate():
    prop = one_predicate_monitor(on_empty=0, on_fires=1)
    support = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(EMPTY, EMPTY)], [(FIRES, FIRES)]],
        exact=False,
    )
    result = check_paired_support_nesting(prop, support)
    assert result["status"] == "PASS"
    assert result["passes"] is True
    assert result["certified"] is True


def test_exact_correlation_can_remove_a_complete_domain_reversal():
    def transition(state, valuation):
        if state == 1:
            return 1
        return int(bool(valuation))

    prop = LatticeProperty.from_transition(
        k=2,
        n_q=2,
        q0=0,
        bad=1,
        transition=transition,
        name="block either member of a tied pair",
    )
    complete_domain_passes, witness = check_valuation_nesting(
        prop,
        {0: +1, 1: -1},
    )
    assert complete_domain_passes is False
    assert witness is not None

    hazard = frozenset({0})
    clearing = frozenset({1})
    support = PairedSupportDFA(
        k=2,
        n_states=1,
        start=0,
        accepting=frozenset({0}),
        transitions={
            (0, clearing, clearing): 0,
            (0, clearing, hazard): 0,
            (0, hazard, hazard): 0,
        },
        exact=True,
        name="complementary tied scores",
    )
    result = check_paired_support_nesting(prop, support)
    assert result["status"] == "PASS"
    assert result["certified"] is True


def test_checker_agrees_with_explicit_replay_on_all_short_singletons():
    words = [[]]
    for length in (1, 2):
        words.extend(product(PAIRED_ALPHABET, repeat=length))

    for on_empty, on_fires in product((0, 1), repeat=2):
        prop = one_predicate_monitor(on_empty, on_fires)
        for raw_word in words:
            word = list(raw_word)
            support = PairedSupportDFA.from_finite_words(
                k=1,
                words=[word],
            )
            result = check_paired_support_nesting(prop, support)
            expected_failure = replay(prop, word)
            assert result["passes"] is not expected_failure
            if expected_failure:
                witness = deserialize_witness(result["witness"])
                assert replay(prop, witness)
                assert witness == word


def test_finite_support_shares_prefixes_and_accepts_declared_words_only():
    support = PairedSupportDFA.from_finite_words(
        k=1,
        words=[
            [(EMPTY, EMPTY)],
            [(EMPTY, EMPTY), (FIRES, FIRES)],
        ],
    )
    assert support.n_states == 3
    assert support.accepting == frozenset({1, 2})
    assert len(support.transitions) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 0, "n_states": 1, "start": 0},
        {"k": 1, "n_states": 0, "start": 0},
        {"k": 1, "n_states": 1, "start": 1},
    ],
)
def test_support_rejects_invalid_dimensions(kwargs):
    with pytest.raises(ValueError):
        PairedSupportDFA(
            accepting=frozenset(),
            transitions={},
            **kwargs,
        )


def test_support_rejects_unknown_predicates_and_states():
    with pytest.raises(ValueError):
        PairedSupportDFA(
            k=1,
            n_states=1,
            start=0,
            accepting=frozenset(),
            transitions={(0, frozenset({1}), EMPTY): 0},
        )
    with pytest.raises(ValueError):
        PairedSupportDFA(
            k=1,
            n_states=1,
            start=0,
            accepting=frozenset({1}),
            transitions={},
        )
