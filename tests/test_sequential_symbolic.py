from __future__ import annotations

import numpy as np

import calshield.sequential_symbolic as symbolic_module
from calshield.automaton import OTHER, Property
from calshield.lattice import (
    LatticeProperty,
    analyze_role_directions as explicit_analysis,
    check_nesting as explicit_check,
)
from calshield.nesting import _transition_table, state_preorder
from calshield.sequential_symbolic import (
    analyze_role_directions as symbolic_analysis,
    check_nesting as symbolic_check,
    synthesize_roles as symbolic_synthesis,
)
from calshield.specifications import CORPUS, within_event_order


def replay_valuation_word(
    lattice: LatticeProperty, state: int, word: list[list[int]]
) -> int:
    for valuation in word:
        state = lattice.step_val(state, valuation)
    return state


def assert_witness_replays(
    prop: Property, order: tuple[int, ...], witness: dict
) -> None:
    lattice = LatticeProperty.from_property(prop, order=order)
    state = replay_valuation_word(lattice, lattice.q0, witness["prefix"])
    assert state == witness["q"]
    left = lattice.step_val(state, witness["cover"][0])
    right = lattice.step_val(state, witness["cover"][1])
    assert left == witness["delta_qa"]
    assert right == witness["delta_qb"]
    left = replay_valuation_word(lattice, left, witness["u"])
    right = replay_valuation_word(lattice, right, witness["u"])
    assert left == lattice.bad
    assert right != lattice.bad


def assert_matches_explicit(prop: Property, order: tuple[int, ...]) -> None:
    lattice = LatticeProperty.from_property(prop, order=order)
    symbolic = symbolic_analysis(prop, order)
    explicit = explicit_analysis(lattice)
    for predicate in range(prop.k):
        for role_name, role in (("hazard", +1), ("clearing", -1)):
            symbolic_result = symbolic[predicate][role_name]
            explicit_result = explicit[predicate][role_name]
            assert (
                symbolic_result["passes"] == explicit_result["passes"]
            )
            roles = {
                index: (role if index == predicate else +1)
                for index in range(prop.k)
            }
            if all(
                symbolic[index][
                    "hazard" if roles[index] == +1 else "clearing"
                ]["passes"]
                for index in range(prop.k)
            ):
                assert symbolic_check(prop, roles, order)[0]
                assert explicit_check(lattice, roles)[0]
            if not symbolic_result["passes"]:
                assert_witness_replays(
                    prop, order, symbolic_result["witness"]
                )

    assignment, _ = symbolic_synthesis(prop, order)
    if assignment is not None:
        assert symbolic_check(prop, assignment, order)[0]
        assert explicit_check(lattice, assignment)[0]


def test_symbolic_matches_curated_sequentialized_policies():
    for name, (builder, _, _) in CORPUS.items():
        prop = builder()
        assert_matches_explicit(
            prop, within_event_order(name, prop.k)
        )


def test_symbolic_matches_300_random_categorical_automata():
    rng = np.random.default_rng(20260726)
    for _ in range(300):
        predicate_count = int(rng.integers(1, 6))
        state_count = int(rng.integers(2, 7))
        bad = state_count - 1
        table = np.empty(
            (state_count, predicate_count + 1), dtype=np.int64
        )
        table[bad, :] = bad
        table[:bad, :] = rng.integers(
            0, state_count, size=(bad, predicate_count + 1)
        )

        def step(state: int, symbol: int, table=table) -> int:
            column = predicate_count if symbol == OTHER else symbol
            return int(table[state, column])

        prop = Property(
            k=predicate_count,
            n_q=state_count,
            q0=0,
            bad=bad,
            step=step,
            name="random_categorical",
        )
        order = tuple(rng.permutation(predicate_count).tolist())
        assert_matches_explicit(prop, order)


def test_empty_valuation_uses_other_but_nonempty_noop_does_not():
    # OTHER is immediately bad, while predicate 1 is a no-op.  This forces the
    # symbolic checker to distinguish C={} from the nonempty context C={1}.
    def step(state: int, symbol: int) -> int:
        if state == 2:
            return 2
        if symbol == OTHER:
            return 2
        if symbol == 0:
            return 1
        return state

    prop = Property(k=2, n_q=3, q0=0, bad=2, step=step)
    assert_matches_explicit(prop, (0, 1))


def test_symbolic_failed_synthesis_preserves_other_feasible_roles():
    def step(state: int, symbol: int) -> int:
        if state == 2:
            return 2
        if symbol == 0:
            return 1 - state
        if symbol == OTHER:
            return 2 if state == 1 else 0
        return state

    prop = Property(k=2, n_q=3, q0=0, bad=2, step=step)
    assignment, admissible = symbolic_synthesis(prop, (0, 1))
    assert assignment is None
    assert admissible == {
        0: set(),
        1: {"clearing"},
    }


def test_decision_only_failure_does_not_expose_false_context():
    table = np.asarray(
        [
            [1, 3, 1, 1],
            [3, 3, 3, 3],
            [0, 2, 1, 0],
            [3, 3, 3, 3],
        ],
        dtype=np.int64,
    )

    def step(state: int, symbol: int) -> int:
        column = 3 if symbol == OTHER else symbol
        return int(table[state, column])

    prop = Property(k=3, n_q=4, q0=0, bad=3, step=step)
    result = symbolic_analysis(
        prop, (0, 1, 2), include_witness=False
    )[0]["clearing"]
    record = result["witness"]
    assert (record["delta_qa"], record["delta_qb"]) == (3, 1)
    assert "context" not in record
    assert "cover" not in record
    assert "prefix" not in record
    assert "u" not in record

    complete = symbolic_analysis(prop, (0, 1, 2))[0]["clearing"][
        "witness"
    ]
    lattice = LatticeProperty.from_property(prop, order=(0, 1, 2))
    left = lattice.step_val(complete["q"], complete["cover"][0])
    right = lattice.step_val(complete["q"], complete["cover"][1])
    assert (left, right) == (
        complete["delta_qa"],
        complete["delta_qb"],
    )


def test_role_synthesis_does_not_materialize_discarded_witnesses(
    monkeypatch,
):
    table = np.asarray(
        [
            [1, 3, 1, 1],
            [3, 3, 3, 3],
            [0, 2, 1, 0],
            [3, 3, 3, 3],
        ],
        dtype=np.int64,
    )

    def step(state: int, symbol: int) -> int:
        column = 3 if symbol == OTHER else symbol
        return int(table[state, column])

    def reject_recovery(*args, **kwargs):
        raise AssertionError("role synthesis should not recover witnesses")

    monkeypatch.setattr(
        symbolic_module, "_recover_context", reject_recovery
    )
    prop = Property(k=3, n_q=4, q0=0, bad=3, step=step)
    symbolic_module.synthesize_roles(prop, (0, 1, 2))


def test_product_graph_preorder_matches_reference_fixed_point():
    rng = np.random.default_rng(20260727)
    for _ in range(100):
        predicate_count = int(rng.integers(1, 5))
        state_count = int(rng.integers(2, 8))
        bad = state_count - 1
        table = rng.integers(
            0,
            state_count,
            size=(state_count, predicate_count + 1),
            dtype=np.int64,
        )
        table[bad, :] = bad

        def step(state: int, symbol: int, table=table) -> int:
            column = predicate_count if symbol == OTHER else symbol
            return int(table[state, column])

        prop = Property(
            k=predicate_count,
            n_q=state_count,
            q0=0,
            bad=bad,
            step=step,
        )
        transitions = _transition_table(prop)
        observed = state_preorder(prop, transitions)
        reference = [
            [
                not (left == bad and right != bad)
                for right in range(state_count)
            ]
            for left in range(state_count)
        ]
        changed = True
        alphabet = list(range(predicate_count)) + [OTHER]
        while changed:
            changed = False
            for left in range(state_count):
                for right in range(state_count):
                    if not reference[left][right]:
                        continue
                    if any(
                        not reference[
                            transitions[(left, symbol)]
                        ][transitions[(right, symbol)]]
                        for symbol in alphabet
                    ):
                        reference[left][right] = False
                        changed = True
        assert observed == reference
