from __future__ import annotations

import numpy as np

from calshield.automaton import OTHER, Property
from calshield.sequential_smt import (
    analyze_role_directions as smt_analysis,
)
from calshield.sequential_symbolic import (
    analyze_role_directions as dynamic_analysis,
)
from calshield.specifications import CORPUS, within_event_order


def assert_same_directional_verdicts(prop: Property, order) -> None:
    dynamic = dynamic_analysis(prop, order)
    smt = smt_analysis(prop, order)
    for predicate in range(prop.k):
        for role in ("hazard", "clearing"):
            assert (
                dynamic[predicate][role]["passes"]
                == smt[predicate][role]["passes"]
            )


def test_smt_matches_dynamic_program_on_all_curated_policies():
    for name, (builder, _, _) in CORPUS.items():
        prop = builder()
        assert_same_directional_verdicts(
            prop, within_event_order(name, prop.k)
        )


def test_smt_matches_dynamic_program_on_seeded_random_automata():
    rng = np.random.default_rng(20260726)
    for _ in range(40):
        predicate_count = int(rng.integers(1, 5))
        state_count = int(rng.integers(2, 6))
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
            name="random_smt_equivalence",
        )
        order = tuple(rng.permutation(predicate_count).tolist())
        assert_same_directional_verdicts(prop, order)
