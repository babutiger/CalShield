from __future__ import annotations

import itertools

import numpy as np

from calshield.lattice import (
    LatticeProperty,
    analyze_role_directions as analyze_lattice_directions,
    check_nesting as check_lattice_nesting,
    synthesize_roles as synthesize_lattice_roles,
)
from calshield.nesting import (
    analyze_role_directions as analyze_categorical_directions,
    synthesize_roles as synthesize_categorical_roles,
)
from calshield.specifications import CORPUS, within_event_order


def exhaustive_assignments(prop: LatticeProperty) -> list[dict[int, int]]:
    passing = []
    for bits in itertools.product((+1, -1), repeat=prop.k):
        assignment = {
            predicate: bits[predicate] for predicate in range(prop.k)
        }
        if check_lattice_nesting(prop, assignment)[0]:
            passing.append(assignment)
    return passing


def assignments_from_analysis(prop: LatticeProperty) -> list[dict[int, int]]:
    analysis = analyze_lattice_directions(prop)
    allowed = []
    for predicate in range(prop.k):
        directions = []
        if analysis[predicate]["hazard"]["passes"]:
            directions.append(+1)
        if analysis[predicate]["clearing"]["passes"]:
            directions.append(-1)
        allowed.append(directions)
    return [
        {predicate: bits[predicate] for predicate in range(prop.k)}
        for bits in itertools.product(*allowed)
    ]


def serialized(assignments: list[dict[int, int]]) -> set[tuple[int, ...]]:
    return {
        tuple(assignment[predicate] for predicate in range(len(assignment)))
        for assignment in assignments
    }


def assert_factorization_exact(prop: LatticeProperty) -> None:
    exhaustive = exhaustive_assignments(prop)
    factorized = assignments_from_analysis(prop)
    assert serialized(factorized) == serialized(exhaustive)

    assignment, admissible = synthesize_lattice_roles(prop)
    if exhaustive:
        assert assignment in exhaustive
        expected = {
            predicate: {
                "hazard" if candidate[predicate] == +1 else "clearing"
                for candidate in exhaustive
            }
            for predicate in range(prop.k)
        }
        assert admissible == expected
    else:
        assert assignment is None
        analysis = analyze_lattice_directions(prop)
        assert admissible == {
            predicate: {
                role_name
                for role_name in ("hazard", "clearing")
                if analysis[predicate][role_name]["passes"]
            }
            for predicate in range(prop.k)
        }


def test_factorization_matches_all_curated_assignments():
    for name, (builder, _, _) in CORPUS.items():
        base = builder()
        lattice = LatticeProperty.from_property(
            base, order=within_event_order(name, base.k)
        )
        assert_factorization_exact(lattice)

        lattice_analysis = analyze_lattice_directions(lattice)
        categorical_analysis = analyze_categorical_directions(base)
        for predicate in range(base.k):
            for role_name in ("hazard", "clearing"):
                assert (
                    lattice_analysis[predicate][role_name]["passes"]
                    == categorical_analysis[predicate][role_name]["passes"]
                )
        assert (
            synthesize_lattice_roles(lattice)[0] is None
        ) == (
            synthesize_categorical_roles(base)[0] is None
        )


def test_factorization_matches_400_seeded_random_automata():
    rng = np.random.default_rng(20260725)
    for _ in range(400):
        predicate_count = int(rng.integers(1, 5))
        state_count = int(rng.integers(2, 6))
        bad = state_count - 1
        table = {}
        for state in range(state_count):
            for mask in range(1 << predicate_count):
                valuation = frozenset(
                    predicate
                    for predicate in range(predicate_count)
                    if mask & (1 << predicate)
                )
                table[(state, valuation)] = (
                    bad if state == bad else int(rng.integers(state_count))
                )

        prop = LatticeProperty.from_transition(
            k=predicate_count,
            n_q=state_count,
            q0=0,
            bad=bad,
            transition=lambda state, valuation, table=table: table[
                (state, valuation)
            ],
            name="seeded_random",
        )
        assert_factorization_exact(prop)


def test_all_four_directional_boundary_cases_and_witnesses():
    both = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: state,
        name="both_directions",
    )
    hazard_only = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or valuation else 0
        ),
        name="hazard_only",
    )
    clearing_only = LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=lambda state, valuation: (
            1 if state == 1 or not valuation else 0
        ),
        name="clearing_only",
    )

    def conflict_transition(state: int, valuation: frozenset) -> int:
        if state == 2:
            return 2
        for predicate in sorted(valuation):
            if predicate == 0:
                state = 1 - state
            elif predicate == 1 and state == 1:
                return 2
        return state

    neither = LatticeProperty.from_transition(
        k=2,
        n_q=3,
        q0=0,
        bad=2,
        transition=conflict_transition,
        name="neither_direction",
    )

    cases = (
        (both, 0, True, True),
        (hazard_only, 0, True, False),
        (clearing_only, 0, False, True),
        (neither, 0, False, False),
    )
    for prop, predicate, hazard_ok, clearing_ok in cases:
        analysis = analyze_lattice_directions(prop)[predicate]
        assert analysis["hazard"]["passes"] is hazard_ok
        assert analysis["clearing"]["passes"] is clearing_ok
        for role_name, expected in (
            ("hazard", hazard_ok),
            ("clearing", clearing_ok),
        ):
            witness = analysis[role_name]["witness"]
            assert (witness is None) is expected
            if witness is not None:
                assert witness["predicate"] == predicate
                assert witness["role"] == role_name
                assert witness["prefix"] is not None
                assert witness["u"] is not None


def test_failed_global_synthesis_preserves_feasible_other_coordinates():
    def transition(state: int, valuation: frozenset) -> int:
        if state == 2:
            return 2
        if 0 in valuation:
            return 1 - state
        return 2 if state == 1 else 0

    prop = LatticeProperty.from_transition(
        k=2,
        n_q=3,
        q0=0,
        bad=2,
        transition=transition,
        name="one_impossible_one_irrelevant",
    )
    assignment, admissible = synthesize_lattice_roles(prop)
    assert assignment is None
    assert admissible == {
        0: set(),
        1: {"hazard", "clearing"},
    }
