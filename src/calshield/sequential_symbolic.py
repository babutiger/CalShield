"""Exact nesting checks for sequentialized Boolean event valuations.

``LatticeProperty.from_property`` lifts a categorical DFA to Boolean
valuations by applying every fired predicate once in a fixed order.  The
general lattice checker materializes all ``2**k`` valuations.  This module
checks the same complete score domain without constructing that alphabet.

For one predicate ``p``, every cover is determined by a context
``C subseteq P \\ {p}``.  A dynamic program propagates pairs of DFA states
while each other predicate is either skipped or applied on both sides; at
``p`` it is applied on exactly one side.  Equal state pairs merge, so the
algorithm explores at most ``2 * |Q|**2`` product states per layer rather than
enumerating all contexts.  The empty context is handled separately because
the sequentialized monitor applies ``OTHER`` only to an empty valuation.

The categorical and sequentialized Boolean DFAs have the same reachable
states and right-language preorder: singleton valuations realize every
predicate letter, the empty valuation realizes ``OTHER``, and every Boolean
valuation transition is a finite categorical word.  We therefore compute the
preorder directly on the compact categorical DFA.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .automaton import OTHER, Property
from .nesting import (
    _reachable_from_table,
    _transition_table,
    reaching_prefix,
    state_preorder,
    witness_suffix,
)


@dataclass
class SymbolicStatistics:
    """Operation counts for one complete directional analysis."""

    predicate_directions: int = 0
    logical_contexts: int = 0
    propagated_product_states: int = 0
    maximum_frontier_states: int = 0

    def update_frontier(self, size: int) -> None:
        self.propagated_product_states += size
        self.maximum_frontier_states = max(
            self.maximum_frontier_states, size
        )

    def to_json(self) -> dict:
        return {
            "predicate_directions": self.predicate_directions,
            "logical_contexts": self.logical_contexts,
            "propagated_product_states": self.propagated_product_states,
            "maximum_frontier_states": self.maximum_frontier_states,
        }


def _validated_order(k: int, order: Sequence[int] | None) -> tuple[int, ...]:
    normalized = tuple(range(k)) if order is None else tuple(order)
    if sorted(normalized) != list(range(k)):
        raise ValueError("order must be a permutation of predicate indices")
    return normalized


def _validated_roles(k: int, roles: Mapping[int, int]) -> dict[int, int]:
    normalized = {}
    for predicate in range(k):
        try:
            role = roles[predicate]
        except (KeyError, TypeError) as error:
            raise ValueError("roles must assign every predicate") from error
        if role not in (-1, +1):
            raise ValueError("each role must be +1 or -1")
        normalized[predicate] = int(role)
    return normalized


def _valuation_word(symbols: list[int] | None) -> list[list[int]] | None:
    if symbols is None:
        return None
    return [[] if symbol == OTHER else [int(symbol)] for symbol in symbols]


def _failure(
    prop: Property,
    predicate: int,
    role: int,
    state: int,
    context: tuple[int, ...] | None,
    left: int,
    right: int,
    include_witness: bool,
) -> dict:
    record = {
        "predicate": predicate,
        "role": "hazard" if role == +1 else "clearing",
        "q": state,
        "delta_qa": left,
        "delta_qb": right,
    }
    if context is not None:
        base = frozenset(context)
        with_predicate = base | {predicate}
        left_valuation, right_valuation = (
            (base, with_predicate)
            if role == +1
            else (with_predicate, base)
        )
        record["context"] = sorted(base)
        record["cover"] = (
            sorted(left_valuation),
            sorted(right_valuation),
        )
    if include_witness:
        if context is None:
            raise RuntimeError("a complete witness requires a recovered context")
        record["prefix"] = _valuation_word(reaching_prefix(prop, state))
        record["u"] = _valuation_word(witness_suffix(prop, left, right))
    return record


def _successors(
    state_pair: tuple[int, int, bool],
    coordinate: int,
    predicate: int,
    role: int,
    transitions: dict[tuple[int, int], int],
) -> tuple[tuple[tuple[int, int, bool], bool], ...]:
    """Return next product states and whether ``coordinate`` enters the context."""

    left, right, nonempty = state_pair
    if coordinate == predicate:
        successor = (
            (
                left,
                transitions[(right, coordinate)],
                nonempty,
            )
            if role == +1
            else (
                transitions[(left, coordinate)],
                right,
                nonempty,
            )
        )
        return ((successor, False),)

    skipped = (left, right, nonempty)
    included = (
        transitions[(left, coordinate)],
        transitions[(right, coordinate)],
        True,
    )
    return ((skipped, False), (included, True))


def _advance_frontier(
    frontier: set[tuple[int, int, bool]],
    coordinate: int,
    predicate: int,
    role: int,
    transitions: dict[tuple[int, int], int],
) -> set[tuple[int, int, bool]]:
    """Advance one layer while merging equal product states."""

    return {
        successor
        for state_pair in frontier
        for successor, _ in _successors(
            state_pair,
            coordinate,
            predicate,
            role,
            transitions,
        )
    }


def _recover_context(
    source: int,
    predicate: int,
    role: int,
    order: tuple[int, ...],
    transitions: dict[tuple[int, int], int],
    target: tuple[int, int, bool],
) -> tuple[int, ...]:
    """Recover one context without retaining a context at every frontier state.

    Starting from the failed final product state, each backward step recomputes
    the reachable frontier immediately before that layer.  This costs at most
    quadratic time in the number of predicates for the single returned
    witness, while retaining only one ``O(|Q|**2)`` frontier plus the output.
    """

    current = target
    selected: list[int] = []
    for layer in range(len(order) - 1, -1, -1):
        prefix = {(source, source, False)}
        for earlier_coordinate in order[:layer]:
            prefix = _advance_frontier(
                prefix,
                earlier_coordinate,
                predicate,
                role,
                transitions,
            )

        coordinate = order[layer]
        predecessor = None
        included = False
        for candidate in sorted(prefix):
            options = _successors(
                candidate,
                coordinate,
                predicate,
                role,
                transitions,
            )
            for successor, used_coordinate in options:
                if successor == current:
                    predecessor = candidate
                    included = used_coordinate
                    break
            if predecessor is not None:
                break
        if predecessor is None:
            raise RuntimeError("failed to reconstruct a reachable context")
        if included:
            selected.append(coordinate)
        current = predecessor

    if current != (source, source, False):
        raise RuntimeError("reconstructed context does not reach the source")
    return tuple(sorted(selected))


def _check_direction(
    prop: Property,
    predicate: int,
    role: int,
    order: tuple[int, ...],
    transitions: dict[tuple[int, int], int],
    preorder: list[list[bool]],
    reachable: set[int],
    include_witness: bool,
    statistics: SymbolicStatistics,
) -> tuple[bool, dict | None]:
    statistics.predicate_directions += 1
    statistics.logical_contexts += len(reachable) * 2 ** (prop.k - 1)

    for source in sorted(reachable):
        predicate_successor = transitions[(source, predicate)]
        other_successor = transitions[(source, OTHER)]
        empty_left, empty_right = (
            (other_successor, predicate_successor)
            if role == +1
            else (predicate_successor, other_successor)
        )
        if not preorder[empty_left][empty_right]:
            return False, _failure(
                prop,
                predicate,
                role,
                source,
                (),
                empty_left,
                empty_right,
                include_witness,
            )

        # (left state, right state, some other predicate selected).  Contexts
        # are reconstructed only after a failed final pair is found.
        frontier = {(source, source, False)}
        statistics.update_frontier(len(frontier))
        for coordinate in order:
            frontier = _advance_frontier(
                frontier,
                coordinate,
                predicate,
                role,
                transitions,
            )
            statistics.update_frontier(len(frontier))

        for left, right, nonempty in sorted(frontier):
            if nonempty and not preorder[left][right]:
                target = (left, right, nonempty)
                context = (
                    _recover_context(
                        source,
                        predicate,
                        role,
                        order,
                        transitions,
                        target,
                    )
                    if include_witness
                    else None
                )
                return False, _failure(
                    prop,
                    predicate,
                    role,
                    source,
                    context,
                    left,
                    right,
                    include_witness,
                )
    return True, None


def _precomputations(prop: Property):
    transitions = _transition_table(prop)
    reachable = _reachable_from_table(prop, transitions)
    preorder = state_preorder(prop, transitions)
    return transitions, reachable, preorder


def analyze_role_directions(
    prop: Property,
    order: Sequence[int] | None = None,
    *,
    include_witness: bool = True,
    with_statistics: bool = False,
):
    """Check both roles for every coordinate without a Boolean alphabet table."""

    normalized_order = _validated_order(prop.k, order)
    transitions, reachable, preorder = _precomputations(prop)
    statistics = SymbolicStatistics()
    analysis = {}
    for predicate in range(prop.k):
        analysis[predicate] = {}
        for role, name in ((+1, "hazard"), (-1, "clearing")):
            passes, witness = _check_direction(
                prop,
                predicate,
                role,
                normalized_order,
                transitions,
                preorder,
                reachable,
                include_witness,
                statistics,
            )
            analysis[predicate][name] = {
                "passes": passes,
                "witness": witness,
            }
    if with_statistics:
        return analysis, statistics.to_json()
    return analysis


def _compact_roles(analysis: dict):
    admissible = {
        predicate: {
            role_name
            for role_name in ("hazard", "clearing")
            if analysis[predicate][role_name]["passes"]
        }
        for predicate in sorted(analysis)
    }
    if any(not roles for roles in admissible.values()):
        return None, admissible
    assignment = {
        predicate: +1 if "hazard" in admissible[predicate] else -1
        for predicate in sorted(analysis)
    }
    return assignment, admissible


def synthesize_roles(
    prop: Property,
    order: Sequence[int] | None = None,
    *,
    with_statistics: bool = False,
):
    """Factorized role synthesis for a sequentialized Boolean DFA."""

    analysis, statistics = analyze_role_directions(
        prop,
        order,
        include_witness=False,
        with_statistics=True,
    )
    assignment, admissible = _compact_roles(analysis)
    if with_statistics:
        return assignment, admissible, statistics
    return assignment, admissible


def check_nesting(
    prop: Property,
    roles: Mapping[int, int],
    order: Sequence[int] | None = None,
    *,
    with_statistics: bool = False,
):
    """Check one fixed role assignment exactly on all Boolean valuations."""

    normalized_roles = _validated_roles(prop.k, roles)
    normalized_order = _validated_order(prop.k, order)
    transitions, reachable, preorder = _precomputations(prop)
    statistics = SymbolicStatistics()
    for predicate in range(prop.k):
        passes, witness = _check_direction(
            prop,
            predicate,
            normalized_roles[predicate],
            normalized_order,
            transitions,
            preorder,
            reachable,
            True,
            statistics,
        )
        if not passes:
            result = (False, witness)
            return (
                (*result, statistics.to_json())
                if with_statistics
                else result
            )
    result = (True, None)
    return (
        (*result, statistics.to_json())
        if with_statistics
        else result
    )
