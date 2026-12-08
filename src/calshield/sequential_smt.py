"""SMT baseline for exact covers of sequentialized Boolean valuations.

This module encodes the same fixed-order co-firing semantics as
``sequential_symbolic.py``.  Boolean variables choose the context predicates,
integer expressions propagate the two DFA states, and an SMT solver searches
for a final pair outside the right-language preorder.  It is intended as an
independent standard symbolic baseline, not as the primary checker.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import z3

from .automaton import OTHER, Property
from .sequential_symbolic import (
    _failure,
    _precomputations,
    _validated_order,
    _validated_roles,
)


def _transition_expression(
    state,
    symbol: int,
    transitions: dict[tuple[int, int], int],
    state_count: int,
):
    expression = z3.IntVal(transitions[(state_count - 1, symbol)])
    for source in range(state_count - 2, -1, -1):
        expression = z3.If(
            state == source,
            z3.IntVal(transitions[(source, symbol)]),
            expression,
        )
    return expression


def _violating_pair_constraint(left, right, preorder: list[list[bool]]):
    pairs = [
        z3.And(left == q, right == qp)
        for q in range(len(preorder))
        for qp in range(len(preorder))
        if not preorder[q][qp]
    ]
    return z3.Or(*pairs) if pairs else z3.BoolVal(False)


def _check_direction(
    prop: Property,
    predicate: int,
    role: int,
    order: tuple[int, ...],
    transitions: dict[tuple[int, int], int],
    preorder: list[list[bool]],
    reachable: set[int],
    include_witness: bool,
) -> tuple[bool, dict | None, dict]:
    solver_calls = 0
    for source in sorted(reachable):
        predicate_successor = transitions[(source, predicate)]
        other_successor = transitions[(source, OTHER)]
        empty_left, empty_right = (
            (other_successor, predicate_successor)
            if role == +1
            else (predicate_successor, other_successor)
        )
        if not preorder[empty_left][empty_right]:
            return (
                False,
                _failure(
                    prop,
                    predicate,
                    role,
                    source,
                    (),
                    empty_left,
                    empty_right,
                    include_witness,
                ),
                {
                    "solver_calls": solver_calls,
                    "satisfiable_queries": 0,
                    "empty_context_failure": True,
                },
            )

        context = {
            coordinate: z3.Bool(
                f"context_{source}_{predicate}_{role}_{coordinate}"
            )
            for coordinate in order
            if coordinate != predicate
        }
        left = z3.IntVal(source)
        right = z3.IntVal(source)
        for coordinate in order:
            if coordinate == predicate:
                if role == +1:
                    right = _transition_expression(
                        right,
                        coordinate,
                        transitions,
                        prop.n_q,
                    )
                else:
                    left = _transition_expression(
                        left,
                        coordinate,
                        transitions,
                        prop.n_q,
                    )
                continue
            left_successor = _transition_expression(
                left, coordinate, transitions, prop.n_q
            )
            right_successor = _transition_expression(
                right, coordinate, transitions, prop.n_q
            )
            left = z3.If(context[coordinate], left_successor, left)
            right = z3.If(context[coordinate], right_successor, right)

        solver = z3.Solver()
        solver.add(z3.Or(*context.values()))
        solver.add(_violating_pair_constraint(left, right, preorder))
        solver_calls += 1
        status = solver.check()
        if status == z3.unknown:
            raise RuntimeError(f"SMT solver returned unknown: {solver.reason_unknown()}")
        if status == z3.sat:
            model = solver.model()
            selected = tuple(
                coordinate
                for coordinate in order
                if coordinate != predicate
                and z3.is_true(
                    model.eval(context[coordinate], model_completion=True)
                )
            )
            left_state = model.eval(left, model_completion=True).as_long()
            right_state = model.eval(right, model_completion=True).as_long()
            return (
                False,
                _failure(
                    prop,
                    predicate,
                    role,
                    source,
                    selected,
                    left_state,
                    right_state,
                    include_witness,
                ),
                {
                    "solver_calls": solver_calls,
                    "satisfiable_queries": 1,
                    "empty_context_failure": False,
                },
            )
    return (
        True,
        None,
        {
            "solver_calls": solver_calls,
            "satisfiable_queries": 0,
            "empty_context_failure": False,
        },
    )


def analyze_role_directions(
    prop: Property,
    order: Sequence[int] | None = None,
    *,
    include_witness: bool = True,
    with_statistics: bool = False,
):
    """Check both roles for every predicate with an SMT context encoding."""

    normalized_order = _validated_order(prop.k, order)
    transitions, reachable, preorder = _precomputations(prop)
    analysis = {}
    total_calls = 0
    satisfiable_queries = 0
    empty_context_failures = 0
    for predicate in range(prop.k):
        analysis[predicate] = {}
        for role, name in ((+1, "hazard"), (-1, "clearing")):
            passes, witness, statistics = _check_direction(
                prop,
                predicate,
                role,
                normalized_order,
                transitions,
                preorder,
                reachable,
                include_witness,
            )
            total_calls += statistics["solver_calls"]
            satisfiable_queries += statistics["satisfiable_queries"]
            empty_context_failures += int(
                statistics["empty_context_failure"]
            )
            analysis[predicate][name] = {
                "passes": passes,
                "witness": witness,
            }
    if with_statistics:
        return analysis, {
            "solver": f"Z3 {z3.get_version_string()}",
            "solver_calls": total_calls,
            "satisfiable_queries": satisfiable_queries,
            "empty_context_failures": empty_context_failures,
        }
    return analysis


def check_nesting(
    prop: Property,
    roles: Mapping[int, int],
    order: Sequence[int] | None = None,
    *,
    with_statistics: bool = False,
):
    """Check one fixed role assignment with the SMT context encoding."""

    normalized_roles = _validated_roles(prop.k, roles)
    normalized_order = _validated_order(prop.k, order)
    transitions, reachable, preorder = _precomputations(prop)
    total_calls = 0
    for predicate in range(prop.k):
        passes, witness, statistics = _check_direction(
            prop,
            predicate,
            normalized_roles[predicate],
            normalized_order,
            transitions,
            preorder,
            reachable,
            True,
        )
        total_calls += statistics["solver_calls"]
        if not passes:
            result = (False, witness)
            return (
                (
                    *result,
                    {
                        "solver": f"Z3 {z3.get_version_string()}",
                        "solver_calls": total_calls,
                    },
                )
                if with_statistics
                else result
            )
    result = (True, None)
    return (
        (
            *result,
            {
                "solver": f"Z3 {z3.get_version_string()}",
                "solver_calls": total_calls,
            },
        )
        if with_statistics
        else result
    )
