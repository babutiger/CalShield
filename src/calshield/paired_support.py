"""Nesting checks under a synchronized support for two threshold shifts.

A support model reads pairs ``(v, v')`` of Boolean valuations produced by the
same score event at two shifts.  Its language must preserve every dependency
needed to keep the two valuation traces synchronized, including dependencies
across time and the fact that one common shift pair is used throughout a
trace.  Two separate marginal support models are not sufficient.

The checker takes the product of the support state and the two monitor states.
It searches for an accepted paired word on which the lower-shift monitor
reaches bad and the higher-shift monitor does not.  A pass is sound whenever
the supplied support language overapproximates the true paired support.  A
failure proves nonnesting only when the support model is exact; under an
overapproximation it is returned as unresolved with a replayable paired word.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from numbers import Integral
from typing import Iterable, Mapping, Sequence

from .lattice import LatticeProperty


Valuation = frozenset[int]
PairedSymbol = tuple[Valuation, Valuation]


def _valuation(value: Iterable[int], k: int) -> Valuation:
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValueError("a valuation must be iterable") from error
    if len(set(items)) != len(items):
        raise ValueError("a valuation must not repeat a predicate")
    if any(
        not isinstance(predicate, Integral)
        or not 0 <= int(predicate) < k
        for predicate in items
    ):
        raise ValueError("a valuation contains an unknown predicate")
    return frozenset(int(predicate) for predicate in items)


@dataclass(frozen=True)
class PairedSupportDFA:
    """A deterministic partial automaton over paired Boolean valuations."""

    k: int
    n_states: int
    start: int
    accepting: frozenset[int]
    transitions: Mapping[tuple[int, Valuation, Valuation], int]
    exact: bool = True
    name: str = "paired support"

    def __post_init__(self) -> None:
        if not isinstance(self.k, Integral) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(self.n_states, Integral) or self.n_states < 1:
            raise ValueError("n_states must be a positive integer")
        if (
            not isinstance(self.start, Integral)
            or not 0 <= self.start < self.n_states
        ):
            raise ValueError("start must name a support state")
        accepting = frozenset(int(state) for state in self.accepting)
        if any(not 0 <= state < self.n_states for state in accepting):
            raise ValueError("accepting contains an unknown support state")
        object.__setattr__(self, "accepting", accepting)

        normalized = {}
        for key, target in self.transitions.items():
            if not isinstance(key, tuple) or len(key) != 3:
                raise ValueError(
                    "transition keys must be (state, lower, upper)"
                )
            state, lower, upper = key
            if not isinstance(state, Integral) or not 0 <= state < self.n_states:
                raise ValueError("a transition has an unknown source state")
            if (
                not isinstance(target, Integral)
                or not 0 <= target < self.n_states
            ):
                raise ValueError("a transition has an unknown target state")
            normalized[
                (
                    int(state),
                    _valuation(lower, self.k),
                    _valuation(upper, self.k),
                )
            ] = int(target)
        if len(normalized) != len(self.transitions):
            raise ValueError("support transitions are not deterministic")
        object.__setattr__(self, "transitions", normalized)

    def outgoing(
        self, state: int
    ) -> tuple[tuple[PairedSymbol, int], ...]:
        return tuple(
            (((lower, upper)), target)
            for (source, lower, upper), target in self.transitions.items()
            if source == state
        )

    @classmethod
    def from_finite_words(
        cls,
        *,
        k: int,
        words: Sequence[Sequence[tuple[Iterable[int], Iterable[int]]]],
        exact: bool = True,
        name: str = "finite paired support",
    ) -> "PairedSupportDFA":
        """Build the exact trie automaton for a declared finite paired corpus."""

        transitions: dict[tuple[int, Valuation, Valuation], int] = {}
        accepting: set[int] = set()
        next_state = 1
        for word in words:
            state = 0
            for lower_raw, upper_raw in word:
                lower = _valuation(lower_raw, k)
                upper = _valuation(upper_raw, k)
                key = (state, lower, upper)
                if key not in transitions:
                    transitions[key] = next_state
                    next_state += 1
                state = transitions[key]
            accepting.add(state)
        return cls(
            k=k,
            n_states=next_state,
            start=0,
            accepting=frozenset(accepting),
            transitions=transitions,
            exact=exact,
            name=name,
        )


def _reconstruct(
    parent: Mapping[
        tuple[int, int, int],
        tuple[
            tuple[int, int, int],
            PairedSymbol,
        ]
        | None,
    ],
    state: tuple[int, int, int],
) -> list[dict[str, list[int]]]:
    word = []
    current = state
    while parent[current] is not None:
        previous, (lower, upper) = parent[current]
        word.append(
            {
                "lower": sorted(lower),
                "upper": sorted(upper),
            }
        )
        current = previous
    word.reverse()
    return word


def check_paired_support_nesting(
    prop: LatticeProperty,
    support: PairedSupportDFA,
) -> dict:
    """Check nesting on an exact or overapproximating paired support language."""

    if prop.k != support.k:
        raise ValueError("monitor and support predicate counts differ")
    outgoing: dict[int, list[tuple[PairedSymbol, int]]] = defaultdict(list)
    for (state, lower, upper), target in support.transitions.items():
        outgoing[state].append(((lower, upper), target))

    initial = (support.start, prop.q0, prop.q0)
    parent = {initial: None}
    queue = deque([initial])
    explored_edges = 0

    while queue:
        support_state, lower_state, upper_state = queue.popleft()
        if (
            support_state in support.accepting
            and lower_state == prop.bad
            and upper_state != prop.bad
        ):
            witness = _reconstruct(
                parent,
                (support_state, lower_state, upper_state),
            )
            return {
                "passes": False,
                "certified": False,
                "support_exact": support.exact,
                "status": (
                    "FAIL"
                    if support.exact
                    else "UNRESOLVED_OVERAPPROXIMATION"
                ),
                "witness": witness,
                "explored_product_states": len(parent),
                "explored_product_edges": explored_edges,
            }
        for (lower, upper), next_support in outgoing[support_state]:
            explored_edges += 1
            next_state = (
                next_support,
                prop.step_val(lower_state, lower),
                prop.step_val(upper_state, upper),
            )
            if next_state not in parent:
                parent[next_state] = (
                    (support_state, lower_state, upper_state),
                    (lower, upper),
                )
                queue.append(next_state)

    return {
        "passes": True,
        "certified": True,
        "support_exact": support.exact,
        "status": "PASS",
        "witness": None,
        "explored_product_states": len(parent),
        "explored_product_edges": explored_edges,
    }
