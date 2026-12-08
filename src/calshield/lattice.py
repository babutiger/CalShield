"""Decide universal nesting for Boolean event valuations.

The categorical form assumes each event carries one label. Here predicates fire
independently, so an event's label is the set
of predicates whose score crossed threshold -- a valuation v in 2^P (e.g. a
single send that is both `sensitive_read` and `external_send`). This module
gives the correct object for that setting.

Threshold sweeping in the lattice. With a per-predicate polarity, raising the
global offset d fires each HAZARD more and each CLEARING less, so the event
valuation moves monotonically UP in the polarity-induced product order
    v <=_pol v'  iff  (v ∩ Haz) ⊆ (v' ∩ Haz)  and  (v' ∩ Clr) ⊆ (v ∩ Clr).
Its covers are the elementary moves: add one hazard, or drop one clearing.

Threshold sweeping over 2^P is monotone-conservative
iff for every reachable state q and every cover v ⋖ v':
    delta(q, v)  ≼  delta(q, v')            (local cover condition)
with ≼ the closer-to-bad simulation preorder over the 2^P-alphabet automaton.
Decidable in time polynomial in |Q| and |Σ| = 2^k (k = #predicates, small in
practice), with machine-checkable witnesses. Polarity synthesis and the three
outcome classes carry over.

LatticeProperty accepts an arbitrary transition on Boolean valuations. Its
``from_property`` convenience adapter builds one from a categorical DFA by
applying fired predicates in a declared within-event order; the empty
valuation applies OTHER.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral
from typing import Callable, Sequence

from .automaton import OTHER, Property


@dataclass(frozen=True)
class LatticeProperty:
    """A bad-absorbing DFA whose alphabet is the full Boolean lattice 2^P."""
    k: int
    n_q: int
    q0: int
    bad: int
    transition: Callable[[int, frozenset], int]
    order: Sequence[int] | None = None
    name: str = "L"

    def __post_init__(self) -> None:
        if not isinstance(self.k, Integral) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(self.n_q, Integral) or self.n_q < 1:
            raise ValueError("n_q must be a positive integer")
        if not isinstance(self.q0, Integral) or not 0 <= self.q0 < self.n_q:
            raise ValueError("q0 must name a state")
        if not isinstance(self.bad, Integral) or not 0 <= self.bad < self.n_q:
            raise ValueError("bad must name a state")

        order = tuple(range(self.k)) if self.order is None else tuple(self.order)
        if sorted(order) != list(range(self.k)):
            raise ValueError("order must be a permutation of predicate indices")
        object.__setattr__(self, "order", order)

        for q in range(self.n_q):
            for valuation in powerset(self.k):
                qp = self.transition(q, valuation)
                if not isinstance(qp, Integral) or not 0 <= qp < self.n_q:
                    raise ValueError("the valuation transition must be total on Q x 2^P")
        if any(
            self.transition(self.bad, valuation) != self.bad
            for valuation in powerset(self.k)
        ):
            raise ValueError("the designated bad state must be absorbing")

    def step_val(self, q: int, v) -> int:
        """Apply one declared Boolean valuation after validating its alphabet."""
        if not isinstance(q, Integral) or not 0 <= q < self.n_q:
            raise ValueError("q must name a state")
        try:
            items = tuple(v)
        except TypeError as exc:
            raise ValueError("a valuation must be an iterable of predicate indices") from exc
        if any(
            not isinstance(predicate, Integral)
            or not 0 <= predicate < self.k
            for predicate in items
        ):
            raise ValueError("a valuation contains a predicate outside the alphabet")
        if len(set(items)) != len(items):
            raise ValueError("a valuation must not contain duplicate predicates")
        return self.transition(q, frozenset(items))

    @classmethod
    def from_property(cls, prop: Property, order=None, name=None):
        order = tuple(range(prop.k)) if order is None else tuple(order)

        def transition(q: int, valuation: frozenset) -> int:
            if not valuation:
                return prop.step(q, OTHER)
            for predicate in order:
                if predicate in valuation:
                    q = prop.step(q, predicate)
            return q

        return cls(k=prop.k, n_q=prop.n_q, q0=prop.q0, bad=prop.bad,
                   transition=transition, order=order,
                   name=name or (prop.name + "@2^P"))

    @classmethod
    def from_transition(cls, *, k: int, n_q: int, q0: int, bad: int,
                        transition: Callable[[int, frozenset], int],
                        name: str = "L"):
        """Construct a general Boolean-valuation DFA without sequentialization."""
        return cls(k=k, n_q=n_q, q0=q0, bad=bad, transition=transition, name=name)

    def transition_table(self) -> dict[tuple[int, frozenset], int]:
        """Materialize the explicit alphabet once for checker reuse."""
        return {
            (q, valuation): self.step_val(q, valuation)
            for q in range(self.n_q)
            for valuation in powerset(self.k)
        }

    def reachable(self) -> set[int]:
        return _reachable_from_table(self, self.transition_table())


def _reachable_from_table(
    prop: LatticeProperty, transitions: dict[tuple[int, frozenset], int]
) -> set[int]:
    """Reachable states using a materialized valuation transition table."""
    seen, frontier = set(), [prop.q0]
    allv = powerset(prop.k)
    while frontier:
        q = frontier.pop()
        if q in seen:
            continue
        seen.add(q)
        for v in allv:
            frontier.append(transitions[(q, v)])
    return seen


def powerset(k: int) -> list[frozenset]:
    out = []
    elems = list(range(k))
    for r in range(k + 1):
        for c in combinations(elems, r):
            out.append(frozenset(c))
    return out


def _validated_roles(k: int, sgn) -> dict[int, int]:
    roles = {}
    for predicate in range(k):
        try:
            role = sgn[predicate]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("roles must assign every predicate") from error
        if role not in (-1, +1):
            raise ValueError("each role must be +1 (hazard) or -1 (clearing)")
        roles[predicate] = int(role)
    return roles


def valuation_covers(k: int, sgn) -> list[tuple[frozenset, frozenset]]:
    """All cover pairs v ⋖ v' in the polarity-induced lattice: add one hazard, or drop one
    clearing."""
    roles = _validated_roles(k, sgn)
    haz = [p for p in range(k) if roles[p] == +1]
    clr = [p for p in range(k) if roles[p] == -1]
    covers = []
    for v in powerset(k):
        for h in haz:
            if h not in v:
                covers.append((v, v | {h}))
        for c in clr:
            if c in v:
                covers.append((v, v - {c}))
    return covers


def state_preorder(
    prop: LatticeProperty,
    transitions: dict[tuple[int, frozenset], int] | None = None,
) -> dict:
    """Greatest fixpoint of ≼ over the 2^P-alphabet automaton."""
    n = prop.n_q
    allv = powerset(prop.k)
    transitions = prop.transition_table() if transitions is None else transitions
    R = {(q, qp): True for q in range(n) for qp in range(n)}
    for q in range(n):
        for qp in range(n):
            if q == prop.bad and qp != prop.bad:
                R[(q, qp)] = False
    changed = True
    while changed:
        changed = False
        for q in range(n):
            for qp in range(n):
                if not R[(q, qp)]:
                    continue
                for v in allv:
                    if not R[(transitions[(q, v)], transitions[(qp, v)])]:
                        R[(q, qp)] = False
                        changed = True
                        break
    return R


def _witness_val(
    prop: LatticeProperty, p: int, pp: int,
    transitions: dict[tuple[int, frozenset], int],
):
    """Shortest valuation-suffix separating p from pp (uncapped product BFS)."""
    allv = powerset(prop.k)
    if p == prop.bad and pp != prop.bad:
        return []
    seen = {(p, pp)}
    dq = deque([((p, pp), [])])
    while dq:
        (qa, qb), path = dq.popleft()
        for v in allv:
            na, nb = transitions[(qa, v)], transitions[(qb, v)]
            if na == prop.bad and nb != prop.bad:
                return path + [sorted(v)]
            if (na, nb) not in seen:
                seen.add((na, nb))
                dq.append(((na, nb), path + [sorted(v)]))
    return None


def _reaching_prefix_val(
    prop: LatticeProperty, target: int,
    transitions: dict[tuple[int, frozenset], int],
):
    """Shortest valuation word taking q0 to ``target``."""
    if target == prop.q0:
        return []
    allv = powerset(prop.k)
    seen = {prop.q0}
    queue = deque([(prop.q0, [])])
    while queue:
        q, path = queue.popleft()
        for v in allv:
            qp = transitions[(q, v)]
            serialized = sorted(v)
            if qp == target:
                return path + [serialized]
            if qp not in seen:
                seen.add(qp)
                queue.append((qp, path + [serialized]))
    return None


def _check_nesting_cached(
    prop: LatticeProperty,
    roles: dict[int, int],
    transitions: dict[tuple[int, frozenset], int],
    preorder: dict,
    reachable: set[int],
):
    """Internal checker over precomputations produced by this module."""
    for q in sorted(reachable):
        for (v, vp) in valuation_covers(prop.k, roles):
            pa, pb = transitions[(q, v)], transitions[(q, vp)]
            if not preorder[(pa, pb)]:
                return False, {"q": q,
                               "prefix": _reaching_prefix_val(
                                   prop, q, transitions
                               ),
                               "cover": (sorted(v), sorted(vp)),
                               "delta_qa": pa, "delta_qb": pb,
                               "u": _witness_val(
                                   prop, pa, pb, transitions
                               )}
    return True, None


def _check_predicate_direction_cached(
    prop: LatticeProperty,
    predicate: int,
    role: int,
    transitions: dict[tuple[int, frozenset], int],
    preorder: dict,
    reachable: set[int],
    *,
    include_witness: bool,
):
    """Check all covers along one predicate coordinate in one direction."""
    if role not in (-1, +1):
        raise ValueError("role must be +1 (hazard) or -1 (clearing)")
    base_valuations = [
        valuation for valuation in powerset(prop.k)
        if predicate not in valuation
    ]
    for q in sorted(reachable):
        for base in base_valuations:
            with_predicate = base | {predicate}
            if role == +1:
                left, right = base, with_predicate
            else:
                left, right = with_predicate, base
            left_successor = transitions[(q, left)]
            right_successor = transitions[(q, right)]
            if not preorder[(left_successor, right_successor)]:
                violation = {
                    "predicate": predicate,
                    "role": "hazard" if role == +1 else "clearing",
                    "q": q,
                    "cover": (sorted(left), sorted(right)),
                    "delta_qa": left_successor,
                    "delta_qb": right_successor,
                }
                if include_witness:
                    violation = _materialize_direction_witness_cached(
                        prop, violation, transitions
                    )
                return False, violation
    return True, None


def _materialize_direction_witness_cached(
    prop: LatticeProperty,
    violation: dict,
    transitions: dict[tuple[int, frozenset], int],
):
    """Attach shortest prefix and suffix certificates to a failed edge."""
    witness = dict(violation)
    witness["prefix"] = _reaching_prefix_val(
        prop, int(violation["q"]), transitions
    )
    witness["u"] = _witness_val(
        prop,
        int(violation["delta_qa"]),
        int(violation["delta_qb"]),
        transitions,
    )
    return witness


def _analyze_role_directions_cached(
    prop: LatticeProperty,
    transitions: dict[tuple[int, frozenset], int],
    preorder: dict,
    reachable: set[int],
    *,
    include_witness: bool,
):
    """Return exact per-predicate feasibility for both polarity directions."""
    analysis = {}
    for predicate in range(prop.k):
        hazard_ok, hazard_witness = _check_predicate_direction_cached(
            prop,
            predicate,
            +1,
            transitions,
            preorder,
            reachable,
            include_witness=include_witness,
        )
        clearing_ok, clearing_witness = _check_predicate_direction_cached(
            prop,
            predicate,
            -1,
            transitions,
            preorder,
            reachable,
            include_witness=include_witness,
        )
        analysis[predicate] = {
            "hazard": {
                "passes": hazard_ok,
                "witness": hazard_witness,
            },
            "clearing": {
                "passes": clearing_ok,
                "witness": clearing_witness,
            },
        }
    return analysis


def check_nesting(prop: LatticeProperty, sgn):
    """Decide the local cover condition from validated property data."""
    roles = _validated_roles(prop.k, sgn)
    transitions = prop.transition_table()
    preorder = state_preorder(prop, transitions)
    reachable = _reachable_from_table(prop, transitions)
    return _check_nesting_cached(
        prop, roles, transitions, preorder, reachable
    )


def analyze_role_directions(prop: LatticeProperty):
    """Diagnose each predicate as hazard and clearing without role enumeration.

    The state preorder, reachable states, and valuation transition table do not
    depend on the role assignment.  A predicate's role changes only the
    direction of covers along that predicate's Boolean-lattice coordinate.
    The returned record therefore gives exact directional feasibility and a
    machine-checkable witness for every failed direction.
    """
    transitions = prop.transition_table()
    preorder = state_preorder(prop, transitions)
    reachable = _reachable_from_table(prop, transitions)
    return _analyze_role_directions_cached(
        prop,
        transitions,
        preorder,
        reachable,
        include_witness=True,
    )


def _compact_roles_from_analysis(analysis: dict):
    """Convert directional feasibility into one assignment and a product set."""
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


def synthesize_roles(prop: LatticeProperty):
    """Construct a complete fixed-role assignment by coordinate factorization.

    Returns ``(assignment | None, per-predicate admissible roles)``.  The
    admissible sets give the exact directional feasibility of every predicate
    and compactly represent the Cartesian product of all passing assignments
    when that product is nonempty.  If no global assignment exists, only the
    predicates with no feasible direction have empty sets.
    """
    analysis = analyze_role_directions(prop)
    return _compact_roles_from_analysis(analysis)
