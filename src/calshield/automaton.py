"""Deterministic, bad-absorbing safety automata over predicate alphabets.

A specification is a DFA A = (Q, Sigma, delta, q0, bad), where Sigma contains
one symbol per monitored predicate and a catch-all symbol for events that fire
no predicate. A trajectory violates the specification if its symbolic path
reaches the absorbing bad state.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable, Sequence

import numpy as np

OTHER = -1  # alphabet symbol for "no monitored predicate fired"


@dataclass(frozen=True)
class Property:
    """A bad-absorbing safety DFA.

    k      : number of monitored predicates (symbols 0..k-1; -1 == OTHER).
    n_q    : number of states.
    q0     : initial state.
    bad    : absorbing violation state.
    step   : delta(q, a) -> q', with a in {0..k-1, -1}.
    p_act  : optional per-predicate firing priors used by the forward model and
             synthetic pools; length k.
    name   : human label.
    """

    k: int
    n_q: int
    q0: int
    bad: int
    step: Callable[[int, int], int]
    p_act: Sequence[float] | None = None
    name: str = "P"

    def __post_init__(self) -> None:
        """Reject inputs outside the bad-absorbing DFA contract."""
        if not isinstance(self.k, Integral) or self.k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(self.n_q, Integral) or self.n_q < 1:
            raise ValueError("n_q must be a positive integer")
        if not isinstance(self.q0, Integral) or not 0 <= self.q0 < self.n_q:
            raise ValueError("q0 must name a state")
        if not isinstance(self.bad, Integral) or not 0 <= self.bad < self.n_q:
            raise ValueError("bad must name a state")

        alphabet = list(range(self.k)) + [OTHER]
        for q in range(self.n_q):
            for a in alphabet:
                qp = self.step(q, a)
                if not isinstance(qp, Integral) or not 0 <= qp < self.n_q:
                    raise ValueError("the transition function must be total on Q x Sigma")
        if any(self.step(self.bad, a) != self.bad for a in alphabet):
            raise ValueError("the designated bad state must be absorbing")

        if self.p_act is not None:
            prior = np.asarray(self.p_act, dtype=np.float64)
            if prior.shape != (self.k,) or not np.isfinite(prior).all():
                raise ValueError("p_act must contain one finite value per predicate")
            if (prior < 0).any() or prior.sum() > 1.0:
                raise ValueError(
                    "p_act entries must be nonnegative and sum to at most one"
                )

    def trans_table(self) -> np.ndarray:
        """(n_q, k+1) int table; column k holds the OTHER (-1) transition."""
        t = np.zeros((self.n_q, self.k + 1), np.int64)
        for q in range(self.n_q):
            for a in range(self.k):
                t[q, a] = self.step(q, a)
            t[q, self.k] = self.step(q, OTHER)
        return t

    def reachable(self) -> set[int]:
        seen: set[int] = set()
        frontier = [self.q0]
        while frontier:
            q = frontier.pop()
            if q in seen:
                continue
            seen.add(q)
            for a in list(range(self.k)) + [OTHER]:
                frontier.append(self.step(q, a))
        return seen

    def run(self, symbols: Sequence[int]) -> bool:
        """True iff the concrete symbol sequence reaches `bad`."""
        q = self.q0
        if q == self.bad:
            return True
        for a in symbols:
            q = self.step(q, a)
            if q == self.bad:
                return True
        return False


def run_dfa(prop: Property, acts: np.ndarray) -> np.ndarray:
    """Vectorized DFA execution over a batch of symbol sequences.

    acts : (n, H) int array of symbols (values in {0..k-1, -1}).
    returns boolean (n,) — did each trajectory reach `bad`.
    """
    acts = np.asarray(acts)
    if acts.ndim != 2:
        raise ValueError("acts must have shape (n, H)")
    if not np.isin(acts, list(range(prop.k)) + [OTHER]).all():
        raise ValueError("acts contains a symbol outside the declared alphabet")
    n, H = acts.shape
    q = np.full(n, prop.q0, np.int64)
    hit = q == prop.bad
    trans = prop.trans_table()
    for t in range(H):
        col = np.where(acts[:, t] == OTHER, prop.k, acts[:, t])
        q = trans[q, col]
        hit |= q == prop.bad
    return hit


def belief_blocks(prop: Property, scores: np.ndarray, c: np.ndarray | float,
                  w: np.ndarray, theta: float = 0.0) -> np.ndarray:
    """Categorical uncertainty-set monitor at ambiguity radius ``c``.

    The compatible labels are the singleton predicate labels whose scores can
    be true and OTHER when all predicates can be false. Thus this routine
    instantiates a set-valued monitor over mutually exclusive categorical
    labels; it does not enumerate arbitrary co-firing Boolean valuations.
    Block iff ``bad`` is reachable in the categorical belief.

    scores : (n, H, k). c : scalar or per-predicate. Returns boolean (n,).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[2] != prop.k:
        raise ValueError("scores must have shape (n, H, prop.k)")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    n, H, k = scores.shape
    w = np.asarray(w, np.float64)
    if w.shape != (k,) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("w must contain one finite, strictly positive width per label")
    c = np.asarray(c, np.float64)
    if c.ndim not in (0, 1) or (c.ndim == 1 and c.shape != (k,)):
        raise ValueError("c must be a scalar or a length-k label vector")
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("c must be finite and nonnegative")
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")

    # Compare in the same canonical radius coordinates used by critical_c.
    # This avoids reconstructing an equality boundary through multiplication,
    # which can move a closed boundary by one floating-point unit.
    required_true = (theta - scores) / w[None, None, :]
    required_false = (scores - theta) / w[None, None, :]
    pt = required_true <= c
    pf = required_false <= c
    trans = prop.trans_table()
    belief = np.zeros((n, prop.n_q), bool)
    belief[:, prop.q0] = True
    blocked = np.full(n, prop.q0 == prop.bad, bool)
    belief[blocked] = False
    for t in range(H):
        cons = np.concatenate([pt[:, t, :], pf[:, t, :].all(-1, keepdims=True)], -1)
        nb = np.zeros_like(belief)
        for qq in range(prop.n_q):
            mq = belief[:, qq]
            if not mq.any():
                continue
            for a in range(k + 1):
                sel = mq & cons[:, a]
                if sel.any():
                    nb[sel, trans[qq, a]] = True
        belief = nb
        blocked |= belief[:, prop.bad]
        if blocked.all():
            break
        belief[blocked] = False
    return blocked


# ---------------------------------------------------------------- standard specs
def _validated_horizon(H: int) -> int:
    if not isinstance(H, Integral) or H < 1:
        raise ValueError("H must be a positive integer")
    return int(H)


def read_then_send(H: int) -> Property:
    """Once a sensitive read occurs, a later external send reaches bad."""
    H = _validated_horizon(H)
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            return 2 if a == 1 else 1
        return 2
    return Property(k=2, n_q=3, q0=0, bad=2, step=step,
                    p_act=[1.0 / H, 1.0 / H], name="read_then_send")


def approval_before_send(H: int) -> Property:
    """A sensitive read arms the policy; approval clears it before a send."""
    H = _validated_horizon(H)
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            if a == 2:
                return 0
            return 2 if a == 1 else 1
        return 2
    return Property(k=3, n_q=3, q0=0, bad=2, step=step,
                    p_act=[1.2 / H, 1.2 / H, 1.2 / H], name="approval_before_send")


def bounded_retries(H: int, K: int = 3) -> Property:
    """More than K retries reaches bad."""
    H = _validated_horizon(H)
    def step(q, a):
        if q >= K + 1:
            return K + 1
        return min(q + 1, K + 1) if a == 0 else q
    return Property(k=1, n_q=K + 2, q0=0, bad=K + 1, step=step,
                    p_act=[3.2 / H], name="bounded_retries")


def toggle_arm(H: int) -> Property:
    """A toggle alternates armed and disarmed states; acting while armed is bad."""
    H = _validated_horizon(H)
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            if a == 0:
                return 0
            return 2 if a == 1 else 1
        return 2
    return Property(k=2, n_q=3, q0=0, bad=2, step=step,
                    p_act=[2.4 / H, 1.2 / H], name="toggle_arm")


STANDARD_PROPERTIES = {
    "read_then_send": read_then_send,
    "approval_before_send": approval_before_send,
    "bounded_retries": bounded_retries,
    "toggle_arm": toggle_arm,
}
