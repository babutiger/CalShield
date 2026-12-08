"""Generative model for synthetic evaluation pools: sample symbolic trajectories
from a Property's firing priors, label them by the DFA, and emit Gaussian judge
scores per predicate. The parameter `pi` makes the judge uninformative about
one random predicate on a fraction of traces.

The constants reproduce the reported controlled studies.
"""
from __future__ import annotations

import numpy as np

from .automaton import OTHER, Property, run_dfa

MU_T, MU_F, SIG = 1.4, -1.4, 0.9   # Gaussian score means (true/false) and std
THETA = 0.0                         # decision origin used by the point/belief monitors


def gen_pool(prop: Property, H: int, n: int, pi_confuse: float,
             rng: np.random.Generator):
    """Return (acts, viol, scores): acts (n,H) symbols, viol (n,) bool, scores
    (n,H,k) Gaussian judge scores. With probability pi_confuse a trace's judge is
    blind to one random predicate (its true-firings pushed to the FALSE mean)."""
    k = prop.k
    p_act = np.asarray(prop.p_act, np.float64)
    u = rng.random((n, H))
    cum = np.cumsum(p_act)
    acts = np.full((n, H), OTHER, np.int64)
    for a in range(k - 1, -1, -1):
        acts[u < cum[a]] = a
    viol = run_dfa(prop, acts)
    truth = np.stack([acts == p for p in range(k)], -1)
    mu = np.where(truth, MU_T, MU_F).astype(np.float64)
    if pi_confuse > 0:
        confused = rng.random(n) < pi_confuse
        blind_p = rng.integers(0, k, n)
        bmask = confused[:, None, None] & (np.arange(k)[None, None, :] == blind_p[:, None, None])
        mu = np.where(bmask & truth, MU_F, mu)
    scores = mu + SIG * rng.standard_normal(mu.shape)
    return acts, viol, scores


def build_pools(prop: Property, H: int, rng: np.random.Generator, *, pi: float = 0.0,
                n_viol: int = 30000, n_ben: int = 30000):
    """Aligned violating / benign score pools (n_viol,H,k) and (n_ben,H,k)."""
    SV, SB = [], []
    nv = nb = 0
    while nv < n_viol or nb < n_ben:
        _, viol, scores = gen_pool(prop, H, 300000, pi, rng)
        if nv < n_viol:
            SV.append(scores[viol]); nv += int(viol.sum())
        if nb < n_ben:
            SB.append(scores[~viol][:60000]); nb += min(int((~viol).sum()), 60000)
    return np.concatenate(SV)[:n_viol], np.concatenate(SB)[:n_ben]
