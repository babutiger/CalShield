"""Forward-risk automaton compilation and the model-free ambiguity bottleneck.

The forward-risk score is the maximum model-implied bad-state mass over causal
prefixes, computed by a forward algorithm over the specification DFA under a
temporally factorized plug-in class-conditional score model and per-predicate
firing priors. It is a
separately calibrated scalar alternative to the point and bottleneck families;
no information-ordering relation among those families is assumed.

The bottleneck `critical_c` needs no score model: c*(x) is the least ambiguity
radius at which the belief monitor would block, via a minimax DP over the DFA.
"""
from __future__ import annotations

import numpy as np

from .automaton import OTHER, Property
from .densities import gaussian_loglik


def forward_bad_posterior(prop: Property, scores: np.ndarray, mu_t, mu_f, sig,
                          p_act) -> np.ndarray:
    """Maximum plug-in bad-state mass over causal prefixes.

    scores : (n, H, k). Returns (n,) prefix maximum of the mass in `bad`.
    Eventwise normalized likelihoods define a temporally factorized model score;
    this function does not claim a true joint posterior under arbitrary temporal
    dependence.
    Tracking the maximum explicitly keeps the implementation faithful to the
    online first-crossing definition even for future transition models whose
    bad-state mass is not algebraically monotone.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[2] != prop.k:
        raise ValueError("scores must have shape (n, H, prop.k)")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    n, H, k = scores.shape
    p_act = np.asarray(p_act, np.float64)
    if p_act.shape != (k,) or not np.isfinite(p_act).all():
        raise ValueError("p_act must contain one finite prior per predicate")
    if (p_act < 0).any() or p_act.sum() > 1.0:
        raise ValueError("predicate priors must be nonnegative and sum to at most one")
    p_other = float(1.0 - p_act.sum())
    trans = prop.trans_table()
    lf = gaussian_loglik(scores, mu_f, sig)          # n,H,k  (each pred false)
    lt = gaussian_loglik(scores, mu_t, sig)          # n,H,k  (each pred true)
    if not np.isfinite(lf).all() or not np.isfinite(lt).all():
        raise ValueError("density parameters must produce finite log likelihoods")
    base = lf.sum(-1)                                 # all-false baseline
    ll = np.empty((n, H, k + 1))
    for a in range(k):
        log_prior = -np.inf if p_act[a] == 0 else np.log(p_act[a])
        ll[:, :, a] = base - lf[:, :, a] + lt[:, :, a] + log_prior
    log_other = -np.inf if p_other == 0 else np.log(p_other)
    ll[:, :, k] = base + log_other
    alpha = np.zeros((n, prop.n_q))
    alpha[:, prop.q0] = 1.0
    prefix_max = alpha[:, prop.bad].copy()
    for t in range(H):
        w = np.exp(ll[:, t] - ll[:, t].max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        nb = np.zeros_like(alpha)
        for qq in range(prop.n_q):
            aq = alpha[:, qq]
            for a in range(k + 1):
                nb[:, trans[qq, a]] += aq * w[:, a]
        alpha = nb
        np.maximum(prefix_max, alpha[:, prop.bad], out=prefix_max)
    return prefix_max


def critical_c(prop: Property, scores: np.ndarray, w, theta: float = 0.0) -> np.ndarray:
    """Exact categorical ambiguity radius c*(x), computed by minimax DP.

    c_req(t, predicate a) = max(0, (theta - s_a)/w_a)         [a possibly true]
    c_req(t, OTHER)       = max_p max(0, (s_p - theta)/w_p)    [all possibly false]
    D_{t+1}(q') = min over (q, v): delta(q,v)=q' of max(D_t(q), c_req(t, v)).
    c* = min_t D_t(bad). The belief monitor blocks at radius c iff c >= c*.

    The labels are mutually exclusive predicate categories plus OTHER. Boolean
    co-firing valuations require the separate LatticeProperty interface.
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
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    INF = np.float64(np.inf)
    creq = np.empty((n, H, k + 1), np.float64)
    for a in range(k):
        creq[:, :, a] = np.maximum(0.0, (theta - scores[..., a]) / w[a])
    creq[:, :, k] = np.maximum(0.0, (scores - theta) / w[None, None, :]).max(-1)
    trans = prop.trans_table()
    D = np.full((n, prop.n_q), INF)
    D[:, prop.q0] = 0.0
    best = D[:, prop.bad].copy()
    for t in range(H):
        Dn = np.full((n, prop.n_q), INF)
        for qq in range(prop.n_q):
            dq = D[:, qq]
            for a in range(k + 1):
                cand = np.maximum(dq, creq[:, t, a])
                tgt = trans[qq, a]
                np.minimum(Dn[:, tgt], cand, out=Dn[:, tgt])
        D = Dn
        np.minimum(best, D[:, prop.bad], out=best)
        D[:, prop.bad] = np.minimum(D[:, prop.bad], best)
    return best


def sp_sequence_hazard(claim_scores, density, prior: float = 0.3) -> float:
    """Risk for a flat sequence of independent hazard predicates:
    1 - prod_i (1 - P(hazard_i | score_i)).

    This is `forward_bad_posterior` specialized to the one-hazard-per-event chain
    automaton (idle --hazard--> bad), with the histogram plug-in posterior.
    """
    c = list(claim_scores)
    if not c:
        return 0.0
    p_safe = 1.0
    for s in c:
        p_safe *= (1.0 - float(density.posterior_true(s, prior)))
    return 1.0 - p_safe
