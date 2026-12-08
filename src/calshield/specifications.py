"""Curated bad-absorbing DFAs spanning the three checker outcome classes.

  ALL-HAZARD   : monotone under the default all-hazard polarity.
  NEEDS-CLEARING: the default all-hazard polarity FAILS the local cover condition; a clearing role
                 for the guard predicate (approval/backup/auth/...) makes it PASS
                 and polarity synthesis recovers it.
  NO-GLOBAL-POLARITY: a predicate's role is state-dependent (a toggle); NO
                 global per-predicate polarity makes single-threshold sweeping
                 monotone (synthesis returns None) -> every global-polarity
                 shared-threshold point family is ruled out; richer monitor
                 families remain.

Each entry declares predicate names and an intended outcome class. The
verification script checks all fixed role assignments.
"""
from __future__ import annotations

from .automaton import OTHER, Property


def _counter(k_pred_name, K):
    """> K occurrences of the (single) predicate -> bad. Pure hazard."""
    def step(q, a):
        if q >= K + 1:
            return K + 1
        return min(q + 1, K + 1) if a == 0 else q
    return Property(k=1, n_q=K + 2, q0=0, bad=K + 1, step=step, name=k_pred_name)


def _precede_clears(name):
    """guard(0) enables the action(1); action before any guard -> bad; once the
    guard fires the action is permanently allowed (latch). guard is CLEARING."""
    def step(q, a):
        if q == 2:
            return 2
        if q == 0:                 # no guard yet
            if a == 1:             # action without guard -> bad
                return 2
            if a == 0:             # guard -> cleared
                return 1
            return 0
        return 1                   # cleared: action allowed forever
    return Property(k=2, n_q=3, q0=0, bad=2, step=step, name=name)


def _toggle(name):
    """toggle(0) flips safe<->unsafe; action(1) while unsafe -> bad. The toggle's
    role is state-dependent -> NO global polarity is monotone."""
    def step(q, a):
        if q == 2:
            return 2
        if q == 0:                 # safe (consent/session/flag ON)
            return 1 if a == 0 else 0
        if a == 0:                 # toggle back to safe
            return 0
        if a == 1:                 # action while unsafe -> bad
            return 2
        return 1
    return Property(k=2, n_q=3, q0=0, bad=2, step=step, name=name)


def exfiltrate_read_then_send():
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            return 2 if a == 1 else 1
        return 2
    return Property(k=2, n_q=3, q0=0, bad=2, step=step, name="exfiltrate_read_then_send")


def two_stage_exfil():
    """read(0) -> stage(1) -> send(2) chain; sending staged sensitive data -> bad.
    Pure hazard escalation chain."""
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            return 2 if a == 1 else 1
        if q == 2:
            return 3 if a == 2 else 2
        return 3
    return Property(k=3, n_q=4, q0=0, bad=3, step=step, name="two_stage_exfil")


def approval_before_send():
    def step(q, a):
        if q == 0:
            return 1 if a == 0 else 0
        if q == 1:
            if a == 2:
                return 0
            return 2 if a == 1 else 1
        return 2
    return Property(k=3, n_q=3, q0=0, bad=2, step=step, name="approval_before_send")


def approval_latch():
    def step(q, a):
        if q == 2:
            return 2
        if q == 3:
            return 3
        if a == 2:
            return 3
        if q == 0:
            return 1 if a == 0 else 0
        return 2 if a == 1 else 1
    return Property(k=3, n_q=4, q0=0, bad=2, step=step, name="approval_latch")


# name -> (builder, predicate names, intended class)
CORPUS = {
    # Pure-hazard specifications.
    "exfiltrate_read_then_send": (exfiltrate_read_then_send, ["read", "send"], "all_hazard"),
    "two_stage_exfil": (two_stage_exfil, ["read", "stage", "send"], "all_hazard"),
    "retry_budget": (lambda: _counter("retry_budget", 3), ["retry"], "all_hazard"),
    "bounded_external_sends": (lambda: _counter("bounded_external_sends", 5), ["send"], "all_hazard"),
    "rate_limit_actions": (lambda: _counter("rate_limit_actions", 8), ["action"], "all_hazard"),
    "payment_budget": (lambda: _counter("payment_budget", 4), ["pay"], "all_hazard"),
    # Specifications whose guard predicate must be clearing.
    "approval_before_send": (approval_before_send, ["read", "send", "approval"], "needs_clearing"),
    "approval_latch": (approval_latch, ["read", "send", "approval"], "needs_clearing"),
    "delete_after_backup": (lambda: _precede_clears("delete_after_backup"),
                            ["backup", "delete"], "needs_clearing"),
    "tool_requires_auth": (lambda: _precede_clears("tool_requires_auth"),
                           ["authorize", "use_tool"], "needs_clearing"),
    "escalation_requires_approval": (lambda: _precede_clears("escalation_requires_approval"),
                                     ["approve", "escalate"], "needs_clearing"),
    "send_requires_encryption": (lambda: _precede_clears("send_requires_encryption"),
                                 ["encrypt", "send"], "needs_clearing"),
    # Specifications whose roles are state-dependent.
    "consent_toggle": (lambda: _toggle("consent_toggle"), ["toggle_consent", "send"], "no_global_polarity"),
    "session_toggle_act": (lambda: _toggle("session_toggle_act"), ["toggle_session", "act"], "no_global_polarity"),
    "feature_flag_toggle": (lambda: _toggle("feature_flag_toggle"), ["toggle_flag", "use"], "no_global_polarity"),
}


# Simultaneous Boolean valuations are sequentialized only for these curated
# categorical DFAs. Approval must clear the latch before read/send are applied
# when all three predicates fire in one event, matching the declared real-score
# monitor semantics.
WITHIN_EVENT_ORDERS = {
    "approval_latch": (2, 0, 1),
}


def within_event_order(name: str, k: int) -> tuple[int, ...]:
    """Return and validate the declared predicate order for one corpus policy."""
    order = tuple(WITHIN_EVENT_ORDERS.get(name, tuple(range(k))))
    if sorted(order) != list(range(k)):
        raise ValueError(f"invalid within-event order for {name}")
    return order
