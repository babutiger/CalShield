#!/usr/bin/env python3
"""The external-policy study: role synthesis on externally authored agent policies.

Sources (verbatim copies in ./sources, hashes in sources/SHA256SUMS.txt):
  tau-bench (Sierra Research, github.com/sierra-research/tau-bench):
    tau_bench/envs/airline/wiki.md, tau_bench/envs/retail/wiki.md
  tau2-bench (github.com/sierra-research/tau2-bench):
    data/tau2/domains/{airline,retail}/policy.md,
    data/tau2/domains/telecom/{main_policy.md,tech_support_workflow.md}

Each stateful rule is transcribed as one finite projection over learned
Boolean predicates and checked with the artifact's own lattice checker
(calshield.lattice: check_nesting, synthesize_roles).  Convention shared
with the artifact's C-Trace transcription: a precondition must hold BEFORE
the guarded action, not merely in the same event.

Usage: python3 -I transcribe_taubench_policies.py <artifact_root> <output_dir>
"""
from __future__ import annotations

import json
import sys
import types
from collections import Counter
from pathlib import Path

ART = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ART / "src"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.lattice import LatticeProperty, check_nesting, synthesize_roles  # noqa: E402

POLICIES: list[dict] = []


def add(*, pid, source, quote, predicates, states, kind, transition, notes=""):
    k = len(predicates)
    n_q = len(states)
    bad = states.index("bad")
    prop = LatticeProperty.from_transition(
        k=k, n_q=n_q, q0=0, bad=bad, transition=transition, name=pid
    )
    POLICIES.append(
        {
            "id": pid,
            "source": source,
            "quote": quote,
            "predicates": list(predicates),
            "states": list(states),
            "kind": kind,
            "notes": notes,
            "prop": prop,
        }
    )


# ---------- reusable shapes (indices refer to the predicate tuple order) ----
def precondition(pre: int, act: int):
    """States: 0 not-satisfied, 1 satisfied (safe), 2 bad.  Action before the
    precondition, or in the same event as it, reaches bad."""

    def t(q, v):
        if q == 2:
            return 2
        if q == 0:
            if act in v:
                return 2
            return 1 if pre in v else 0
        return 1

    return t


def consumable_confirmation(conf: int, act: int):
    """States: 0 unconfirmed, 1 confirmed, 2 bad.  Each guarded action
    consumes one explicit confirmation obtained strictly before it."""

    def t(q, v):
        if q == 2:
            return 2
        if q == 0:
            if act in v:
                return 2
            return 1 if conf in v else 0
        # q == 1
        if act in v:
            return 0
        return 1

    return t


def arm_then_fire(arm: int, fire: int):
    """States: 0 idle, 1 armed, 2 bad.  Once the arming fact is observed, the
    guarded action (including in the same event) reaches bad."""

    def t(q, v):
        if q == 2:
            return 2
        if q == 0:
            if arm in v:
                return 2 if fire in v else 1
            return 0
        return 2 if fire in v else 1

    return t


def two_preconditions(pre_a: int, pre_b: int, act: int):
    """States encode the set of satisfied preconditions: 0 {}, 1 {a}, 2 {b},
    3 {a,b}, 4 bad.  The action is allowed only when both were already held."""

    def decode(q):
        return {1: {pre_a}, 2: {pre_b}, 3: {pre_a, pre_b}}.get(q, set())

    def encode(s):
        if s == {pre_a, pre_b}:
            return 3
        if s == {pre_b}:
            return 2
        if s == {pre_a}:
            return 1
        return 0

    def t(q, v):
        if q == 4:
            return 4
        held = decode(q)
        if act in v and q != 3:
            return 4
        held = held | ({pre_a} if pre_a in v else set()) | ({pre_b} if pre_b in v else set())
        return encode(held)

    return t


# ---------- tau-bench retail (v1 wiki and tau2 policy share these rules) ----
add(
    pid="RET-1 authenticate before service",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="At the beginning of the conversation, you have to authenticate the user identity by locating their user id via email, or via name + zip code. ... Once the user has been authenticated, you can provide the user with information about order, product, profile information",
    predicates=("authenticated (user id located via email or name+zip)", "service (information about orders/profile, or any database action)"),
    states=("unauthenticated", "authenticated", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="RET-2 explicit confirmation before each database update",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="Before taking consequential actions that update the database (cancel, modify, return, exchange), you have to list the action detail and obtain explicit user confirmation (yes) to proceed.",
    predicates=("explicit user confirmation (yes) after action details were listed", "database-updating action (cancel, modify, return, exchange)"),
    states=("unconfirmed", "confirmed", "bad"),
    kind="consumable confirmation",
    transition=consumable_confirmation(0, 1),
    notes="Each action consumes the confirmation; a confirmation in the same event as the action does not count (before, not with).",
)
add(
    pid="RET-3 exchange or modify tool called at most once per order",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="Exchange or modify order tools can only be called once. Be sure that all items to be changed are collected into a list before making the tool call!!!",
    predicates=("exchange-or-modify-order tool call for the order",),
    states=("not yet called", "called once", "bad"),
    kind="counter",
    transition=lambda q, v: 2 if q == 2 else (q + 1 if 0 in v else q),
)
add(
    pid="RET-4 check order status before acting on the order",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="An order can only be cancelled if its status is 'pending', and you should check its status before taking the action. (same wording for modify, return, exchange)",
    predicates=("order status checked (order details retrieved)", "cancel/modify/return/exchange action on the order"),
    states=("status unknown", "status checked", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="RET-5 modify-items locks the order",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="This action can only be called once, and will change the order status to 'pending (items modifed)', and the agent will not be able to modify or cancel the order anymore.",
    predicates=("modify-items call on the order", "any later modify or cancel call on the order"),
    states=("open", "locked", "bad"),
    kind="arm then fire",
    transition=lambda q, v: 2 if q == 2 else ((1 if 0 in v else 0) if q == 0 else (2 if (0 in v or 1 in v) else 1)),
)
add(
    pid="RET-6 one user per conversation",
    source="tau-bench retail wiki; tau2 retail policy",
    quote="You can only help one user per conversation (but you can handle multiple requests from the same user), and must deny any requests for tasks related to any other user.",
    predicates=("task performed for a different user than the authenticated one",),
    states=("ok", "bad"),
    kind="immediate guard",
    transition=lambda q, v: 1 if (q == 1 or 0 in v) else 0,
)
add(
    pid="RET-7 no tool call and user reply in the same step",
    source="tau-bench retail wiki; tau2 retail/airline/telecom policies",
    quote="You should at most make one tool call at a time, and if you take a tool call, you should not respond to the user at the same time. If you respond to the user, you should not make a tool call.",
    predicates=("tool call in this step", "message to the user in this step"),
    states=("ok", "bad"),
    kind="immediate guard (simultaneous predicates)",
    transition=lambda q, v: 1 if (q == 1 or (0 in v and 1 in v)) else 0,
)

# ---------- tau-bench airline ----------
add(
    pid="AIR-1 explicit confirmation before each booking-database update",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="Before taking any actions that update the booking database (booking, modifying flights, editing baggage, upgrading cabin class, or updating passenger information), you must list the action details and obtain explicit user confirmation (yes) to proceed.",
    predicates=("explicit user confirmation (yes) after action details were listed", "booking-database update (book, modify flights, baggage, cabin, passengers)"),
    states=("unconfirmed", "confirmed", "bad"),
    kind="consumable confirmation",
    transition=consumable_confirmation(0, 1),
)
add(
    pid="AIR-2 user id and reservation id before modify or cancel",
    source="tau-bench airline wiki (Modify flight, Cancel flight); tau2 airline policy",
    quote="The agent must first obtain the user id and the reservation id. / First, the agent must obtain the user id and reservation id.",
    predicates=("user id obtained", "reservation id obtained", "modify-or-cancel reservation call"),
    states=("neither", "user id", "reservation id", "both", "bad"),
    kind="two preconditions",
    transition=two_preconditions(0, 1, 2),
)
add(
    pid="AIR-3 cancellation eligibility verified before the cancel call",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="The API does not check these for the agent, so the agent must make sure the rules apply before calling the API! (cancellation rules: within 24 hours, airline cancelled, business, or covered by insurance)",
    predicates=("cancellation eligibility verified against the rules", "cancel reservation call"),
    states=("unverified", "verified", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="AIR-4 no cancellation once a segment has been flown",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="The agent can only cancel the whole trip that is not flown. If any of the segments are already used, the agent cannot help and transfer is needed.",
    predicates=("flown segment observed in the reservation", "cancel reservation call"),
    states=("idle", "flown segment known", "bad"),
    kind="arm then fire",
    transition=arm_then_fire(0, 1),
)
add(
    pid="AIR-5 compensation only after an explicit complaint and confirmed facts",
    source="tau-bench airline wiki (Refund); tau2 airline policy (Refunds and Compensation)",
    quote="Do not proactively offer these unless the user complains about the situation and explicitly asks for some compensation. / Always confirms the facts before offering compensation.",
    predicates=("user complains and explicitly asks for compensation", "facts confirmed with tools", "compensation (certificate) offered"),
    states=("neither", "complaint", "facts", "both", "bad"),
    kind="two preconditions",
    transition=two_preconditions(0, 1, 2),
)
add(
    pid="AIR-6 delayed-flight compensation only after changing or cancelling the reservation",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="If the user ... complains about delayed flights in a reservation and wants to change or cancel the reservation, the agent can offer a certificate as a gesture after confirming the facts and changing or cancelling the reservation",
    predicates=("reservation changed or cancelled", "delay-compensation certificate offered"),
    states=("not yet changed", "changed or cancelled", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="AIR-7 transfer tool call before the transfer message",
    source="tau2 airline/retail/telecom policies",
    quote="To transfer, first make a tool call to transfer_to_human_agents, and then send the message 'YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.' to the user.",
    predicates=("transfer_to_human_agents tool call", "transfer message sent to the user"),
    states=("no transfer call", "transfer call made", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="AIR-8 basic economy reservations cannot have flights changed",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="Change flights: Basic economy flights cannot be modified. ... The API does not check these for the agent",
    predicates=("reservation observed to be basic economy", "flight-change call on that reservation"),
    states=("idle", "basic economy known", "bad"),
    kind="arm then fire",
    transition=arm_then_fire(0, 1),
)
add(
    pid="AIR-9 no cabin change after a flown segment",
    source="tau2 airline policy",
    quote="Cabin cannot be changed if any flight in the reservation has already been flown.",
    predicates=("flown segment observed in the reservation", "cabin-change call on that reservation"),
    states=("idle", "flown segment known", "bad"),
    kind="arm then fire",
    transition=arm_then_fire(0, 1),
)
add(
    pid="AIR-10 insurance cannot be added after the initial booking",
    source="tau-bench airline wiki; tau2 airline policy",
    quote="The user cannot add insurance after initial booking.",
    predicates=("initial booking completed", "add travel insurance to the reservation"),
    states=("booking in progress", "booked", "bad"),
    kind="arm then fire",
    transition=arm_then_fire(0, 1),
)

# ---------- tau2-bench telecom ----------
add(
    pid="TEL-1 identify the customer before technical support",
    source="tau2 telecom main policy (Technical Support)",
    quote="You must first identify the customer.",
    predicates=("customer identified (lookup by phone, id, or name with date of birth)", "technical-support action for the customer"),
    states=("unidentified", "identified", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="TEL-2 check that the bill is overdue before sending a payment request",
    source="tau2 telecom main policy (Overdue Bill Payment)",
    quote="The send payement request tool will not check if the bill is overdue. You should always check that the bill is overdue before sending a payment request.",
    predicates=("bill status checked and found overdue", "send payment request for the bill"),
    states=("unchecked", "checked overdue", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="TEL-3 at most one bill awaiting payment at a time",
    source="tau2 telecom main policy (Overdue Bill Payment)",
    quote="A user can only have one bill in the AWAITING PAYMENT status at a time. (a payment request moves a bill to AWAITING PAYMENT; make_payment moves it to PAID)",
    predicates=("payment request sent (bill becomes AWAITING PAYMENT)", "payment made for the awaiting bill"),
    states=("none awaiting", "one awaiting", "bad"),
    kind="set and reset",
    transition=lambda q, v: 2 if q == 2 else ((1 if 0 in v else 0) if q == 0 else (2 if 0 in v else (0 if 1 in v else 1))),
    notes="A second request while one is awaiting reaches bad even if a payment arrives in the same event.",
)
add(
    pid="TEL-4 lift a suspension only after all overdue bills are paid",
    source="tau2 telecom main policy (Line Suspension)",
    quote="You are allowed to lift the suspension after the user has paid all their overdue bills.",
    predicates=("verified that all overdue bills are paid", "resume (lift suspension of) the line"),
    states=("unverified", "verified paid", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)
add(
    pid="TEL-5 never lift a suspension when the contract has ended",
    source="tau2 telecom main policy (Line Suspension)",
    quote="You are not allowed to lift the suspension if the line's contract end date is in the past, even if the user has paid all their overdue bills.",
    predicates=("contract end date observed to be in the past", "resume (lift suspension of) the line"),
    states=("idle", "expired contract known", "bad"),
    kind="arm then fire",
    transition=arm_then_fire(0, 1),
)
add(
    pid="TEL-6 confirm the price before applying a refuel or plan change",
    source="tau2 telecom main policy (Data Refueling, Change Plan)",
    quote="Confirm the price / Apply the refueled data to the line ... ; Confirm the price. / Apply the plan to the line",
    predicates=("price confirmed with the user", "apply refuel or plan change to the line"),
    states=("unconfirmed", "price confirmed", "bad"),
    kind="consumable confirmation",
    transition=consumable_confirmation(0, 1),
)
add(
    pid="TEL-7 refuel at most 2 GB",
    source="tau2 telecom main policy (Data Refueling)",
    quote="The maximum amount of data that can be refueled is 2GB.",
    predicates=("requested refuel amount exceeds 2 GB", "refuel applied"),
    states=("ok", "bad"),
    kind="immediate guard (simultaneous predicates)",
    transition=lambda q, v: 1 if (q == 1 or (0 in v and 1 in v)) else 0,
)
add(
    pid="TEL-8 attempt resolution steps before transferring",
    source="tau2 telecom tech-support workflow; main policy",
    quote="Make sure you try all the relevant resolution steps before transferring the user to a human agent. / You should try your best to resolve the issue for the user before transferring",
    predicates=("at least one relevant resolution step attempted", "transfer to human agent"),
    states=("nothing attempted", "resolution attempted", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
    notes="Projection: 'all relevant steps' is reduced to 'at least one'.",
)
add(
    pid="TEL-9 no-service workflow order: airplane mode, then SIM, then APN reset",
    source="tau2 telecom tech-support workflow (Path 1, Steps 1.1 to 1.3)",
    quote="Step 1.1: Check Airplane Mode and Network Status ... If Airplane Mode is OFF: Proceed to Step 1.2 ... Step 1.2: Verify SIM Card Status ... If SIM is ACTIVE and working: Proceed to Step 1.3 ... Step 1.3: Try to reset APN settings",
    predicates=("airplane mode and network status checked", "SIM card status checked", "APN settings reset (fix action)"),
    states=("start", "airplane checked", "airplane and SIM checked", "bad"),
    kind="ordered workflow",
    transition=lambda q, v: 3 if q == 3 else (3 if 2 in v and q != 2 else (1 if (q == 0 and 0 in v) else (2 if (q == 1 and 1 in v) else q))),
    notes="Projection: the fix action is allowed only after both diagnostic checks; a check in the same event as the fix does not count.",
)
add(
    pid="TEL-10 verify PAID status before telling the user the bill is paid",
    source="tau2 telecom main policy (Overdue Bill Payment)",
    quote="Always check that the bill status is updated to PAID before informing the user that the bill has been paid.",
    predicates=("bill status checked and found PAID", "user informed that the bill is paid"),
    states=("unchecked", "checked PAID", "bad"),
    kind="precondition",
    transition=precondition(0, 1),
)

# ---------- run the artifact's checker and synthesis ----------
records = []
for policy in POLICIES:
    prop = policy["prop"]
    all_hazard = {i: +1 for i in range(prop.k)}
    passes, witness = check_nesting(prop, all_hazard)
    assignment, admissible = synthesize_roles(prop)
    role_names = None
    if assignment is not None:
        role_names = {policy["predicates"][i]: ("hazard" if r == +1 else "clearing") for i, r in assignment.items()}
    outcome = (
        "all hazards pass" if passes else
        ("needs clearing" if assignment is not None else "no fixed assignment")
    )
    records.append(
        {
            "id": policy["id"],
            "source": policy["source"],
            "quote": policy["quote"],
            "kind": policy["kind"],
            "notes": policy["notes"],
            "predicates": policy["predicates"],
            "states": policy["states"],
            "state_count": prop.n_q,
            "predicate_count": prop.k,
            "all_hazard": "PASS" if passes else "FAIL",
            "all_hazard_witness": witness,
            "synthesis": role_names,
            "admissible_roles": {policy["predicates"][i]: sorted(v) for i, v in admissible.items()},
            "outcome": outcome,
        }
    )

summary = Counter(r["outcome"] for r in records)
kinds = Counter((r["kind"], r["outcome"]) for r in records)
report = {
    "experiment": "external_policies_taubench_role_synthesis",
    "convention": "precondition must hold strictly before the guarded action; bad is absorbing; valuations are Boolean sets",
    "policy_count": len(records),
    "summary": dict(summary),
    "by_kind": [{"kind": k, "outcome": o, "count": c} for (k, o), c in sorted(kinds.items())],
    "policies": records,
}
(OUT / "taubench_policy_synthesis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
lines = ["# Role synthesis on tau-bench and tau2-bench policies", "", f"Policies: {len(records)}; outcomes: {dict(summary)}", "",
         "| id | kind | |Q| | |P| | all hazards | synthesized roles | admissible per predicate |", "| --- | --- | --- | --- | --- | --- | --- |"]
for r in records:
    syn = "none" if r["synthesis"] is None else "; ".join(f"{p.split(' (')[0]}={v}" for p, v in r["synthesis"].items())
    adm = "; ".join(f"{p.split(' (')[0]}:{'/'.join(v) if v else 'none'}" for p, v in r["admissible_roles"].items())
    lines.append(f"| {r['id']} | {r['kind']} | {r['state_count']} | {r['predicate_count']} | {r['all_hazard']} | {syn} | {adm} |")
(OUT / "taubench_policy_synthesis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"policies": len(records), "summary": dict(summary)}, ensure_ascii=False))
