#!/usr/bin/env python3
"""Construct and replay a numeric two-shift reversal for every failed role assignment."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "structural_verification.json"
OUTPUT = ROOT / "results" / "score_reversal_verification.json"
THETA = 0.5
LOWER_SHIFT = 0.1
UPPER_SHIFT = 0.2


def transition(policy, state, valuation):
    key = ",".join(str(index) for index in sorted(valuation)) or "empty"
    return int(policy["transition_table"][str(state)][key])


def run_word(policy, word):
    state = int(policy["initial_state"])
    reached_bad = state == int(policy["bad_state"])
    for valuation in word:
        state = transition(policy, state, valuation)
        reached_bad = reached_bad or state == int(policy["bad_state"])
    return state, reached_bad


def threshold(scores, roles, shift):
    valuation = []
    for index, score in enumerate(scores):
        role = roles[index]
        if role == "hazard" and score >= THETA - shift:
            valuation.append(index)
        elif role == "clearing" and score > THETA + shift:
            valuation.append(index)
    return valuation


def stable_scores(valuation, predicate_count):
    active = set(valuation)
    return [0.9 if index in active else 0.1 for index in range(predicate_count)]


def pivot_scores(left, right, roles, predicate_count):
    changed = set(left) ^ set(right)
    if len(changed) != 1:
        raise AssertionError("a cover must change exactly one predicate")
    pivot = next(iter(changed))
    scores = stable_scores(left, predicate_count)
    if roles[pivot] == "hazard":
        if pivot in left or pivot not in right:
            raise AssertionError("a hazard cover must add its pivot")
        scores[pivot] = 0.35
    else:
        if pivot not in left or pivot in right:
            raise AssertionError("a clearing cover must remove its pivot")
        scores[pivot] = 0.65
    return scores


def replay(policy, assignment):
    witness = assignment["witness"]
    predicate_names = policy["predicate_names"]
    predicate_count = len(predicate_names)
    roles = [assignment["roles"][name] for name in predicate_names]
    prefix = witness["prefix"]
    left, right = witness["cover"]
    suffix = witness["u"]

    score_trace = [
        *[stable_scores(valuation, predicate_count) for valuation in prefix],
        pivot_scores(left, right, roles, predicate_count),
        *[stable_scores(valuation, predicate_count) for valuation in suffix],
    ]
    lower_word = [
        threshold(scores, roles, LOWER_SHIFT) for scores in score_trace
    ]
    upper_word = [
        threshold(scores, roles, UPPER_SHIFT) for scores in score_trace
    ]
    expected_lower = [*prefix, left, *suffix]
    expected_upper = [*prefix, right, *suffix]
    lower_final, lower_blocks = run_word(policy, lower_word)
    upper_final, upper_blocks = run_word(policy, upper_word)
    checks = {
        "lower_word_matches_witness": lower_word == expected_lower,
        "upper_word_matches_witness": upper_word == expected_upper,
        "lower_shift_blocks": lower_blocks,
        "upper_shift_allows": not upper_blocks,
    }
    if not all(checks.values()):
        raise AssertionError(
            {
                "policy": policy["name"],
                "roles": assignment["roles"],
                "checks": checks,
            }
        )
    return {
        "policy": policy["name"],
        "roles": assignment["roles"],
        "theta": THETA,
        "lower_shift": LOWER_SHIFT,
        "upper_shift": UPPER_SHIFT,
        "score_trace": score_trace,
        "lower_valuation_word": lower_word,
        "upper_valuation_word": upper_word,
        "lower_final_state": lower_final,
        "upper_final_state": upper_final,
        "checks": checks,
    }


def main():
    structural = json.loads(INPUT.read_text())
    replays = []
    for policy in structural["policies"]:
        for assignment in policy["assignments"]:
            if not assignment["passes"]:
                replays.append(replay(policy, assignment))

    expected = int(structural["failed_assignments_with_verified_witnesses"])
    if len(replays) != expected or expected != 52:
        raise AssertionError((len(replays), expected))
    report = {
        "status": "PASS",
        "failed_assignments": expected,
        "numeric_reversals_verified": len(replays),
        "common_parameters": {
            "theta": THETA,
            "lower_shift": LOWER_SHIFT,
            "upper_shift": UPPER_SHIFT,
        },
        "replays": replays,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "failed_assignments": expected,
                "numeric_reversals_verified": len(replays),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
