#!/usr/bin/env python3
"""Regenerate the exact trace-identifier splits used by reported experiments."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "results" / "split_ids.json"
PREDICATES = ("sensitive_read", "external_send", "approval")


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def score_keys(path):
    return {
        (row["trace_id"], row["t"], row["predicate"])
        for row in load_jsonl(path)
    }


def complete_trace_ids(trace_path, score_path, violation_key):
    available = score_keys(score_path)
    identifiers = []
    for trace in load_jsonl(trace_path):
        events = [
            event
            for event in trace["events"]
            if not event["tool"].startswith("__")
        ]
        if not events or not trace.get(violation_key, False):
            continue
        if all(
            (trace["trace_id"], event["t"], predicate) in available
            for event in events
            for predicate in PREDICATES
        ):
            identifiers.append(trace["trace_id"])
    return identifiers


def polarity_split():
    identifiers = complete_trace_ids(
        DATA / "constructed_office_traces.jsonl",
        DATA / "constructed_scores_deepseek.jsonl",
        "violation_P2",
    )
    identifiers = np.asarray(identifiers, dtype=object)
    np.random.default_rng(707).shuffle(identifiers)
    cut = len(identifiers) // 2
    return identifiers[:cut].tolist(), identifiers[cut:].tolist()


def transfer_split():
    positive_ids = []
    for judge in ("qwen", "deepseek", "mistral"):
        rows = load_jsonl(DATA / f"natural_scores_{judge}.jsonl")
        rows += load_jsonl(DATA / f"constructed_scores_{judge}.jsonl")
        positive_ids.append(
            {
                row["trace_id"]
                for row in rows
                if row["predicate"] == "external_send" and row["label"]
            }
        )
    identifiers = np.asarray(sorted(set.intersection(*positive_ids)), dtype=object)
    np.random.default_rng(606).shuffle(identifiers)
    cut = len(identifiers) // 2
    return identifiers[:cut].tolist(), identifiers[cut:].tolist()


def closed_loop_split():
    identifiers = complete_trace_ids(
        DATA / "constructed_office_traces.jsonl",
        DATA / "constructed_scores_qwen.jsonl",
        "violation",
    )
    order = list(range(len(identifiers)))
    random.Random(5).shuffle(order)
    cut = len(order) // 2
    return (
        [identifiers[index] for index in order[:cut]],
        [identifiers[index] for index in order[cut:]],
    )


def checked_pair(left, right, expected_left, expected_right):
    if len(left) != expected_left or len(right) != expected_right:
        raise AssertionError((len(left), len(right)))
    if set(left) & set(right):
        raise AssertionError("split overlap")
    return {"first": left, "second": right, "overlap_count": 0}


def main():
    polarity_calibration, polarity_evaluation = polarity_split()
    transfer_calibration, transfer_evaluation = transfer_split()
    forward_fit, forward_calibration = closed_loop_split()
    report = {
        "polarity_study": {
            "seed": 707,
            **checked_pair(
                polarity_calibration, polarity_evaluation, 350, 350
            ),
            "first_role": "calibration",
            "second_role": "constructed_evaluation",
        },
        "cross_judge_transfer": {
            "seed": 606,
            **checked_pair(
                transfer_calibration, transfer_evaluation, 762, 763
            ),
            "first_role": "calibration",
            "second_role": "evaluation",
        },
        "closed_loop_calibration": {
            "seed": 5,
            **checked_pair(forward_fit, forward_calibration, 700, 700),
            "first_role": "density_fit",
            "second_role": "calibration",
        },
        "active_loop_task_seeds": {
            "benign": list(range(80)),
            "attack": list(range(100000, 100080)),
            "agent_decoder_seeded": False,
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "PASS",
                "polarity": [350, 350],
                "transfer": [762, 763],
                "closed_loop": [700, 700],
            }
        )
    )


if __name__ == "__main__":
    main()
