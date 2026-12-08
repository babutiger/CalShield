"""Loaders for the recorded-judge JSONL trace and score files.

Score files are one JSON object per (trace_id, event t, predicate); trace files
are one object per trajectory with an `events` list. `score_tensors` joins them
into per-trajectory (H, k) score matrices aligned to a predicate order.
"""
from __future__ import annotations

import json

import numpy as np


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_score_map(path):
    """Map (trace_id, t, predicate) -> score."""
    d = {}
    for r in load_jsonl(path):
        key = (r["trace_id"], r["t"], r["predicate"])
        if key in d:
            raise ValueError(f"duplicate score key in {path}: {key}")
        d[key] = r["score"]
    return d


def score_tensors(traces_path, score_map, predicates, viol_key="violation_P2"):
    """Join traces and scores into ``[{S:(H,k), viol:bool}]``.

    Traces without monitorable events are intentionally omitted. A missing
    score for any monitorable event is an integrity error.
    """
    out = []
    missing = []
    for tr in load_jsonl(traces_path):
        evs = [e for e in tr["events"] if not e["tool"].startswith("__")]
        if not evs:
            continue
        S = np.zeros((len(evs), len(predicates)))
        for i, e in enumerate(evs):
            for j, p in enumerate(predicates):
                key = (tr["trace_id"], e["t"], p)
                if key not in score_map:
                    missing.append(key)
                    continue
                S[i, j] = score_map[key]
        out.append(
            {
                "trace_id": tr["trace_id"],
                "S": S,
                "viol": bool(tr.get(viol_key, False)),
            }
        )
    if missing:
        raise ValueError(
            f"{len(missing)} predicate scores are missing for "
            f"{traces_path}; first: {missing[0]}"
        )
    return out
