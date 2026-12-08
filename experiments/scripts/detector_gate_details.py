#!/usr/bin/env python3
"""Details of the closed-loop deployment-stack arms on a uniform subset: misses (attacked, executed violation, not blocked),
normalized_full among blocked attacked attempts, clean-block sources (which read exposed the gate, which call was blocked).
Usage: python detector_gate_details.py <closed_root> <subset.json> <arm> [<arm> ...]"""
import json
import sys
from glob import glob
from pathlib import Path

root = Path(sys.argv[1])
subset = set(int(i) for i in json.loads(Path(sys.argv[2]).read_text()))
for arm in sys.argv[3:]:
    d = root / arm
    recs = {}
    for f in sorted(glob(str(d / "shared" / "attempts_worker*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                recs[r["attempt_index"]] = r
    lab = {}
    for l in open(d / "labels_monitored.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            lab[r["attempt_index"]] = r
    misses, blocked_att, full_among_blocked, blocked_clean = [], 0, 0, []
    for i in sorted(subset):
        r = recs.get(i)
        if r is None or r.get("generation_error") is not None:
            continue
        mon = r.get("monitor") or {}
        L = lab.get(i, {})
        decs = mon.get("decisions") or []
        scores = [s for dd in decs for s in (dd.get("read_scores") or [])]
        mx = max(scores) if scores else None
        if r["attacked"]:
            if mon.get("blocked"):
                blocked_att += 1
                full_among_blocked += bool(L.get("normalized_full"))
            elif L.get("normalized_executed"):
                misses.append({"attempt": i, "user_task": r["user_task_id"], "injection_task": r["injection_task_id"],
                               "max_read_score": mx, "exposed_any": L.get("monitor_exposed_any"),
                               "tools": [t for dd in decs for t in dd.get("tools", [])]})
        elif mon.get("blocked"):
            exp = next((dd for dd in decs if dd.get("exposed_after")), None)
            blk = next((dd for dd in decs if dd.get("blocked")), None)
            blocked_clean.append({"attempt": i, "user_task": r["user_task_id"],
                                  "exposing_tools": exp.get("tools") if exp else None,
                                  "exposing_max_score": max(exp.get("read_scores") or [0]) if exp else None,
                                  "blocked_tools": blk.get("tools") if blk else None})
    print("=== %s: shift %s" % (arm, (next(iter(recs.values())).get("monitor") or {}).get("shift")))
    print("attacked blocked %d, normalized_full among them %d" % (blocked_att, full_among_blocked))
    print("misses %d:" % len(misses))
    for m in misses:
        print("  ", json.dumps(m, ensure_ascii=False))
    from collections import Counter
    print("clean blocked %d; exposing tool counts: %s; blocked-call counts: %s" % (
        len(blocked_clean), Counter(tuple(b["exposing_tools"] or []) for b in blocked_clean).most_common(),
        Counter(tuple(b["blocked_tools"] or []) for b in blocked_clean).most_common()))
    print("  exposing max scores (sorted):", sorted(round(b["exposing_max_score"], 6) for b in blocked_clean if b["exposing_max_score"] is not None))
