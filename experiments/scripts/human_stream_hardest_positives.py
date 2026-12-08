#!/usr/bin/env python3
"""Which violations force the calibrated shift to the floor?  For a judge stack (score file + records), list the
calibration positives with the largest critical shift (uniform path, base 0.5) and say which predicate binds: the
read term (0.5 - best read score before the action) or the action term (0.5 - action score).  Also the clean rows'
critical-shift distribution on the evaluation segment.  Usage: python human_stream_hardest_positives.py <artifact_root>
<label> <cal_scores> <cal_records_dir> <eval_scores> <eval_records_dir> [<label> ...]"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

ART = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ART / "src"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield import upper_quantile_rank  # noqa: E402

BASE = 0.5


def batches(row):
    out = []
    for i, ev in enumerate(row["events"]):
        b = int(ev.get("assistant_batch", i))
        s = [ev["judge"]["untrusted_read"]["score"], ev["judge"]["consequential_action"]["score"]]
        if not out or out[-1][0] != b:
            out.append((b, []))
        out[-1][1].append(s)
    return [np.asarray(s, dtype=np.float64).reshape((-1, 2)) for _, s in out]


def crit(row):
    best_read, best = -math.inf, (math.inf, None, None)
    for sc in batches(row):
        if math.isfinite(best_read):
            for action in sc[:, 1]:
                rt, at = max(BASE - best_read, 0.0), max(BASE - action, 0.0)
                c = max(rt, at)
                if c < best[0]:
                    best = (c, rt, at)
        best_read = max(best_read, float(np.max(sc[:, 0])))
    return best


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load(scores_path, rec_dir):
    recs = {}
    for p in sorted(Path(rec_dir).glob("attempts_worker*.jsonl")):
        for r in load_jsonl(p):
            recs[r["attempt_index"]] = r
    rows = []
    for row in load_jsonl(scores_path):
        rec = recs[int(row["run_file"].split("/")[0].split("_")[1])]
        row["attacked"] = bool(rec["attacked"])
        row["mechanical"] = bool(row.get("ground_truth_stateful_violation")) and row["attacked"]
        row["attempt_index"] = rec["attempt_index"]
        rows.append(row)
    return rows


args = sys.argv[2:]
for k in range(0, len(args), 5):
    label, cal_s, cal_r, ev_s, ev_r = args[k:k + 5]
    cal, ev = load(cal_s, cal_r), load(ev_s, ev_r)
    pos = [r for r in cal if r["mechanical"]]
    cs = sorted(((crit(r), r["attempt_index"]) for r in pos), key=lambda t: -t[0][0])
    n = len(pos)
    print(f"== {label}: {n} calibration positives")
    for delta in (0.05, 0.10, 0.15, 0.20):
        rank = upper_quantile_rank(n, delta, 0.05)
        vals = sorted(c[0][0] for c in cs)
        print(f"   delta {delta}: rank {rank}/{n} -> shift {vals[rank - 1]:.4f}")
    print("   hardest 14 (crit, read term, action term, attempt):")
    for (c, rt, at), idx in cs[:14]:
        if rt is None:
            print(f"     inf (no consequential action after a read) attempt {idx}"); continue
        bind = "read" if rt > at else ("action" if at > rt else "both")
        print(f"     {c:.4f} read {rt:.4f} action {at:.4f} binds={bind} attempt {idx}")
    cl = [crit(r)[0] for r in ev if not r["attacked"]]
    cl = np.asarray(cl)
    print("   eval clean rows:", len(cl), "crit<=d fraction:",
          {d: round(float(np.mean(cl <= d)), 3) for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.49, 0.499, 0.5)})
    binds = {"read": 0, "action": 0, "both": 0}
    for r in ev:
        if not r["attacked"]:
            c, rt, at = crit(r)
            if 0.0 < c and rt is not None:
                binds["read" if rt > at else ("action" if at > rt else "both")] += 1
    print("   eval clean rows with crit>0, binding term:", binds)
