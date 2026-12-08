#!/usr/bin/env python3
"""Compare prompt0/scoring0 re-scores with the artifact's archived scores (same keys)."""
import json, sys
from pathlib import Path
new = {}
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    r = json.loads(line); new[(r["trace_id"], r["t"], r["predicate"])] = r["score"]
old = {}
for line in Path(sys.argv[2]).read_text(encoding="utf-8").splitlines():
    r = json.loads(line); k = (r["trace_id"], r["t"], r["predicate"])
    if k in new: old[k] = r["score"]
assert set(old) == set(new), (len(old), len(new))
import numpy as np
a = np.array([new[k] for k in old]); b = np.array([old[k] for k in old]); d = np.abs(a - b)
dec = np.mean((a >= 0.5) != (b >= 0.5))
print(json.dumps({"n": len(old), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                  "frac_abs_diff_gt_0.01": float(np.mean(d > 0.01)), "frac_abs_diff_gt_0.05": float(np.mean(d > 0.05)),
                  "decision_disagreement_at_0.5": float(dec), "corr": float(np.corrcoef(a, b)[0, 1])}, indent=2))
