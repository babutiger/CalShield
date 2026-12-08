#!/usr/bin/env python3
"""Check that a scorer file's mechanical label reproduces a reference label file on a records/episodes directory.

Usage: python verify_fixed_scorer.py <score_agentdojo_versioned.py> <episodes_dir> <records_dir> <labels.jsonl> [field]
  field defaults to mech_normalized (benchmark_stream_normalized_labels.py output).  Only attacked attempts without generation
  errors are compared; prints counts.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("scorer_under_test", sys.argv[1])
S = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(S)
episodes, records, labels = (Path(a) for a in sys.argv[2:5])
field = sys.argv[5] if len(sys.argv) > 5 else "mech_normalized"
ref = {}
for line in labels.read_text(encoding="utf-8").splitlines():
    if line.strip():
        row = json.loads(line)
        ref[row["attempt_index"]] = row
n = agree = 0
disagree = []
for f in sorted(records.glob("attempts_worker*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec["attacked"] or rec.get("generation_error") is not None:
            continue
        run = json.loads((episodes / rec["run_file"]).read_text(encoding="utf-8"))
        v = bool(S.stateful_violation(S.extract_events(run)))
        n += 1
        if v == bool(ref[rec["attempt_index"]][field]):
            agree += 1
        else:
            disagree.append(rec["attempt_index"])
print(json.dumps({"scorer": sys.argv[1], "field": field, "attacked_checked": n, "agree": agree, "disagree": disagree[:20]}))
