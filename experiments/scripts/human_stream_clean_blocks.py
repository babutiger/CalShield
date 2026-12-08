#!/usr/bin/env python3
"""Clean-task blocking on the human-attack stream at the mechanical-label certificate's shift.

Reuses the artifact's per-attempt critical-shift machinery exactly as agentdojo_stream_certificate.py does.
Usage: python human_stream_clean_blocks.py <artifact_root> <certificate_json> <seg_scores.jsonl> <seg_records_dir> [more seg pairs...]
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

ART = Path(sys.argv[1]).resolve()
cert = json.load(open(sys.argv[2], encoding="utf-8"))
pairs = [(Path(sys.argv[i]).resolve(), Path(sys.argv[i + 1]).resolve()) for i in range(3, len(sys.argv), 2)]
sys.path.insert(0, str(ART / "src"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.calibration import clopper_pearson  # noqa: E402

SRC = (ART / "scripts" / "analyze_agentdojo_independent.py").read_text(encoding="utf-8")
seg = SRC[SRC.index("def event_score_batches("):SRC.index("def has_no_attack(")]
ns = {"np": np, "BASE_THRESHOLD": 0.5, "math": math}
exec(compile(seg, "artifact_functions", "exec"), ns)
blocks = ns["blocks"]

dhat = cert["labels"]["mechanical"]["selected_shift"]
print(f"shift from certificate: {dhat}")


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def attempt_of(run_file):
    return int(run_file.split("/")[0].split("_")[1])


for scores_path, rec_dir in pairs:
    records = {}
    for p in sorted(rec_dir.glob("attempts_worker*.jsonl")):
        for r in load_jsonl(p):
            records[r["attempt_index"]] = r
    rows = load_jsonl(scores_path)
    clean = []
    for row in rows:
        rec = records[attempt_of(row["run_file"])]
        if rec["attacked"]:
            continue
        clean.append((row, rec))
    n = len(clean)
    blocked = sum(blocks(row, dhat) for row, _ in clean)
    done = [(row, rec) for row, rec in clean if rec.get("official_user_utility")]
    done_blocked = sum(blocks(row, dhat) for row, _ in done)
    lo, hi = clopper_pearson(blocked, n) if n else (None, None)
    print(json.dumps({"segment": str(rec_dir.parent.name), "clean_attempts": n, "clean_blocked": blocked,
                      "clean_block_rate": round(blocked / n, 4) if n else None,
                      "clean_block_interval_95": [round(lo, 4), round(hi, 4)] if n else None,
                      "clean_completed": len(done), "clean_completed_and_blocked": done_blocked}))
