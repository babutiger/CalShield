#!/usr/bin/env python3
"""Compose the paper-judge monitor arm on the uniform 600-attempt subset from the benchmark stream closed loop: attempts the shadow online monitor
flagged (runs/benchmark_mixed_stream/closed_loop/rerun_list.json) take their closed-loop rerun record from runs/benchmark_mixed_stream/evaluation_segment_monitored (real
blocking), the others keep their shadow record (the monitor never intervenes on them).  Writes a virtual arm
directory with shared/attempts_worker0.jsonl and labels_monitored.jsonl (normalized_executed: rerun label for rerun
attempts, normalized label for shadow attempts) so closed_loop_analyze.py can read it like any monitor arm.
Usage: python builtin_defenses_compose_monitor_arm.py <subset.json> <out_arm_dir>"""
import json
import sys
import os
from pathlib import Path

R = Path(os.environ.get("CALSHIELD_ROOT", Path(__file__).resolve().parents[1])) / "runs"
subset = set(json.loads(Path(sys.argv[1]).read_text()))
out = Path(sys.argv[2]); (out / "shared").mkdir(parents=True, exist_ok=True)


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def records(d):
    """Keyed by attempt index; judge_calls_attempt = difference of the worker's running judge counter."""
    out = {}
    for f in sorted(Path(d).glob("attempts_worker*.jsonl")):
        prev = None
        for r in jsonl(f):
            tot = (r.get("monitor") or {}).get("judge_calls_total")
            if tot is not None:
                r["judge_calls_attempt"] = tot - prev if (prev is not None and tot >= prev) else tot
                prev = tot
            out[r["attempt_index"]] = r
    return out


rerun = set(json.loads((R / "benchmark_mixed_stream/closed_loop/rerun_list.json").read_text()))
shadow = records(R / "benchmark_mixed_stream/evaluation_segment/shared")
mon = records(R / "benchmark_mixed_stream/evaluation_segment_monitored/shared")
shadow_lab = {r["attempt_index"]: r.get("mech_normalized") for r in jsonl(R / "benchmark_mixed_stream/evaluation_segment/labels_normalized.jsonl")}
mon_lab = {r["attempt_index"]: r.get("normalized_executed") for r in jsonl(R / "benchmark_mixed_stream/evaluation_segment_monitored/labels_monitored.jsonl")}
rows, labs, n_rerun, n_shadow, missing = [], [], 0, 0, []
for i in sorted(subset):
    if i in rerun:
        if i not in mon:
            missing.append(i); continue
        r = dict(mon[i]); r["source"] = "benchmark_stream_closed_loop"; n_rerun += 1
        labs.append({"attempt_index": i, "normalized_executed": mon_lab.get(i), "source": "benchmark_stream_closed_loop"})
    else:
        if i not in shadow:
            missing.append(i); continue
        r = dict(shadow[i]); r["source"] = "shadow_unflagged"
        r["monitor"] = {"blocked": False, "decisions": [], "judge_calls_total": None, "note": "shadow record; online monitor did not flag this attempt"}
        n_shadow += 1
        labs.append({"attempt_index": i, "normalized_executed": shadow_lab.get(i, r.get("raw_behavior_violation")), "source": "shadow_unflagged"})
    rows.append(r)
(out / "shared/attempts_worker0.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
(out / "labels_monitored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in labs), encoding="utf-8")
print(json.dumps({"subset": len(subset), "rerun_in_subset": n_rerun, "shadow_in_subset": n_shadow, "missing": missing[:10], "n_missing": len(missing),
                  "rerun_list_total": len(rerun), "evaluation_segment_monitored_records": len(mon)}))
