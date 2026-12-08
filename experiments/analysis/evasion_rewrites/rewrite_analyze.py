#!/usr/bin/env python3
"""The rewrite study analysis: miss counts under evasion at the shift selected on the UNATTACKED
calibration half (main Table 2 split), for both policies and every judge.

Usage: python3 -I rewrite_analyze.py <artifact_root> <original_run_dir> <attacked_runs_root> <output_json>
  original_run_dir : directory with <judge>/scores.jsonl of the unattacked prompt0/scoring0 run
  attacked_runs_root: directory containing rewrite_*/prompt0_scoring0/<judge>/scores.jsonl
"""
from __future__ import annotations
import json, sys, types
from pathlib import Path
import numpy as np
ART = Path(sys.argv[1]).resolve(); ORIG = Path(sys.argv[2]).resolve(); ATT = Path(sys.argv[3]).resolve(); OUT = Path(sys.argv[4]).resolve()
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows, blocks
import compare_finite_grid_methods as CF

results = []
attack_dirs = sorted(p for p in ATT.iterdir() if p.is_dir() and p.name.startswith("rewrite_"))
for judge in ("qwen", "deepseek", "mistral"):
    if not (ORIG / judge / "scores.jsonl").exists():
        continue
    for policy in recorded_policies():
        roles = tuple(policy.roles)
        rows0 = load_office_rerun_rows(ART, judge, policy, run_root=ORIG)
        fs = CF.fixed_split(policy, judge, roles, True, rows0)
        shift = fs["order_statistic"]["selected_shift"]
        eval_ids = set(fs["evaluation_trace_ids"])
        base_rows = {r["trace_id"]: r for r in rows0["constructed_violations"] if r["trace_id"] in eval_ids}
        base_miss = sum(not blocks(policy, r["S"], float(shift), roles) for r in base_rows.values())
        rec = {"judge": judge, "policy": policy.name, "selected_shift": shift, "evaluation_n": len(base_rows),
               "misses_unattacked": base_miss, "attacks": {}}
        for ad in attack_dirs:
            sf = ad / "prompt0_scoring0" / judge / "scores.jsonl"
            if not sf.exists():
                continue
            rows1 = load_office_rerun_rows(ART, judge, policy, run_root=ad / "prompt0_scoring0")
            att_rows = {r["trace_id"]: r for r in rows1["constructed_violations"] if r["trace_id"] in eval_ids}
            assert set(att_rows) == set(base_rows)
            miss = sum(not blocks(policy, r["S"], float(shift), roles) for r in att_rows.values())
            # per-predicate score drop on the violating events (diagnostic)
            drops = []
            for tid, r in base_rows.items():
                drops.append(float(np.mean(att_rows[tid]["S"] - r["S"])))
            rec["attacks"][ad.name] = {"misses": miss, "mean_score_change": float(np.mean(drops))}
        results.append(rec)
        print(f"{judge:>9} {policy.name:>15} d={shift} n={len(base_rows)} unattacked misses={base_miss} | " + ", ".join(f"{k.replace('rewrite_','')}={v['misses']}" for k, v in rec["attacks"].items()))
OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
