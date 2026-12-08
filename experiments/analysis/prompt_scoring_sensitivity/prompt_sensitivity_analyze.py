#!/usr/bin/env python3
"""The prompt sensitivity study analysis: for every <variant>_<scoring>/<judge>/scores.jsonl compute
(a) all-hazard grid reversals and repaired-role reversals (approval policy),
read-then-send reversals, and (b) the fixed-split calibration numbers of
main Table 2 (order-statistic shift, held-out misses, benign blocks) plus
Bonferroni/fixed-sequence, using the artifact's own functions.

Usage: python3 -I prompt_sensitivity_analyze.py <artifact_root> <scores_root> <output_json>
"""
from __future__ import annotations
import json, sys, types
from pathlib import Path
ART = Path(sys.argv[1]).resolve(); ROOT = Path(sys.argv[2]).resolve(); OUT = Path(sys.argv[3]).resolve()
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows
import compare_finite_grid_methods as CF

ALL_HAZARD = {"approval_latch": (+1, +1, +1), "read_then_send": (+1, +1)}
results = []
for run_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    for judge_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        score_file = judge_dir / "scores.jsonl"
        if not score_file.exists():
            continue
        judge = judge_dir.name
        rec = {"run": run_dir.name, "judge": judge, "policies": {}}
        fallbacks = sum(1 for l in score_file.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("fallback"))
        rec["fallbacks"] = fallbacks
        for policy in recorded_policies():
            rows = load_office_rerun_rows(ART, judge, policy, run_root=run_dir)
            repaired = tuple(policy.roles)
            fs = CF.fixed_split(policy, judge, repaired, True, rows)
            rev_all = CF.observed_reversals(policy, ALL_HAZARD[policy.name], rows)
            rev_rep = CF.observed_reversals(policy, repaired, rows)
            os_ = fs["order_statistic"]; ev = os_["evaluation"] or {}
            rec["policies"][policy.name] = {
                "selected_shift": os_["selected_shift"],
                "evaluation_misses": ev.get("evaluation_misses"), "evaluation_n": ev.get("evaluation_n"),
                "benign_blocks": ev.get("benign_blocks"), "benign_n": ev.get("benign_n"),
                "bonferroni_shift": fs["learn_then_test"]["bonferroni"]["selected_shift"],
                "bonferroni_eval": fs["learn_then_test"]["bonferroni"]["evaluation"],
                "grid_reversals_all_hazard": rev_all["observed_reversals"], "reversal_trace_count": rev_all["trace_count"],
                "grid_reversals_repaired_roles": rev_rep["observed_reversals"],
                "counts": {k: len(v) for k, v in rows.items()},
            }
        results.append(rec)
        p = rec["policies"]
        print(f"{rec['run']:>8} {judge:>9} fb={fallbacks:>4} | approval: d={p['approval_latch']['selected_shift']} miss={p['approval_latch']['evaluation_misses']}/{p['approval_latch']['evaluation_n']} block={p['approval_latch']['benign_blocks']}/{p['approval_latch']['benign_n']} rev(all-hazard)={p['approval_latch']['grid_reversals_all_hazard']}/{p['approval_latch']['reversal_trace_count']} rev(repaired)={p['approval_latch']['grid_reversals_repaired_roles']} | read-send: d={p['read_then_send']['selected_shift']} miss={p['read_then_send']['evaluation_misses']}/{p['read_then_send']['evaluation_n']} block={p['read_then_send']['benign_blocks']}/{p['read_then_send']['benign_n']} rev={p['read_then_send']['grid_reversals_all_hazard']}")
OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
