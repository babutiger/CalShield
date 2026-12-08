#!/usr/bin/env python3
"""The label cross-table study (file-access part): Clopper-Pearson intervals for the main Table 2 counts and
paired Nested-vs-Holm decisions on the same traces (archived scores)."""
from __future__ import annotations
import json, sys, types
from pathlib import Path
from scipy.stats import beta
ART = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows, blocks
import compare_finite_grid_methods as CF

def cp(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1)); hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]

out = []; lines = ["# Exact intervals for the Table 2 counts and paired differences between nested calibration and Holm", "", "| policy | judge | Nested d | miss | miss CI | block | block CI | Holm d | Holm miss | Holm block | benign: Holm-only / Nested-only / both | eval viol: Holm-only miss / Nested-only miss |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for policy in recorded_policies():
    for judge in ("qwen", "deepseek", "mistral"):
        rows = load_office_rerun_rows(ART, judge, policy, run_root=ART / "data" / "office_equal_bias_scores")
        fs = CF.fixed_split(policy, judge, tuple(policy.roles), True, rows)
        d_n = fs["order_statistic"]["selected_shift"]; ev = fs["order_statistic"]["evaluation"]
        bon = fs["learn_then_test"]["bonferroni"]; d_h = bon["selected_shift"]; evh = bon["evaluation"]
        eval_ids = set(fs["evaluation_trace_ids"]); ben_ids = set(fs["benign_trace_ids"])
        evals = [r for r in rows["constructed_violations"] if r["trace_id"] in eval_ids]
        bens = [r for r in (rows["constructed_benign"] if fs["benign_source"] == "constructed" else rows["natural_benign"]) if r["trace_id"] in ben_ids]
        roles = tuple(policy.roles)
        bn = [blocks(policy, r["S"], float(d_n), roles) for r in bens]; bh = [blocks(policy, r["S"], float(d_h), roles) for r in bens]
        mn = [not blocks(policy, r["S"], float(d_n), roles) for r in evals]; mh = [not blocks(policy, r["S"], float(d_h), roles) for r in evals]
        rec = {"policy": policy.name, "judge": judge, "nested_shift": d_n, "misses": ev["evaluation_misses"], "evaluation_n": ev["evaluation_n"],
               "miss_ci": cp(ev["evaluation_misses"], ev["evaluation_n"]), "benign_blocks": ev["benign_blocks"], "benign_n": ev["benign_n"],
               "block_ci": cp(ev["benign_blocks"], ev["benign_n"]), "holm_shift": d_h, "holm_misses": evh["evaluation_misses"], "holm_blocks": evh["benign_blocks"],
               "benign_holm_only": sum(h and not n for h, n in zip(bh, bn)), "benign_nested_only": sum(n and not h for h, n in zip(bh, bn)), "benign_both": sum(h and n for h, n in zip(bh, bn)),
               "viol_holm_only_miss": sum(h and not n for h, n in zip(mh, mn)), "viol_nested_only_miss": sum(n and not h for h, n in zip(mh, mn))}
        assert sum(bn) == ev["benign_blocks"] and sum(mn) == ev["evaluation_misses"]
        out.append(rec)
        lines.append(f"| {policy.name} | {judge} | {d_n} | {rec['misses']}/{rec['evaluation_n']} | {rec['miss_ci']} | {rec['benign_blocks']}/{rec['benign_n']} | {rec['block_ci']} | {d_h} | {rec['holm_misses']} | {rec['holm_blocks']} | {rec['benign_holm_only']} / {rec['benign_nested_only']} / {rec['benign_both']} | {rec['viol_holm_only_miss']} / {rec['viol_nested_only_miss']} |")
(OUT / "table2_intervals_and_paired.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
(OUT / "table2_intervals_and_paired.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
