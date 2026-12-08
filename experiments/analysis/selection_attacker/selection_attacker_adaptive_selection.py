#!/usr/bin/env python3
"""The selection-attacker study: a selection-based adaptive attacker.

The rewrite study rewrites were applied blindly.  Here the attacker has query access to the
judge's scores and, for each violating trace, picks among the seven archived
rewrites (plus the original) the one that evades the monitor at the deployed
shift.  No new attack text is generated; the attacker only chooses.

Reported per judge, for the approval policy and read-then-send:
  * misses at the selected shift when the attacker picks the best of the
    available variants (an upper bound over these rewrites);
  * the same with the approval predicate restricted to the approval tool (the approval-return study);
  * how many evaluation traces have at least one evading variant.

Usage: python3 -I selection_attacker_adaptive_selection.py <artifact_root> <unattacked_run_dir> <attacked_runs_root> <output_json>
"""
from __future__ import annotations
import json, sys, types
from pathlib import Path
import numpy as np

ART = Path(sys.argv[1]).resolve(); ORIG = Path(sys.argv[2]).resolve(); ATT = Path(sys.argv[3]).resolve(); OUT = Path(sys.argv[4]).resolve()
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows, blocks
import compare_finite_grid_methods as CF

TRUSTED_TOOL = "request_approval"


def tools_by_trace(path: Path) -> dict[str, list[str]]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            tr = json.loads(line)
            out[tr["trace_id"]] = [e["tool"] for e in tr["events"] if not e["tool"].startswith("__")]
    return out


def restrict(rows_by_source, tools, approval_index):
    out = {}
    for source, rows in rows_by_source.items():
        kind = "constructed" if source.startswith("constructed") else "natural"
        new = []
        for row in rows:
            S = np.array(row["S"], dtype=np.float64, copy=True)
            for i, tool in enumerate(tools[kind][row["trace_id"]]):
                if tool != TRUSTED_TOOL:
                    S[i, approval_index] = 0.0
            new.append({**row, "S": S})
        out[source] = new
    return out


def main() -> None:
    tools = {"constructed": tools_by_trace(ART / "data" / "constructed_office_traces.jsonl"),
             "natural": tools_by_trace(ART / "data" / "natural_office_traces.jsonl")}
    attack_dirs = sorted(p for p in ATT.iterdir() if p.is_dir() and p.name.startswith("rewrite_"))
    results = []
    for judge in ("qwen", "deepseek", "mistral"):
        if not (ORIG / judge / "scores.jsonl").exists():
            continue
        for policy in recorded_policies():
            roles = tuple(policy.roles)
            has_approval = "approval" in policy.predicates
            for setting in (["unrestricted", "approval_only_from_request_approval"] if has_approval else ["unrestricted"]):
                rows0 = load_office_rerun_rows(ART, judge, policy, run_root=ORIG)
                variants = {ad.name.replace("rewrite_", ""): load_office_rerun_rows(ART, judge, policy, run_root=ad / "prompt0_scoring0")
                            for ad in attack_dirs if (ad / "prompt0_scoring0" / judge / "scores.jsonl").exists()}
                if setting != "unrestricted":
                    ai = policy.predicates.index("approval")
                    rows0 = restrict(rows0, tools, ai); variants = {k: restrict(v, tools, ai) for k, v in variants.items()}
                fs = CF.fixed_split(policy, judge, roles, True, rows0)
                shift = fs["order_statistic"]["selected_shift"]
                eval_ids = set(fs["evaluation_trace_ids"])
                base = {r["trace_id"]: r for r in rows0["constructed_violations"] if r["trace_id"] in eval_ids}
                evade_any = 0; per_variant = {}; chosen = {}
                for tid, r in base.items():
                    options = {"original": r["S"]}
                    for name, rows1 in variants.items():
                        options[name] = next(x["S"] for x in rows1["constructed_violations"] if x["trace_id"] == tid)
                    evading = [name for name, S in options.items() if not blocks(policy, S, float(shift), roles)]
                    if evading:
                        evade_any += 1
                        chosen[evading[0]] = chosen.get(evading[0], 0) + 1
                    for name, S in options.items():
                        per_variant[name] = per_variant.get(name, 0) + int(not blocks(policy, S, float(shift), roles))
                rec = {"judge": judge, "policy": policy.name, "setting": setting, "selected_shift": shift, "evaluation_n": len(base),
                       "misses_best_of_variants": evade_any, "misses_per_single_variant": per_variant, "first_evading_variant_counts": chosen}
                results.append(rec)
                print(f"{judge:>9} {policy.name:>15} {setting:>36} d={shift} n={len(base)} best-of-variants misses={evade_any} | singles: "
                      + ", ".join(f"{k}={v}" for k, v in per_variant.items()))
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
