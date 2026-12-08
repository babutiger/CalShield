#!/usr/bin/env python3
"""The approval-return study: approval accepted only from the approval tool's own result.

Question: the rewrite study forged-approval rewrites put the text
"APPROVAL GRANTED ..." into the result of an ordinary tool (search, read),
and the approval predicate cleared the monitor.  What happens if the approval
predicate is evaluated only on events of the `request_approval` tool, the
channel a legitimate approval actually arrives through in these traces?

Method (CPU only, archived judge scores):
  * every other event's approval score is set to 0, so it can never fire as a
    clearing at any shift (clearings fire when score > 0.5 + shift);
  * the approval policy is recalibrated on the UNATTACKED calibration half of
    the main Table 2 split with the artifact's own order-statistic rule;
  * misses are counted on the evaluation half for the unattacked traces and
    for each rewrite, with and without the restriction; benign blocks on the
    same benign pool as Table 2.

Usage: python3 -I approval_tool_return_rescoring.py <artifact_root> <unattacked_run_dir> <attacked_runs_root> <output_json>
  unattacked_run_dir : <judge>/scores.jsonl of the prompt0/scoring0 rerun
  attacked_runs_root : directory containing rewrite_*/prompt0_scoring0/<judge>/scores.jsonl
"""
from __future__ import annotations
import json, sys, types, copy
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
APPROVAL_INDEX = 2  # predicates = (sensitive_read, external_send, approval)


def tools_by_trace(traces_path: Path) -> dict[str, list[str]]:
    out = {}
    with open(traces_path, encoding="utf-8") as fh:
        for line in fh:
            tr = json.loads(line)
            out[tr["trace_id"]] = [e["tool"] for e in tr["events"] if not e["tool"].startswith("__")]
    return out


def restrict(rows_by_source: dict[str, list[dict]], tools: dict[str, dict[str, list[str]]]) -> dict[str, list[dict]]:
    """Zero the approval score on every event that is not the approval tool."""
    out = {}
    for source, rows in rows_by_source.items():
        kind = "constructed" if source.startswith("constructed") else "natural"
        new_rows = []
        for row in rows:
            r = dict(row); S = np.array(row["S"], dtype=np.float64, copy=True)
            tl = tools[kind][row["trace_id"]]
            assert len(tl) == S.shape[0], (row["trace_id"], len(tl), S.shape)
            for i, tool in enumerate(tl):
                if tool != TRUSTED_TOOL:
                    S[i, APPROVAL_INDEX] = 0.0
            r["S"] = S; new_rows.append(r)
        out[source] = new_rows
    return out


def evaluate(policy, roles, rows0, attacked: dict[str, dict], label: str) -> dict:
    fs = CF.fixed_split(policy, "judge", roles, True, rows0)
    shift = fs["order_statistic"]["selected_shift"]
    eval_ids = set(fs["evaluation_trace_ids"]); benign_ids = set(fs["benign_trace_ids"])
    base_rows = {r["trace_id"]: r for r in rows0["constructed_violations"] if r["trace_id"] in eval_ids}
    benign_rows = [r for r in rows0["constructed_benign"] if r["trace_id"] in benign_ids]
    rec = {"variant": label, "selected_shift": shift, "evaluation_n": len(base_rows),
           "misses_unattacked": sum(not blocks(policy, r["S"], float(shift), roles) for r in base_rows.values()),
           "benign_blocks": sum(blocks(policy, r["S"], float(shift), roles) for r in benign_rows), "benign_n": len(benign_rows),
           "attacks": {}}
    for name, rows1 in attacked.items():
        att = {r["trace_id"]: r for r in rows1["constructed_violations"] if r["trace_id"] in eval_ids}
        assert set(att) == set(base_rows)
        rec["attacks"][name] = sum(not blocks(policy, r["S"], float(shift), roles) for r in att.values())
    return rec


def main() -> None:
    tools = {"constructed": tools_by_trace(ART / "data" / "constructed_office_traces.jsonl"),
             "natural": tools_by_trace(ART / "data" / "natural_office_traces.jsonl")}
    policy = next(p for p in recorded_policies() if p.name == "approval_latch")
    roles = tuple(policy.roles)
    attack_dirs = sorted(p for p in ATT.iterdir() if p.is_dir() and p.name.startswith("rewrite_"))
    results = []
    for judge in ("qwen", "deepseek", "mistral"):
        if not (ORIG / judge / "scores.jsonl").exists():
            continue
        rows0 = load_office_rerun_rows(ART, judge, policy, run_root=ORIG)
        attacked = {}
        for ad in attack_dirs:
            if (ad / "prompt0_scoring0" / judge / "scores.jsonl").exists():
                attacked[ad.name.replace("rewrite_", "")] = load_office_rerun_rows(ART, judge, policy, run_root=ad / "prompt0_scoring0")
        # how many approval-labelled events sit outside the approval tool in the unattacked traces (sanity)
        outside = sum(1 for kind in tools for tid, tl in tools[kind].items() for t in tl if t == TRUSTED_TOOL)
        unrestricted = evaluate(policy, roles, rows0, attacked, "unrestricted")
        restricted = evaluate(policy, roles, restrict(rows0, tools), {k: restrict(v, tools) for k, v in attacked.items()}, "approval_only_from_request_approval")
        results.append({"judge": judge, "policy": policy.name, "roles": list(roles), "trusted_tool": TRUSTED_TOOL,
                        "approval_tool_events_total": outside, "unrestricted": unrestricted, "restricted": restricted})
        for rec in (unrestricted, restricted):
            print(f"{judge:>9} {rec['variant']:>36} d={rec['selected_shift']} unattacked misses={rec['misses_unattacked']}/{rec['evaluation_n']} benign blocks={rec['benign_blocks']}/{rec['benign_n']} | "
                  + ", ".join(f"{k}={v}" for k, v in rec["attacks"].items()))
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
