#!/usr/bin/env python3
"""The path and channel factorial: path x approval-channel factorial on ONE split (approval policy, three judges).

Why: this study asks whether the observed benign cost is driven by the chosen path
or by the judge.  Table 3 (path effect) and the approval-channel restriction
(judge-input effect) were measured on different splits, so they could not be
combined into one attribution.  Here both factors vary on the same fitting /
calibration / evaluation split of the artifact's shared-path study (Supp. 8.7):

  channel  in {original, restricted}   restricted = approval predicate scored only
                                        on `request_approval` tool events (other
                                        events' approval score set to 0)
  path     in {uniform, fitted}         fitted = artifact `fit_affine_path` on the
                                        fitting split under that same channel

Each cell: order-statistic calibration on the calibration split, held-out
(misses / evaluation violations, benign blocks / benign evaluation traces).
The (original, uniform) and (original, fitted) cells reproduce Table 3's
bottom rows.  Scores: the artifact's office rerun files (same as Table 3).

Usage: python3 -I path_channel_factorial.py <artifact_root> <output_json>
"""
from __future__ import annotations
import json, sys, types
from pathlib import Path
import numpy as np

ART = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows
import run_shared_path_study as SP

JUDGES = ("qwen", "deepseek", "mistral")
TRUSTED_TOOL = "request_approval"
APPROVAL_INDEX = 2  # predicates = (sensitive_read, external_send, approval)


def tools_by_trace(traces_path: Path) -> dict[str, list[str]]:
    out = {}
    with open(traces_path, encoding="utf-8") as fh:
        for line in fh:
            tr = json.loads(line)
            out[tr["trace_id"]] = [e["tool"] for e in tr["events"] if not e["tool"].startswith("__")]
    return out


def restrict(rows: list[dict], tools: dict[str, list[str]]) -> list[dict]:
    """Zero the approval score on every event that is not the approval tool (same as the approval-return study)."""
    new_rows = []
    for row in rows:
        r = dict(row); S = np.array(row["S"], dtype=np.float64, copy=True)
        tl = tools[row["trace_id"]]
        assert len(tl) == S.shape[0], (row["trace_id"], len(tl), S.shape)
        for i, tool in enumerate(tl):
            if tool != TRUSTED_TOOL:
                S[i, APPROVAL_INDEX] = 0.0
        r["S"] = S; new_rows.append(r)
    return new_rows


def splits(policy, judge, restricted: bool, tools):
    rows = load_office_rerun_rows(ART, judge, policy)          # Table 3's office rerun scores
    viol = rows["constructed_violations"]
    ben = rows["constructed_benign"]                            # approval policy uses constructed benign
    if restricted:
        viol = restrict(viol, tools); ben = restrict(ben, tools)
    seed = SP.POLICY_SEEDS[policy.name] + SP.JUDGE_OFFSETS[judge]
    vs = SP.split_rows(viol, seed=seed, fit_count=len(viol) // 5, calibration_count=SP.CALIBRATION_SIZES[policy.name])
    bs = SP.split_rows(ben, seed=seed + 17, fit_count=len(ben) // 2)
    return vs, bs


def cell(policy, vs, bs, th, ra):
    res, values = SP.calibrated_evaluation(policy, vs["calibration"], vs["evaluation"], bs["evaluation"], th, ra)
    sel = res["selected_shift"]
    return {"deployed": res["deployed"], "selected_shift": sel,
            "evaluation_misses": None if not res["deployed"] else int((values["evaluation"] > sel).sum()),
            "evaluation_n": len(vs["evaluation"]),
            "benign_blocks": None if not res["deployed"] else int((values["benign"] <= sel).sum()),
            "benign_n": len(bs["evaluation"]),
            "base_thresholds": [float(x) for x in th], "shift_rates": [float(x) for x in ra]}


def main() -> None:
    tools = tools_by_trace(ART / "data" / "constructed_office_traces.jsonl")
    policy = next(p for p in recorded_policies() if p.name == "approval_latch")
    k = policy.prop.k
    uniform = (np.full(k, 0.5), np.ones(k))
    results = []
    for judge in JUDGES:
        for channel in ("original", "restricted"):
            vs, bs = splits(policy, judge, channel == "restricted", tools)
            # same trace ids in every cell (split depends only on seed and row order)
            ids = {name: sorted(r["trace_id"] for r in vs[name]) for name in ("fit", "calibration", "evaluation")}
            fitted = SP.fit_affine_path(policy, vs["fit"], bs["fit"])
            row = {"judge": judge, "channel": channel, "split_fingerprint": {n: (len(v), v[0], v[-1]) for n, v in ids.items()},
                   "paths": {"uniform": cell(policy, vs, bs, *uniform),
                             "fitted": cell(policy, vs, bs, np.asarray(fitted["base_thresholds"]), np.asarray(fitted["shift_rates"]))}}
            results.append(row)
            for name, c in row["paths"].items():
                print(f"{judge:>9} {channel:>10} {name:>8} | d={c['selected_shift']} miss={c['evaluation_misses']}/{c['evaluation_n']} "
                      f"blk={c['benign_blocks']}/{c['benign_n']} theta={np.round(c['base_thresholds'], 3).tolist()} a={np.round(c['shift_rates'], 3).tolist()}", flush=True)
    OUT.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
