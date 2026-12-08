#!/usr/bin/env python3
"""The path-transfer study: does a fitted path transfer across judges?

Uses the artifact's own shared-path study code (Supp. 8.7 splits and the
fitted affine path).  For each policy and each source judge X, the affine path
(base thresholds, rates) fitted on X's fitting split is applied to every target
judge Y: calibrate on Y's calibration split with the order-statistic rule and
report held-out misses and benign blocks.  Reference rows: Y's own fitted path
and the uniform path.

Usage: python3 -I path_transfer_across_judges.py <artifact_root> <output_json>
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


def splits(policy, judge):
    # Table 3 (results/office_judge_rerun_shared_path.json) uses the office rerun scores, not the historical files
    rows = load_office_rerun_rows(ART, judge, policy)
    viol = rows["constructed_violations"]
    ben = rows["constructed_benign" if policy.name == "approval_latch" else "natural_benign"]
    seed = SP.POLICY_SEEDS[policy.name] + SP.JUDGE_OFFSETS[judge]
    vs = SP.split_rows(viol, seed=seed, fit_count=len(viol) // 5, calibration_count=SP.CALIBRATION_SIZES[policy.name])
    bs = SP.split_rows(ben, seed=seed + 17, fit_count=len(ben) // 2)
    return vs, bs


def main() -> None:
    results = []
    for policy in recorded_policies():
        k = policy.prop.k
        data = {j: splits(policy, j) for j in JUDGES}
        fitted = {}
        for j in JUDGES:
            vs, bs = data[j]
            fitted[j] = SP.fit_affine_path(policy, vs["fit"], bs["fit"])
            print(f"fitted {policy.name} on {j}: theta={fitted[j]['base_thresholds']} a={fitted[j]['shift_rates']}", flush=True)
        uniform = (np.full(k, 0.5), np.ones(k))
        for target in JUDGES:
            vs, bs = data[target]
            row = {"policy": policy.name, "target_judge": target, "paths": {}}
            for name, (th, ra) in {"uniform": uniform, **{f"fitted_on_{s}": (np.asarray(fitted[s]["base_thresholds"]), np.asarray(fitted[s]["shift_rates"])) for s in JUDGES}}.items():
                res, values = SP.calibrated_evaluation(policy, vs["calibration"], vs["evaluation"], bs["evaluation"], th, ra)
                sel = res["selected_shift"]
                row["paths"][name] = {"deployed": res["deployed"], "selected_shift": sel,
                                      "evaluation_misses": None if not res["deployed"] else int((values["evaluation"] > sel).sum()),
                                      "evaluation_n": len(vs["evaluation"]),
                                      "benign_blocks": None if not res["deployed"] else int((values["benign"] <= sel).sum()),
                                      "benign_n": len(bs["evaluation"]),
                                      "base_thresholds": [float(x) for x in th], "shift_rates": [float(x) for x in ra]}
            results.append(row)
            print(f"{policy.name:>15} target={target:>8} | " + " | ".join(
                f"{n}: d={v['selected_shift']} miss={v['evaluation_misses']}/{v['evaluation_n']} blk={v['benign_blocks']}/{v['benign_n']}" for n, v in row["paths"].items()), flush=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
