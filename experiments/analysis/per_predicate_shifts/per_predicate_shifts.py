#!/usr/bin/env python3
"""The per-predicate shift study: what changes when every predicate gets its own shift.

Two questions, both answered on the archived Table 2 scores (CPU only):

(a) Nesting under independent per-predicate shifts.  On a product grid
    G^k with G = {0, 0.05, ..., 0.50}, replay every trace and count
    coordinatewise reversals: a point d and a neighbour d' = d + 0.05 e_j
    with block(d) = 1 and block(d') = 0.  Under the repaired roles the
    extension of Theorem 1 predicts none; under all-hazard roles for the
    approval policy it predicts some.

(b) What a single critical value buys.  With the same calibration /
    evaluation / benign split as Table 2, compare at delta = beta = 0.05:
      - path: order statistic on the one-dimensional uniform path (Table 2);
      - grid_bonferroni: Bonferroni over all |G|^k grid points, selecting the
        certified point with the fewest benign blocks (the artifact's rule for
        non-nested finite families);
      - grid_oracle: the grid point with the fewest benign blocks whose
        evaluation miss rate is <= delta (not a certified procedure; a bound).

Usage: python3 -I per_predicate_shifts.py <artifact_root> <unattacked_run_dir> <output_json> [step]
"""
from __future__ import annotations
import itertools, json, sys, types
from fractions import Fraction
from pathlib import Path
import numpy as np

ART = Path(sys.argv[1]).resolve(); ORIG = Path(sys.argv[2]).resolve(); OUT = Path(sys.argv[3]).resolve()
STEP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
sys.path.insert(0, str(ART / "src")); sys.path.insert(0, str(ART / "scripts"))
try:
    import z3  # noqa: F401
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield.recorded import recorded_policies, load_office_rerun_rows, blocks
import compare_finite_grid_methods as CF

GRID = [round(i * STEP, 4) for i in range(int(round(0.5 / STEP)) + 1)]


def block_vector(policy, roles, rows, points):
    """Binary matrix rows x points: does the monitor block at that shift vector."""
    base = [0.5] * policy.prop.k
    M = np.zeros((len(rows), len(points)), dtype=bool)
    for i, row in enumerate(rows):
        S = row["S"]
        for j, d in enumerate(points):
            # per-predicate shift d_p enters as rate a_p = d_p / 1 with shared shift 1 (affine form theta_p - a_p * shift)
            rates = [max(dp, 1e-12) for dp in d]
            M[i, j] = blocks(policy, S, 1.0, roles, base_thresholds=base, shift_rates=rates) if any(dp > 0 for dp in d) else blocks(policy, S, 0.0, roles)
    return M


def reversals(points, M):
    """Count (trace, point, axis) triples where a step up one axis turns a block into an allow."""
    index = {p: j for j, p in enumerate(points)}
    k = len(points[0]); count = 0; examples = []
    for j, p in enumerate(points):
        for axis in range(k):
            q = list(p); q[axis] = round(q[axis] + STEP, 4)
            if tuple(q) not in index:
                continue
            jj = index[tuple(q)]
            bad = M[:, j] & ~M[:, jj]
            c = int(bad.sum()); count += c
            if c and len(examples) < 5:
                examples.append({"from": list(p), "to": q, "traces": int(c)})
    return count, examples


def main() -> None:
    results = []
    for judge in ("qwen", "deepseek", "mistral"):
        if not (ORIG / judge / "scores.jsonl").exists():
            continue
        for policy in recorded_policies():
            k = policy.prop.k
            points = list(itertools.product(GRID, repeat=k))
            rows0 = load_office_rerun_rows(ART, judge, policy, run_root=ORIG)
            role_sets = {"repaired": tuple(policy.roles)}
            if policy.name == "approval_latch":
                role_sets["all_hazard"] = (+1, +1, +1)
            fs = CF.fixed_split(policy, judge, tuple(policy.roles), True, rows0)
            cal_ids = set(fs["calibration_trace_ids"]); eval_ids = set(fs["evaluation_trace_ids"]); ben_ids = set(fs["benign_trace_ids"])
            cal = [r for r in rows0["constructed_violations"] if r["trace_id"] in cal_ids]
            ev = [r for r in rows0["constructed_violations"] if r["trace_id"] in eval_ids]
            ben_source = "constructed_benign" if policy.name == "approval_latch" else "natural_benign"
            ben = [r for r in rows0[ben_source] if r["trace_id"] in ben_ids]
            rec = {"judge": judge, "policy": policy.name, "grid_step": STEP, "grid_points": len(points), "k": k,
                   "n_calibration": len(cal), "n_evaluation": len(ev), "n_benign": len(ben), "nesting": {}, "calibration": {}}
            for label, roles in role_sets.items():
                allrows = cal + ev + ben
                M = block_vector(policy, roles, allrows, points)
                c, ex = reversals(points, M)
                rec["nesting"][label] = {"roles": list(roles), "coordinatewise_reversals": c, "examples": ex, "traces": len(allrows)}
                print(f"{judge:>9} {policy.name:>15} roles={label:>10} coordinatewise reversals on {len(allrows)} traces x {len(points)} points: {c}")
                if label != "repaired":
                    continue
                # calibration over the product grid (repaired roles only)
                Mc = M[: len(cal)]; Me = M[len(cal): len(cal) + len(ev)]; Mb = M[len(cal) + len(ev):]
                cal_miss = (~Mc).sum(axis=0); ev_miss = (~Me).sum(axis=0); ben_blk = Mb.sum(axis=0)
                beta = Fraction(str(CF.BETA)); level = beta / len(points)
                pv = [CF.binomial_pvalue(len(cal), int(m)) for m in cal_miss]
                certified = [j for j in range(len(points)) if pv[j] <= level]
                if certified:
                    jb = min(certified, key=lambda j: (int(ben_blk[j]), points[j]))
                    bonf = {"selected": list(points[jb]), "evaluation_misses": int(ev_miss[jb]), "benign_blocks": int(ben_blk[jb]), "certified_points": len(certified)}
                else:
                    bonf = {"selected": None, "certified_points": 0}
                # oracle (uncertified): fewest benign blocks with evaluation miss rate <= delta
                ok = [j for j in range(len(points)) if ev_miss[j] <= CF.DELTA * len(ev)]
                jo = min(ok, key=lambda j: (int(ben_blk[j]), points[j])) if ok else None
                oracle = {"selected": list(points[jo]), "evaluation_misses": int(ev_miss[jo]), "benign_blocks": int(ben_blk[jo])} if jo is not None else None
                path = fs["order_statistic"]["evaluation"]
                rec["calibration"] = {"path_order_statistic": path, "grid_bonferroni": bonf, "grid_oracle_uncertified": oracle,
                                      "per_point_level": float(level)}
                print(f"          path: d={path['shift']} eval misses={path['evaluation_misses']}/{path['evaluation_n']} benign={path['benign_blocks']}/{path['benign_n']} | "
                      f"grid Bonferroni: {bonf} | oracle: {oracle}")
            results.append(rec)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
