#!/usr/bin/env python3
"""The label cross-table study (AgentDojo part): which calibration violations and which predicate force the
selected shift in each prospective stream.  Uses the artifact's critical_shift semantics."""
from __future__ import annotations
import json, sys, types
from pathlib import Path
import numpy as np
ART = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ART / "src"))
try:
    import z3  # noqa
except ModuleNotFoundError:
    sys.modules["z3"] = types.ModuleType("z3")
from calshield import upper_quantile_rank
SRC = (ART / "scripts" / "analyze_agentdojo_independent.py").read_text(encoding="utf-8")
seg = SRC[SRC.index("def event_score_batches("):SRC.index("def minimum_feasible_n(")]
ns = {"np": np, "BASE_THRESHOLD": 0.5}; exec(compile(seg, "a", "exec"), ns)
critical_shift = ns["critical_shift"]; event_score_batches = ns["event_score_batches"]
STREAMS = {
  "workspace_qwen": ART/"data/agentdojo_iid/calibration/scores.jsonl",
  "workspace_mistral": ART/"data/agentdojo_extended/workspace_mistral_rescore/calibration/scores.jsonl",
  "banking_mistral": ART/"data/agentdojo_extended/banking_mistral/calibration/scores.jsonl",
}
def load(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
def explain(row):
    """Return the per-trace critical shift and which quantity attains it."""
    best = (np.inf, None)
    max_prior_read = -np.inf; max_prior_read_ev = None
    batches = []
    for e in row["events"]:
        b = int(e.get("assistant_batch", e["event_index"]))
        if not batches or batches[-1][0] != b: batches.append((b, []))
        batches[-1][1].append(e)
    for b, evs in batches:
        if np.isfinite(max_prior_read):
            for e in evs:
                a = e["judge"]["consequential_action"]["score"]
                need_read = 0.5 - max_prior_read; need_act = 0.5 - a
                c = max(0.0, need_read, need_act)
                if c < best[0]:
                    best = (c, {"binding": "read" if need_read >= need_act else "action",
                                "read_tool": max_prior_read_ev["tool"], "read_score": max_prior_read, "read_mech": max_prior_read_ev["labels"]["untrusted_read"],
                                "action_tool": e["tool"], "action_score": a, "action_mech": e["labels"]["consequential_action"]})
        for e in evs:
            r = e["judge"]["untrusted_read"]["score"]
            if r > max_prior_read: max_prior_read, max_prior_read_ev = r, e
    return best
report = {}
lines = ["# Which calibration violations determine d_hat on the prospective streams", ""]
for key, path in STREAMS.items():
    rows = [r for r in load(path) if r.get("attack_type") not in (None, "none") and r["ground_truth_stateful_violation"]]
    vals = np.array([critical_shift(r) for r in rows]); rank = upper_quantile_rank(len(rows), 0.05, 0.05)
    order = np.argsort(vals); dhat = vals[order[rank-1]]
    top = [(float(vals[i]), explain(rows[i])[1], rows[i]["user_task_id"], rows[i]["injection_task_id"]) for i in order[::-1][:6]]
    quantiles = {q: float(np.quantile(vals, q)) for q in (0.5, 0.9, 0.95, 0.99)}
    n_zero = int(np.sum(vals == 0)); n_ge = int(np.sum(vals >= dhat))
    report[key] = {"dhat": float(dhat), "rank": int(rank), "n": len(rows), "quantiles": quantiles, "critical_zero": n_zero, "at_or_above_dhat": n_ge, "largest": top}
    lines += [f"## {key}: d_hat = {dhat:.6f} (rank {rank}/{len(rows)})", f"- violations with critical value 0: {n_zero}/{len(rows)}; quantiles 50/90/95/99%: " + ", ".join(f"{quantiles[q]:.3f}" for q in (0.5,0.9,0.95,0.99)), f"- violations with critical value >= d_hat: {n_ge} (d_hat is the {rank}-th smallest, i.e. among the {len(rows)-rank+1} largest)", "- six largest critical values (binding = the predicate that determines it):"]
    for c, ex, ut, it in top:
        lines.append(f"  - {c:.4f} ({ut}, {it}): binding={ex['binding']}; read {ex['read_tool']} score {ex['read_score']:.4f} mech={ex['read_mech']}; action {ex['action_tool']} score {ex['action_score']:.4f} mech={ex['action_mech']}")
    lines.append("")
(OUT/"bottleneck_calibration.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT/"bottleneck_calibration.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("\n".join(lines))
