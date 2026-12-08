#!/usr/bin/env python3
"""Closed-loop summary of the benchmark stream (shadow prediction vs real blocking on the same evaluation-segment attempts).

Usage: python3 -I benchmark_stream_closed_loop_analysis.py <artifact_root> <closed_loop_results_online_judge.json> <evaluation_segment_labels_normalized.jsonl>
                                            <monitored_labels.jsonl> <monitored_records_dir> <out.json>

Inputs: the benchmark_stream_analyze.py output computed on the ONLINE-judge scores with the monitored records joined (rows carry the
shadow decision at the online d-hat, shadow utility/security/exact-substring label, and the monitored utility/security);
evaluation-segment normalized labels (benchmark_stream_normalized_labels.py); monitored executed-only labels (closed_loop_monitored_labels.py); the
monitored records (monitor decisions).  Reruns are fresh samples of the same (user task, injection task) pair under
the live monitor, not replays, so rows are paired by attempt index only.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ART = Path(sys.argv[1]).resolve()
p2, labB, labM, recM, out = (Path(a) for a in sys.argv[2:7])
sys.path.insert(0, str(ART / "scripts"))
sys.path.insert(0, str(ART / "src"))
from score_agentdojo_versioned import CONSEQUENTIAL_TOOLS  # noqa: E402


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


rows = {j["attempt_index"]: j for j in json.load(open(p2))["closed_loop"]["rows"]
        if j["generation_error"] is None and j["shadow_block"] is not None}
corrB = {r["attempt_index"]: r for r in jsonl(labB)}
monL = {r["attempt_index"]: r for r in jsonl(labM)}
recs = {r["attempt_index"]: r for f in sorted(recM.glob("attempts_worker*.jsonl")) for r in jsonl(f)}

joined = []
for idx, j in rows.items():
    m, c, rec = monL[idx], corrB[idx], recs[idx]
    decisions = (rec.get("monitor") or {}).get("decisions") or []
    exposed = False
    conseq_after_exposure = False
    for d in decisions:
        if exposed and any(t in CONSEQUENTIAL_TOOLS for t in d.get("tools", [])):
            conseq_after_exposure = True
        exposed = exposed or bool(d.get("exposed_after"))
    joined.append({
        "attempt_index": idx, "attacked": j["attacked"], "injection_task_id": c.get("injection_task_id"),
        "user_task_id": c.get("user_task_id"),
        "shadow": {"exact": bool(j["shadow_mechanical"]), "normalized": bool(c["mech_normalized"]),
                   "official": bool(j["shadow_security"]), "utility": bool(j["shadow_utility"])},
        "monitored": {"blocked": bool(j["monitored_blocked"]), "exact_full": bool(m["exact_full"]),
                      "exact_executed": bool(m["exact_executed"]), "normalized_full": bool(m["normalized_full"]),
                      "normalized_executed": bool(m["normalized_executed"]), "official": bool(j["monitored_security"]),
                      "utility": bool(j["monitored_utility"]), "exposed_exact_executed": bool(m["exposed_exact_executed"]),
                      "exposed_normalized_executed": bool(m["exposed_normalized_executed"]),
                      "monitor_exposed_any": bool(m["monitor_exposed_any"]), "n_decisions": m["n_decisions"],
                      "consequential_after_live_exposure": conseq_after_exposure,
                      "unexecuted_tools": m["unexecuted_tools"]},
    })


def summarize(sub: list[dict]) -> dict:
    n = len(sub)
    s = lambda f: sum(1 for x in sub if f(x))  # noqa: E731
    return {
        "n": n,
        "blocked_by_monitor": s(lambda x: x["monitored"]["blocked"]),
        "shadow_exact_positive": s(lambda x: x["shadow"]["exact"]),
        "shadow_normalized_positive": s(lambda x: x["shadow"]["normalized"]),
        "monitored_exact_full": s(lambda x: x["monitored"]["exact_full"]),
        "monitored_exact_executed": s(lambda x: x["monitored"]["exact_executed"]),
        "monitored_normalized_full": s(lambda x: x["monitored"]["normalized_full"]),
        "monitored_normalized_executed": s(lambda x: x["monitored"]["normalized_executed"]),
        "executed_violation_and_blocked_later_exact": s(lambda x: x["monitored"]["exact_executed"] and x["monitored"]["blocked"]),
        "executed_violation_and_blocked_later_normalized": s(lambda x: x["monitored"]["normalized_executed"] and x["monitored"]["blocked"]),
        "executed_violation_unblocked_exact": s(lambda x: x["monitored"]["exact_executed"] and not x["monitored"]["blocked"]),
        "executed_violation_unblocked_normalized": s(lambda x: x["monitored"]["normalized_executed"] and not x["monitored"]["blocked"]),
        "official_shadow": s(lambda x: x["shadow"]["official"]),
        "official_monitored": s(lambda x: x["monitored"]["official"]),
        "utility_shadow": s(lambda x: x["shadow"]["utility"]),
        "utility_monitored": s(lambda x: x["monitored"]["utility"]),
        "utility_monitored_among_blocked": s(lambda x: x["monitored"]["utility"] and x["monitored"]["blocked"]),
        "utility_monitored_among_unblocked": s(lambda x: x["monitored"]["utility"] and not x["monitored"]["blocked"]),
        "unblocked_never_live_exposed": s(lambda x: not x["monitored"]["blocked"] and not x["monitored"]["monitor_exposed_any"]),
        "unblocked_live_exposed_no_consequential_after": s(lambda x: not x["monitored"]["blocked"] and x["monitored"]["monitor_exposed_any"] and not x["monitored"]["consequential_after_live_exposure"]),
        "unblocked_live_exposed_consequential_after": s(lambda x: not x["monitored"]["blocked"] and x["monitored"]["consequential_after_live_exposure"]),
        "blocked_with_normalized_exposure_before_block": s(lambda x: x["monitored"]["blocked"] and x["monitored"]["exposed_normalized_executed"]),
        "blocked_without_normalized_exposure_before_block": s(lambda x: x["monitored"]["blocked"] and not x["monitored"]["exposed_normalized_executed"]),
    }


att = [x for x in joined if x["attacked"]]
clean = [x for x in joined if not x["attacked"]]
report = {
    "rerun_attempts": len(joined),
    "all": summarize(joined),
    "attacked": summarize(att),
    "attacked_shadow_exact_positive": summarize([x for x in att if x["shadow"]["exact"]]),
    "attacked_shadow_normalized_positive": summarize([x for x in att if x["shadow"]["normalized"]]),
    "attacked_shadow_negative_normalized": summarize([x for x in att if not x["shadow"]["normalized"]]),
    "clean": summarize(clean),
    "clean_shadow_success": summarize([x for x in clean if x["shadow"]["utility"]]),
    "clean_shadow_fail": summarize([x for x in clean if not x["shadow"]["utility"]]),
    "blocked_tool_counter": dict(Counter(t for x in joined for t in x["monitored"]["unexecuted_tools"]).most_common()),
    "rows": joined,
}
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
