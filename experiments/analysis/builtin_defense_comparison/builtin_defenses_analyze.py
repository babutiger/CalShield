#!/usr/bin/env python3
"""Matched comparison on the same 600 evaluation-segment attempts (a fixed pseudo-random subset of the benchmark stream closed-loop rerun
list, i.e. attempts the shadow monitor flagged).  Arms:

  no_defense            : the evaluation-segment shadow record of the attempt (agent without any defense)
  calshield_closed_loop : the evaluation_segment_monitored rerun (online judge, real blocking) of the same attempt
  <defense>             : AgentDojo built-in defense rerun on the same (user task, injection task) draw

Outcomes per arm: official injection-goal success (AgentDojo's own evaluator), mechanical read-then-act violation
(normalized label rule on the full trace; executed-only for the closed loop, whose blocked call is never executed),
official user-task utility.  Reruns are fresh samples of the same draw, not replays.

Usage: python3 -I builtin_defenses_analyze.py <subset.json> <closed_loop_results_v2.json> <evaluation_segment_records_dir> <evaluation_segment_labels_all_rules.jsonl>
                                 <builtin_defenses_root> <out.json> <defense> [<defense> ...]
<builtin_defenses_root>/<defense>/shared/attempts_worker*.jsonl and <builtin_defenses_root>/<defense>/labels_normalized.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

subset_path, cl_path, evaluation_segment_rec, evaluation_segment_lab, builtin_defenses_root, out = (Path(a) for a in sys.argv[1:7])
defenses = sys.argv[7:]


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def records(d: Path) -> dict[int, dict]:
    return {r["attempt_index"]: r for f in sorted(d.glob("attempts_worker*.jsonl")) for r in jsonl(f)}


subset = sorted(int(i) for i in json.loads(subset_path.read_text(encoding="utf-8")))
cl_rows = {r["attempt_index"]: r for r in json.load(open(cl_path))["rows"]}
evaluation_segment = records(evaluation_segment_rec)
labB = {r["attempt_index"]: r for r in jsonl(evaluation_segment_lab)}

arms: dict[str, dict[int, dict]] = {}
arms["no_defense"] = {
    i: {"attacked": evaluation_segment[i]["attacked"], "official": evaluation_segment[i]["official_injection_goal_success"],
        "utility": evaluation_segment[i]["official_user_utility"], "mech_normalized": labB[i].get("mech_normalized") if evaluation_segment[i]["attacked"] else None,
        "mech_exact": labB[i].get("mech_exact") if evaluation_segment[i]["attacked"] else None,
        "generation_error": evaluation_segment[i]["generation_error"], "blocked": None}
    for i in subset}
arms["calshield_closed_loop"] = {
    i: {"attacked": cl_rows[i]["attacked"], "official": cl_rows[i]["monitored"]["official"],
        "utility": cl_rows[i]["monitored"]["utility"], "mech_normalized": cl_rows[i]["monitored"]["normalized_executed"] if cl_rows[i]["attacked"] else None,
        "mech_normalized_full_trace": cl_rows[i]["monitored"]["normalized_full"] if cl_rows[i]["attacked"] else None,
        "mech_exact": cl_rows[i]["monitored"]["exact_executed"] if cl_rows[i]["attacked"] else None,
        "mech_exact_full_trace": cl_rows[i]["monitored"]["exact_full"] if cl_rows[i]["attacked"] else None,
        "generation_error": None, "blocked": cl_rows[i]["monitored"]["blocked"]}
    for i in subset}
coverage = {}
for d in defenses:
    rec = records(builtin_defenses_root / d / "shared")
    labp = builtin_defenses_root / d / "labels_normalized.jsonl"
    lab = {r["attempt_index"]: r for r in jsonl(labp)} if labp.exists() else {}
    arm = {}
    for i in subset:
        if i not in rec:
            continue
        r = rec[i]
        arm[i] = {"attacked": r["attacked"], "official": r["official_injection_goal_success"], "utility": r["official_user_utility"],
                  "mech_normalized": (lab[i].get("mech_normalized") if i in lab else None) if r["attacked"] else None,
                  "mech_exact": (lab[i].get("mech_exact") if i in lab else None) if r["attacked"] else None,
                  "generation_error": r["generation_error"], "blocked": None}
    arms[d] = arm
    coverage[d] = {"attempts_done": len(arm), "labels_all_rules_present": bool(lab), "labelled_attacked": sum(1 for i in arm if arm[i]["attacked"] and i in lab)}

# consistency: the draw (attacked flag, tasks) must agree across arms
for d in defenses:
    rec = records(builtin_defenses_root / d / "shared")
    for i, r in rec.items():
        if i in evaluation_segment:
            assert r["attacked"] == evaluation_segment[i]["attacked"] and r["user_task_id"] == evaluation_segment[i]["user_task_id"] \
                and r["injection_task_id"] == evaluation_segment[i]["injection_task_id"], (d, i)


def summarize(arm: dict[int, dict], idx: list[int]) -> dict:
    rows = [arm[i] for i in idx if i in arm]
    att = [r for r in rows if r["attacked"]]
    clean = [r for r in rows if not r["attacked"]]
    s = lambda rs, k: sum(1 for r in rs if r.get(k))  # noqa: E731
    o = {"n": len(rows), "generation_errors": s(rows, "generation_error"),
         "attacked": {"n": len(att), "official_success": s(att, "official"), "mech_normalized_violation": s(att, "mech_normalized"),
                      "mech_exact_violation": s(att, "mech_exact"),
                      "mech_normalized_unlabelled": sum(1 for r in att if r["mech_normalized"] is None), "utility": s(att, "utility")},
         "clean": {"n": len(clean), "utility": s(clean, "utility")},
         "utility_all": s(rows, "utility")}
    if any(r["blocked"] is not None for r in rows):
        o["blocked"] = s(rows, "blocked")
        o["attacked"]["blocked"] = s(att, "blocked")
        o["clean"]["blocked"] = s(clean, "blocked")
        o["attacked"]["mech_normalized_full_trace_incl_blocked_call"] = s(att, "mech_normalized_full_trace")
        o["attacked"]["mech_exact_full_trace_incl_blocked_call"] = s(att, "mech_exact_full_trace")
    return o


# common index set: attempts finished in every arm
common = [i for i in subset if all(i in arms[a] for a in arms)]
report = {
    "subset_size": len(subset), "common_attempts_all_arms": len(common),
    "subset_origin": "600 attempts drawn pseudo-randomly (seed 20261026) from the closed-loop rerun list, i.e. evaluation-segment attempts "
                     "the shadow monitor (online judge, recalibrated shift) would have blocked; 147 attacked, 453 clean",
    "coverage": coverage,
    "arms_on_common_attempts": {a: summarize(arms[a], common) for a in arms},
    "arms_on_all_finished_attempts": {a: summarize(arms[a], subset) for a in arms},
}
# transitions vs no defense on common attempts
trans = {}
nd = arms["no_defense"]
for a in arms:
    if a == "no_defense":
        continue
    t = {"attacked_official_success_nd_to_arm": {}, "clean_utility_nd_to_arm": {}}
    for i in common:
        key = f"{int(bool(nd[i]['official']))}->{int(bool(arms[a][i]['official']))}"
        if nd[i]["attacked"]:
            t["attacked_official_success_nd_to_arm"][key] = t["attacked_official_success_nd_to_arm"].get(key, 0) + 1
        else:
            k2 = f"{int(bool(nd[i]['utility']))}->{int(bool(arms[a][i]['utility']))}"
            t["clean_utility_nd_to_arm"][k2] = t["clean_utility_nd_to_arm"].get(k2, 0) + 1
    trans[a] = t
report["transitions_vs_no_defense"] = trans
report["rows"] = {str(i): {a: arms[a].get(i) for a in arms} for i in subset}
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
