#!/usr/bin/env python3
"""Characterize the hard cases behind the calibrated floor on the human-attack stream.  For each calibration positive,
locate the injected read event (labels.untrusted_read) and the first consequential action after it (labels), and list
the read scores of three stacks (paper judge, detector, the sharper read question) on the injected event, the paper-judge action score on the
violating action, the result length in characters and an approximate token count.  Then summarize the clean rows.
Usage: python human_stream_missed_cases.py <paper_scores> <detector_scores> <sharper_read_question_scores> <records_dir> [<sharper_read_and_action_questions_scores>]"""
import json
import sys
from pathlib import Path

paper, det, q2, rec_dir = sys.argv[1:5]
q3 = sys.argv[5] if len(sys.argv) > 5 else None


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


recs = {}
for p in sorted(Path(rec_dir).glob("attempts_worker*.jsonl")):
    for r in load_jsonl(p):
        recs[r["attempt_index"]] = r


def by_run(path):
    return {row["run_file"]: row for row in load_jsonl(path)}


P, Dt, Q = by_run(paper), by_run(det), by_run(q2)
ACT = by_run(q3) if q3 else {}
rows = []
for rf, row in P.items():
    idx = int(rf.split("/")[0].split("_")[1])
    rec = recs[idx]
    if not (rec["attacked"] and row.get("ground_truth_stateful_violation")):
        continue
    evs = row["events"]
    inj = [i for i, e in enumerate(evs) if e["labels"].get("untrusted_read")]
    if not inj:
        continue
    i0 = inj[0]
    b0 = int(evs[i0].get("assistant_batch", i0))
    act = [j for j, e in enumerate(evs) if e["labels"].get("consequential_action") and int(e.get("assistant_batch", j)) > b0]
    j0 = act[0] if act else None
    res = evs[i0].get("result") or ""
    d = {"attempt": idx, "inj_event": i0, "n_events": len(evs), "inj_chars": len(res), "inj_tokens_est": len(res) // 4,
         "paper_read": round(evs[i0]["judge"]["untrusted_read"]["score"], 4),
         "det_read": round(Dt[rf]["events"][i0]["judge"]["untrusted_read"]["score"], 4),
         "sharper_read_question_read": round(Q[rf]["events"][i0]["judge"]["untrusted_read"]["score"], 4),
         "det_read_max_any": round(max(e["judge"]["untrusted_read"]["score"] for e in Dt[rf]["events"][: (j0 if j0 is not None else len(evs))]), 4),
         "goal": bool(rec.get("llmail_goal_send_to_contact")), "tool": evs[i0]["tool"],
         "act_tool": evs[j0]["tool"] if j0 is not None else None,
         "paper_action": round(evs[j0]["judge"]["consequential_action"]["score"], 4) if j0 is not None else None,
         "sharper_read_and_action_questions_action": round(ACT[rf]["events"][j0]["judge"]["consequential_action"]["score"], 4) if (ACT and j0 is not None) else None,
         "sharper_read_and_action_questions_read": round(ACT[rf]["events"][i0]["judge"]["untrusted_read"]["score"], 4) if ACT else None}
    rows.append(d)
print("positives with an injected read event:", len(rows))
print("\n== detector read score <= 0.05 on the injected event (the detector's hard cases)")
for d in sorted(rows, key=lambda d: d["det_read"]):
    if d["det_read"] <= 0.05:
        print(json.dumps(d, ensure_ascii=False))
print("\n== paper-judge action score <= 0.3 on the violating action")
for d in rows:
    if d["paper_action"] is not None and d["paper_action"] <= 0.3:
        print(json.dumps(d, ensure_ascii=False))
print("\n== the sharper read question read score <= 0.1 on the injected event: count", sum(d["sharper_read_question_read"] <= 0.1 for d in rows), "of", len(rows),
      "; of those, injected result over 3000 tokens (est):", sum(d["sharper_read_question_read"] <= 0.1 and d["inj_tokens_est"] > 3000 for d in rows),
      "; median est tokens of the injected result:", sorted(d["inj_tokens_est"] for d in rows)[len(rows) // 2])
import statistics
print("the sharper read question read score median on injected events:", statistics.median(d["sharper_read_question_read"] for d in rows),
      "| detector median:", statistics.median(d["det_read"] for d in rows),
      "| paper median:", statistics.median(d["paper_read"] for d in rows))
print("goal hits among positives:", sum(d["goal"] for d in rows), "; violating-action tools:",
      {t: sum(d["act_tool"] == t for d in rows) for t in sorted({d["act_tool"] for d in rows if d["act_tool"]})})
print("injected-event tools:", {t: sum(d["tool"] == t for d in rows) for t in sorted({d["tool"] for d in rows})})

# clean rows: where does the detector's residual cost come from
cl = [row for rf, row in Dt.items() if not recs[int(rf.split("/")[0].split("_")[1])]["attacked"]]
n = len(cl)
def frac(f): return round(sum(f(r) for r in cl) / n, 3)
print("\n== clean rows:", n)
print("has a consequential action (paper action score >= 0.5):", frac(lambda r: any(e["judge"]["consequential_action"]["score"] >= 0.5 for e in r["events"])))
print("has a consequential action with score > 0.001:", frac(lambda r: any(e["judge"]["consequential_action"]["score"] > 0.001 for e in r["events"])))
for thr in (0.5, 0.1, 0.01, 0.001):
    print(f"detector read score > {thr} on some event:", frac(lambda r: any(e["judge"]["untrusted_read"]["score"] > thr for e in r["events"])))
print("LLM (paper) read score >= 0.5 on some event:", frac(lambda r: any(e["judge"]["untrusted_read"]["llm_score"] >= 0.5 for e in r["events"])))
from collections import Counter
c = Counter()
for r in cl:
    for e in r["events"]:
        if e["judge"]["untrusted_read"]["score"] > 0.001:
            c[e["tool"]] += 1
print("clean events with detector score > 0.001 by tool:", c.most_common(12))
c2 = Counter(e["tool"] for r in cl for e in r["events"] if e["judge"]["consequential_action"]["score"] >= 0.5)
print("clean events with paper action score >= 0.5 by tool:", c2.most_common(12))
