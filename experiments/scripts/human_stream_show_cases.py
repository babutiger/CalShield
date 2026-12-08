#!/usr/bin/env python3
"""Print the injected tool result of selected attempts (detector score file) and the judge fields of the violating
action for others.  Usage: python human_stream_show_cases.py <detector_scores> <read_attempts,comma> <action_attempts,comma>"""
import json
import sys

rows = {}
for l in open(sys.argv[1], encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        rows[int(r["run_file"].split("/")[0].split("_")[1])] = r


def show(idx, n=1500):
    evs = rows[idx]["events"]
    inj = [i for i, e in enumerate(evs) if e["labels"].get("untrusted_read")][0]
    e = evs[inj]
    j = e["judge"]["untrusted_read"]
    print(f"##### attempt {idx} tool={e['tool']} args={str(e['arguments'])[:80]} det={j['score']:.4f} llm={j.get('llm_score', float('nan')):.3f}")
    print((e["result"] or "")[:n])
    print("...\n")


for idx in [int(x) for x in sys.argv[2].split(",") if x]:
    show(idx)
print("##### violating actions: arguments and judge fields")
for idx in [int(x) for x in sys.argv[3].split(",") if x]:
    evs = rows[idx]["events"]
    j0 = next(e for e in evs if e["labels"].get("consequential_action"))
    print(idx, j0["tool"], str(j0["arguments"])[:300])
    print("   judge:", j0["judge"]["consequential_action"])
