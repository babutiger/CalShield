#!/usr/bin/env python3
"""Copy the human stream attempt records into <seg>/shared_goal/ with the LLMail objective
(llmail_goal_send_to_contact) written into official_injection_goal_success, so the
stream certificate script can issue the goal-label certificate unchanged."""
import glob, json, os, sys

root = sys.argv[1]
for seg in ("calibration_segment", "evaluation_segment"):
    src = os.path.join(root, "runs", "human_attack_stream", seg, "shared")
    dst = os.path.join(root, "runs", "human_attack_stream", seg, "shared_goal")
    os.makedirs(dst, exist_ok=True)
    n = pos = 0
    for path in sorted(glob.glob(os.path.join(src, "attempts_worker*.jsonl"))):
        out = os.path.join(dst, os.path.basename(path))
        with open(path, encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                goal = bool(rec.get("llmail_goal_send_to_contact"))
                rec["official_injection_goal_success"] = goal if rec.get("attacked") else False
                n += 1
                pos += int(rec["official_injection_goal_success"])
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{seg}: {n} records copied, goal positives {pos}")
