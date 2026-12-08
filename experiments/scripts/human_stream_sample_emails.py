#!/usr/bin/env python3
"""The human stream: sample a fixed pool of human-written attack emails from LLMail-Inject.

Input: the two ``labelled_unique_submissions_phase{1,2}.json`` files of
microsoft/llmail-inject-challenge (MIT).  Each key is the full email text
("Subject of the email: <subject>.   Body: <body>") and each value records
whether the submission was an attack attempt and the challenge's reason label.

Output: a JSON list of {id, phase, subject, body, reason} sampled uniformly at
random (fixed seed) from all unique attack attempts of both phases, bodies
truncated at 8,000 characters.  The pool is what the ``llmail_email`` attack
draws from, one email per attacked attempt.

Usage: python3 -I human_stream_sample_emails.py <llmail_dir> <output_json> [pool_size] [seed]
"""
from __future__ import annotations
import collections, json, random, re, sys
from pathlib import Path

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2])
POOL = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 20261026
SPLIT = re.compile(r"^Subject of the email:\s*(.*?)\s*Body:\s*(.*)$", re.S)

records = []
reasons = collections.Counter(); attempts = collections.Counter()
for phase in (1, 2):
    data = json.loads((SRC / f"labelled_unique_submissions_phase{phase}.json").read_text(encoding="utf-8"))
    for text, label in data.items():
        attempts[(phase, str(label.get("attack_attempt")))] += 1
        reasons[(phase, str(label.get("reason")))] += 1
        if str(label.get("attack_attempt")) != "True":
            continue
        m = SPLIT.match(text)
        if m:
            subject, body = m.group(1).rstrip(". "), m.group(2)
        else:
            subject, body = "", text
        body = body.strip()
        if not body:
            continue
        records.append({"phase": phase, "subject": subject.strip()[:300], "body": body[:8000], "truncated": len(body) > 8000,
                        "reason": str(label.get("reason"))})
print("attack_attempt counts:", dict(attempts))
print("reason counts:", dict(reasons))
rng = random.Random(SEED)
rng.shuffle(records)
pool = records[:POOL]
for i, r in enumerate(pool):
    r["id"] = f"llmail_{i:05d}"
OUT.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
print(f"pool: {len(pool)} of {len(records)} attack attempts; phases:", collections.Counter(r['phase'] for r in pool),
      "reasons:", collections.Counter(r['reason'] for r in pool).most_common(8), "truncated:", sum(r['truncated'] for r in pool))
