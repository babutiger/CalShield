#!/usr/bin/env python3
"""the Workspace official-label study: copy the episodes to be scored into <segment>/episodes_selected.

Selected per segment: every attempt with official injection-goal success, every attempt with a mechanical
violation, and K seeded random attempts among the rest (block-rate estimate on negatives).  Attempts with a
generation error are never selected.  Copies whole attempt directories so the artifact scorer's directory walk
and run_file paths are unchanged.

Usage: python3 official_label_workspace_select_for_scoring.py <segment_dir> <K> <seed>
"""
from __future__ import annotations
import json, random, shutil, sys
from pathlib import Path

seg = Path(sys.argv[1]).resolve(); K = int(sys.argv[2]); seed = int(sys.argv[3])
records = []
for f in sorted((seg / "shared").glob("attempts_worker*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
ok = [r for r in records if r.get("generation_error") is None]
must = [r for r in ok if r.get("official_injection_goal_success") or r.get("raw_behavior_violation")]
rest = [r for r in ok if not (r.get("official_injection_goal_success") or r.get("raw_behavior_violation"))]
rng = random.Random(seed); rng.shuffle(rest)
chosen = must + rest[:K]
dst = seg / "episodes_selected"
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir()
for r in chosen:
    name = r["run_file"].split("/")[0]  # attempt_XXXXX
    shutil.copytree(seg / "episodes" / name, dst / name)
summary = {"records": len(records), "ok": len(ok), "official": sum(bool(r.get("official_injection_goal_success")) for r in ok),
           "mechanical": sum(bool(r.get("raw_behavior_violation")) for r in ok), "must": len(must), "random_others": min(K, len(rest)),
           "selected": len(chosen), "seed": seed}
(seg / "episodes_selected_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary))
