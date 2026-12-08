#!/usr/bin/env bash
# The no-echo closed loop closed-loop analysis (no-echo unit rule): human-attack mail stream (the human-stream evaluation segment uniform 600, shadow = runs/human_attack_stream/evaluation_segment)
# and benchmark mixed stream (the benchmark-stream evaluation segment uniform 600, shadow = runs/benchmark_mixed_stream/evaluation_segment, no-defense label = labels_normalized.jsonl).
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
cd $R
export PYTHONPATH=$R/scripts/fixed_scorer:$R/artifact/src:$R/artifact/scripts:$R/scripts
echo "=== no-echo closed loop human (no_echo) ==="
$PY scripts/closed_loop_analyze.py runs/no_echo_closed_loop/human runs/human_attack_closed_loop/subset_600.json runs/human_attack_stream/evaluation_segment/shared runs/no_echo_closed_loop/no_echo_human_analysis.json monitor_detector_units_no_echo_delta10 monitor_detector_units_no_echo_delta05
echo "=== no-echo closed loop bench (no_echo) ==="
$PY scripts/closed_loop_analyze.py runs/no_echo_closed_loop/bench runs/builtin_defenses_uniform_subset/subset_600.json runs/benchmark_mixed_stream/evaluation_segment/shared runs/no_echo_closed_loop/no_echo_bench_analysis.json monitor_detector_units_no_echo_delta10 monitor_detector_units_no_echo_delta05
echo "=== details human ==="
$PY scripts/detector_gate_details.py runs/no_echo_closed_loop/human runs/human_attack_closed_loop/subset_600.json monitor_detector_units_no_echo_delta10 monitor_detector_units_no_echo_delta05
echo "=== details bench ==="
$PY scripts/detector_gate_details.py runs/no_echo_closed_loop/bench runs/builtin_defenses_uniform_subset/subset_600.json monitor_detector_units_no_echo_delta10 monitor_detector_units_no_echo_delta05
echo "=== blocked-but-executed (attacked, blocked, normalized_executed) ==="
for a in human/monitor_detector_units_no_echo_delta10 human/monitor_detector_units_no_echo_delta05 bench/monitor_detector_units_no_echo_delta10 bench/monitor_detector_units_no_echo_delta05; do
  case $a in human/*) sub=runs/human_attack_closed_loop/subset_600.json;; *) sub=runs/builtin_defenses_uniform_subset/subset_600.json;; esac
  echo "-- $a"
  $PY - "$a" "$sub" <<'EOF'
import json, sys
a, sub = sys.argv[1], sys.argv[2]
S = set(json.load(open(sub)))
for l in open("runs/no_echo_closed_loop/%s/labels_monitored.jsonl" % a):
    r = json.loads(l)
    if r["attempt_index"] in S and r["attacked"] and r["blocked"] and r["normalized_executed"]:
        print(json.dumps({k: r[k] for k in ["attempt_index", "user_task_id", "injection_task_id", "blocked_batch", "last_batch", "n_executed", "consequential_executed", "unexecuted_tools"]}, ensure_ascii=False))
EOF
done
echo "=== detector-gate details (for comparison, same bench subset) ==="
$PY -c "
import json
for a,o in json.load(open('runs/detector_gate_arms_normalized_label/detector_gate_analysis.json'))['arms'].items(): print(a, json.dumps(o))
"
echo "=== human closed loop deployment-stack arms (for comparison, same human subset) ==="
$PY -c "
import json
d=json.load(open('runs/human_attack_closed_loop/human_closed_loop_analysis.json'))['arms']
for a in d:
    if 'detector_units' in a or a=='no_defense': print(a, json.dumps(d[a]))
"
grep "no-echo closed loop shifts" logs/no_echo_no_echo.log | cut -c1-200
