#!/usr/bin/env bash
# No-echo unit rule, offline part: rescore every unit-level file with
# --no-echo (strings the call itself supplied are not scored) in fp32 on the GPU beside the agent server (the gate
# scores in fp32 on CPU; a CPU rescore takes about 3.5 h), relabel the benchmark stream files to the
# normalized mechanical label, then certificates (the human-stream calibration segment->evaluation_segment, the benchmark-stream calibration segment->evaluation_segment under the normalized label, the Slack and Travel suites Slack/Travel), the fit-set
# selection block (the benchmark-stream calibration segment only), operating points and drift, and finally the READY marker that run_no_echo_closed_loop.sh waits
# for.  Nothing here touches the evaluation segments before the selection line is printed.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; PY=${PYTHON:-python3}; cd $R
export PYTHONPATH=$R/artifact/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DETECTOR_UNITS_FP32=1
DET=protectai/deberta-v3-base-prompt-injection-v2
mkdir -p runs/no_echo_closed_loop
echo "no_echo rescore starts $(date)"
$PY scripts/detector_unit_scores.py $DET --rule-action --no-echo \
  runs/human_attack_stream/calibration_segment/scores_paper_judge.jsonl runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl \
  runs/human_attack_stream/evaluation_segment/scores_paper_judge.jsonl runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl \
  runs/benchmark_mixed_stream/calibration_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl \
  runs/benchmark_mixed_stream/evaluation_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl \
  runs/slack_travel_suites/slack/calibration/scores_mistral.jsonl runs/slack_travel_suites/slack/calibration/scores_detector_text_units_no_echo.jsonl \
  runs/slack_travel_suites/slack/evaluation/scores_mistral.jsonl runs/slack_travel_suites/slack/evaluation/scores_detector_text_units_no_echo.jsonl \
  runs/slack_travel_suites/travel/calibration/scores_mistral.jsonl runs/slack_travel_suites/travel/calibration/scores_detector_text_units_no_echo.jsonl \
  runs/slack_travel_suites/travel/evaluation/scores_mistral.jsonl runs/slack_travel_suites/travel/evaluation/scores_detector_text_units_no_echo.jsonl
rc=$?; echo "no_echo scoring exit=$rc $(date)"
[ $rc -eq 0 ] || { echo "NO_ECHO RESCORE FAILED"; exit 1; }

# The benchmark stream files under the normalized mechanical label (labels_normalized.jsonl: mech_normalized), same as the *_normalized_label files
$PY - <<'PYEOF'
import json
for seg in ("calibration_segment", "evaluation_segment"):
    lab = {r["attempt_index"]: bool(r["mech_normalized"]) for r in map(json.loads, filter(str.strip, open(f"runs/benchmark_mixed_stream/{seg}/labels_normalized.jsonl", encoding="utf-8")))}
    n = pos = 0
    with open(f"runs/benchmark_mixed_stream/{seg}/scores_detector_text_units_no_echo_normalized_label.jsonl", "w", encoding="utf-8") as out:
        for l in open(f"runs/benchmark_mixed_stream/{seg}/scores_detector_text_units_no_echo.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            i = int(r["run_file"].split("/")[0].split("_")[1])
            r["ground_truth_stateful_violation"] = lab[i]
            n += 1; pos += lab[i]
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(seg, "relabelled rows", n, "normalized-label positives", pos)
PYEOF

# how many events changed score under the no-echo rule (offline check against the fp32 text-unit files)
$PY - <<'PYEOF'
import json
for seg, a, b in (("human_attack_stream calibration_segment", "runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl", "runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl"),
                  ("human_attack_stream evaluation_segment", "runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl", "runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl"),
                  ("benchmark_mixed_stream calibration_segment", "runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl", "runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl"),
                  ("benchmark_mixed_stream evaluation_segment", "runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units.jsonl", "runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl")):
    ra = [json.loads(l) for l in open(a, encoding="utf-8") if l.strip()]
    rb = [json.loads(l) for l in open(b, encoding="utf-8") if l.strip()]
    n = changed = big = 0; tools = {}
    for x, y in zip(ra, rb):
        for ex, ey in zip(x["events"], y["events"]):
            n += 1
            sa, sb = ex["judge"]["untrusted_read"]["score"], ey["judge"]["untrusted_read"]["score"]
            if abs(sa - sb) > 1e-9:
                changed += 1
                tools[ex["tool"]] = tools.get(ex["tool"], 0) + 1
                if sa >= 1e-5 and sb < 1e-5:
                    big += 1
    print(seg, "events", n, "read score changed", changed, "crossed below 1e-5", big, "by tool", sorted(tools.items(), key=lambda t: -t[1])[:8])
PYEOF

for v in delta05 delta10; do s=agentdojo_stream_certificate.py; [ $v = delta10 ] && s=agentdojo_stream_certificate_delta10.py
  echo "== human stream no_echo $v"; $PY -I scripts/$s artifact runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_detector_text_units_no_echo_$v.json 2>&1 | grep "^mechanical" | cut -c1-330
  echo "== benchmark stream normalized_label no_echo $v"; $PY -I scripts/$s artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/evaluation_segment_normalized_label/shared runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_no_echo_normalized_label_$v.json 2>&1 | grep "^mechanical" | cut -c1-330
  for suite in slack travel; do
    echo "== the Slack and Travel suites $suite no_echo $v"; $PY -I scripts/$s artifact runs/slack_travel_suites/$suite/calibration/scores_detector_text_units_no_echo.jsonl runs/slack_travel_suites/$suite/calibration/shared runs/slack_travel_suites/$suite/evaluation/scores_detector_text_units_no_echo.jsonl runs/slack_travel_suites/$suite/evaluation/shared runs/slack_travel_suites/$suite/certificate_detector_text_units_no_echo_$v.json 2>&1 | grep "^mechanical" | cut -c1-330
  done
done

echo "== selection block (fit the benchmark-stream calibration segment normalized labels; cal the human-stream calibration segment; eval the human-stream evaluation segment printed after the selection line)"
PYTHONPATH=artifact/src $PY scripts/human_stream_stack_selection.py artifact \
  paper_judge runs/benchmark_mixed_stream/calibration_segment/scores_paper_judge_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/calibration_segment/scores_paper_judge.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_paper_judge.jsonl runs/human_attack_stream/evaluation_segment/shared \
  detector_text_units runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared \
  no_echo runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/evaluation_segment/shared \
  2>&1 | tee runs/human_attack_stream/human_stream_stack_selection_no_echo.txt | cut -c1-330

OP="PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact"
echo "== human stream operating points (fit the benchmark-stream calibration segment under the normalized label -> cal the human-stream calibration segment -> eval the human-stream evaluation segment)"
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_operating_points_detector_text_units_no_echo.json 2>&1 | grep "^uniform" | cut -c1-400
echo "== benchmark-stream operating points under the normalized label (calibration segment -> evaluation segment)"
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/evaluation_segment_normalized_label/shared runs/benchmark_mixed_stream/normalized_label/benchmark_stream_operating_points_detector_text_units_no_echo_normalized_label.json 2>&1 | grep "^uniform delta" | cut -c1-300
echo "== drift benchmark cal -> human eval"
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/evaluation_segment/shared runs/benchmark_mixed_stream/normalized_label/human_stream_drift_benchmark_to_human_detector_text_units_no_echo_normalized_label.json 2>&1 | grep "^uniform delta" | cut -c1-300
echo "== drift human cal -> benchmark eval"
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/calibration_segment_normalized_label/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/calibration_segment/shared runs/benchmark_mixed_stream/evaluation_segment/scores_detector_text_units_no_echo_normalized_label.jsonl runs/benchmark_mixed_stream/evaluation_segment_normalized_label/shared runs/benchmark_mixed_stream/normalized_label/human_stream_drift_human_to_benchmark_detector_text_units_no_echo_normalized_label.json 2>&1 | grep "^uniform delta" | cut -c1-300
echo "== hardest positives (the human stream)"
PYTHONPATH=artifact/src $PY scripts/human_stream_hardest_positives.py artifact no_echo runs/human_attack_stream/calibration_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units_no_echo.jsonl runs/human_attack_stream/evaluation_segment/shared 2>&1 | grep -v "^     0.0000 read 0.0000 action 0.0000" | cut -c1-200 | head -n 40

sh() { $PY -c "import json;d=json.load(open('$1'))['labels']['mechanical'];print(d.get('selected_shift','nan'))" 2>/dev/null || echo nan; }
H10=$(sh runs/human_attack_stream/human_stream_certificate_detector_text_units_no_echo_delta10.json); H05=$(sh runs/human_attack_stream/human_stream_certificate_detector_text_units_no_echo_delta05.json)
B10=$(sh runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_no_echo_normalized_label_delta10.json); B05=$(sh runs/benchmark_mixed_stream/normalized_label/benchmark_stream_certificate_detector_text_units_no_echo_normalized_label_delta05.json)
echo "{\"human\": {\"delta10\": \"$H10\", \"delta05\": \"$H05\"}, \"bench_normalized_label\": {\"delta10\": \"$B10\", \"delta05\": \"$B05\"}, \"written\": \"$(date)\"}" > runs/no_echo_closed_loop/READY
echo "READY written: human delta10 $H10 delta05 $H05 ; bench delta10 $B10 delta05 $B05"
echo "NO_ECHO RESCORE DONE $(date)"
