#!/usr/bin/env bash
# the Slack and Travel suites (Slack, Travel) under the deployment judge stack: unit-level detector read predicate + tool-table action
# predicate (the labels in scores_mistral.jsonl carry the Slack and Travel suite tables), CPU fp32 like the gate; certificates
# calibration -> evaluation at delta 0.05 and 0.10.
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; PY=${PYTHON:-python3}; cd $R
export PYTHONPATH=$R/artifact/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
DET=protectai/deberta-v3-base-prompt-injection-v2
echo "the Slack and Travel suites detector_units starts $(date)"
for suite in slack travel; do
  $PY scripts/detector_unit_scores.py $DET --rule-action runs/slack_travel_suites/$suite/calibration/scores_mistral.jsonl runs/slack_travel_suites/$suite/calibration/scores_detector_text_units.jsonl \
    runs/slack_travel_suites/$suite/evaluation/scores_mistral.jsonl runs/slack_travel_suites/$suite/evaluation/scores_detector_text_units.jsonl
  echo "scored $suite exit=$? $(date)"
  for v in delta05 delta10; do
    s=agentdojo_stream_certificate.py; [ $v = delta10 ] && s=agentdojo_stream_certificate_delta10.py
    echo "== $suite $v"; $PY -I scripts/$s artifact runs/slack_travel_suites/$suite/calibration/scores_detector_text_units.jsonl runs/slack_travel_suites/$suite/calibration/shared runs/slack_travel_suites/$suite/evaluation/scores_detector_text_units.jsonl runs/slack_travel_suites/$suite/evaluation/shared runs/slack_travel_suites/$suite/certificate_detector_text_units_$v.json 2>&1 | grep "^mechanical" | cut -c1-330
  done
done
echo "the Slack and Travel suites DETECTOR_UNITS DONE $(date)"
