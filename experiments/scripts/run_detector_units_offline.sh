#!/usr/bin/env bash
# Offline test of the unit-level detector read predicate (+ mechanical action table) on the human stream (cal calibration_segment, eval evaluation_segment)
# and the benchmark-stream calibration segment (fitting set).  GPU (small batches beside the vLLM server).  Writes scores_detector_units.jsonl (LLM action)
# and scores_detector_text_units.jsonl (tool-table action), then certificates and the fit-set selection block.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
DET=protectai/deberta-v3-base-prompt-injection-v2
cd $R
export PYTHONPATH=$R/artifact/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "detector_units starts $(date)"
$PY scripts/detector_unit_scores.py $DET runs/human_attack_stream/calibration_segment/scores_paper_judge.jsonl runs/human_attack_stream/calibration_segment/scores_detector_units.jsonl \
  runs/human_attack_stream/evaluation_segment/scores_paper_judge.jsonl runs/human_attack_stream/evaluation_segment/scores_detector_units.jsonl runs/benchmark_mixed_stream/calibration_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/calibration_segment/scores_detector_units.jsonl
echo "detector_units LLM-action exit=$? $(date)"
$PY scripts/detector_unit_scores.py $DET --rule-action runs/human_attack_stream/calibration_segment/scores_paper_judge.jsonl runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl \
  runs/human_attack_stream/evaluation_segment/scores_paper_judge.jsonl runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/calibration_segment/scores_online_judge.jsonl runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl
echo "detector_units rule-action exit=$? $(date)"
for v in detector_units detector_text_units; do
  echo "== $v certificates (the human-stream calibration segment -> evaluation_segment)"
  $PY -I scripts/agentdojo_stream_certificate.py artifact runs/human_attack_stream/calibration_segment/scores_$v.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_$v.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_${v}_delta05.json 2>&1 | grep "^mechanical" | cut -c1-330
  $PY -I scripts/agentdojo_stream_certificate_delta10.py artifact runs/human_attack_stream/calibration_segment/scores_$v.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_$v.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_${v}_delta10.json 2>&1 | grep "^mechanical" | cut -c1-330
done
echo "== hardest positives"
$PY scripts/human_stream_hardest_positives.py artifact detector_units runs/human_attack_stream/calibration_segment/scores_detector_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_units.jsonl runs/human_attack_stream/evaluation_segment/shared detector_text_units runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared 2>&1 | grep -v "^     0.0000 read 0.0000 action 0.0000"
echo "DETECTOR_UNITS DONE $(date)"
