#!/usr/bin/env bash
# Re-score the unit-level detector files on CPU in fp32, exactly as the online gate computes them (the first pass ran
# on the GPU in fp16 beside the vLLM server).  Writes .tmp then moves into place; keeps the fp16 files as *_fp16.jsonl.
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; PY=${PYTHON:-python3}; cd $R
export PYTHONPATH=$R/artifact/src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
DET=protectai/deberta-v3-base-prompt-injection-v2
echo "fp32 rescore starts $(date)"
for pair in "human_attack_stream calibration_segment scores_paper_judge" "human_attack_stream evaluation_segment scores_paper_judge" "benchmark_mixed_stream calibration_segment scores_online_judge" "benchmark_mixed_stream evaluation_segment scores_online_judge"; do
  set -- $pair
  $PY scripts/detector_unit_scores.py $DET --rule-action runs/$1/$2/$3.jsonl runs/$1/$2/scores_detector_text_units.jsonl.tmp \
    && cp runs/$1/$2/scores_detector_text_units.jsonl runs/$1/$2/scores_detector_text_units_fp16.jsonl && mv runs/$1/$2/scores_detector_text_units.jsonl.tmp runs/$1/$2/scores_detector_text_units.jsonl
  echo "fp32 $1 $2 exit=$? $(date)"
done
for v in delta05 delta10; do
  s=agentdojo_stream_certificate.py; [ $v = delta10 ] && s=agentdojo_stream_certificate_delta10.py
  $PY -I scripts/$s artifact runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_certificate_detector_text_units_$v.json 2>&1 | grep "^mechanical" | cut -c1-330
done
PYTHONPATH=artifact/src:artifact/scripts:scripts $PY scripts/human_stream_operating_points.py artifact runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/calibration_segment/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared runs/human_attack_stream/human_stream_operating_points_detector_text_units.json 2>&1 | grep uniform | cut -c1-400
PYTHONPATH=artifact/src $PY scripts/human_stream_stack_selection.py artifact detector_text_units_fp32 runs/benchmark_mixed_stream/calibration_segment/scores_detector_text_units.jsonl runs/benchmark_mixed_stream/calibration_segment/shared runs/human_attack_stream/calibration_segment/scores_detector_text_units.jsonl runs/human_attack_stream/calibration_segment/shared runs/human_attack_stream/evaluation_segment/scores_detector_text_units.jsonl runs/human_attack_stream/evaluation_segment/shared 2>&1 | cut -c1-330
echo "FP32 RESCORE DONE $(date)"
