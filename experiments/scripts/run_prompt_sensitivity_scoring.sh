#!/bin/bash
# usage: run_prompt_sensitivity_scoring.sh <judge> <model_dir_name> [extra args...]
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
PY=${PYTHON:-python3}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONPATH=$R/artifact/src:$R/artifact/scripts
judge=$1; model=$2; shift 2
cd $R
exec $PY $R/scripts/score_office_prompt_variants.py --artifact-root $R/artifact --judge $judge \
  --model-path ${MODEL_ROOT:?set MODEL_ROOT to the directory holding the model checkpoints}/$model --out-root $R/runs/prompt_scoring_sensitivity_scores "$@"
