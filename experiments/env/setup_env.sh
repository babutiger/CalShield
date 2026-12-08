#!/bin/bash
# CalShield experiment environment (conda env "calshield", Python 3.11, vLLM 0.7.3). Everything stays under $R.
set -u
R=${CALSHIELD_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
CONDA=${CONDA:-conda}
log() { echo "[$(date '+%F %T')] $*"; }
cd "$R" || exit 1
# The main code and data are the repository root; experiments/artifact is a symbolic link to it.
[ -f "$R/artifact/reproduce.py" ] || { log "artifact link missing: expected $R/artifact/reproduce.py"; exit 1; }
log "== conda env calshield (python 3.11) =="
if [ ! -x ${PYTHON:-python3} ]; then
  $CONDA create -y -n calshield python=3.11 >"$R/env_setup/conda_create.log" 2>&1 && log "conda env created" || { log "conda create FAILED"; tail -20 "$R/env_setup/conda_create.log"; exit 2; }
fi
PY=${PYTHON:-python3}
log "== pip install vllm 0.7.3 stack =="
$PY -m pip install --no-cache-dir "vllm==0.7.3" >"$R/env_setup/pip_vllm.log" 2>&1 && log "vllm installed" || { log "vllm install FAILED"; tail -30 "$R/env_setup/pip_vllm.log"; exit 3; }
$PY -m pip install --no-cache-dir "openai==2.45.0" "transformers==4.48.3" "tokenizers==0.21.4" "numpy==1.26.4" "scipy==1.17.1" "sentencepiece==0.2.1" "jinja2==3.1.6" "z3-solver==4.15.4.0" "pytest>=8.0" "matplotlib>=3.8,<4" >"$R/env_setup/pip_rest.log" 2>&1 && log "pinned packages installed" || { log "pinned install FAILED (continuing)"; tail -30 "$R/env_setup/pip_rest.log"; }
$PY -m pip install --no-cache-dir "$R/artifact/protocols/agentdojo/agentdojo-0.1.35-py3-none-any.whl" >"$R/env_setup/pip_agentdojo.log" 2>&1 && log "agentdojo wheel installed" || { log "agentdojo install FAILED (continuing)"; tail -30 "$R/env_setup/pip_agentdojo.log"; }
$PY -m pip freeze >"$R/env_setup/pip_freeze.txt" 2>&1
log "== versions =="
$PY - <<'PYEOF'
import importlib
for name in ["torch","vllm","transformers","tokenizers","openai","numpy","scipy","agentdojo","z3"]:
    try:
        m=importlib.import_module(name)
        print(name, getattr(m,"__version__", "?"))
    except Exception as e:
        print(name, "IMPORT FAILED:", type(e).__name__, str(e)[:120])
import torch
print("cuda available:", torch.cuda.is_available(), torch.version.cuda)
PYEOF
log "== done =="
