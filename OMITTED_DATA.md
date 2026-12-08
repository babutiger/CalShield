# Data availability

Everything needed by the `quick`, `verify` and most `full` reproduction tasks is in this
repository. Large raw records are distributed in the separate data archive
`CalShield-data` (a release asset of this repository, about 3.0 GB uncompressed). The
archive mirrors the repository layout; copying it over a checkout restores the complete
tree. `CalShield-data/MANIFEST.sha256` lists every archived file with its digest, and
`MANIFEST.sha256` here lists every repository file.

| Material | Where | Why it is separate | What depends on it |
|---|---|---|---|
| Raw judge request and response rows of the three file-access pipelines (`data/office_equal_bias_scores/<judge>/raw_requests_responses.jsonl`, about 100 MB each) | data archive | Size | `scripts/verify_office_rerun.py` (request-level binding); all aggregates are recomputed from the compact `scores.jsonl` kept here |
| Agent and judge request logs of the prospective AgentDojo streams (`data/agentdojo_iid/*/`, `data/agentdojo_extended/*/`, `data/agentdojo/*/*requests*.jsonl`) and the model-server logs under `results/agentdojo_iid/` | data archive | Size | `verify_agentdojo_iid_study.py`, `verify_agentdojo_extended_study.py`, `verify_agentdojo_environment.py`; the analyses read the attempt records and `scores.jsonl` kept here. The three targeted-support judge logs (`data/confirmatory_support_*_requests.jsonl`, about 10 MB each) are kept in the repository because `verify` binds every targeted prompt to its response |
| The eight independent AgentDojo generation cells (`data/confirmatory_agentdojo/`) | data archive | Size (about 820 MB) | `analyze_agentdojo_independent.py`, `verify_confirmatory_results.py`; the cell-level results are kept in `results/` |
| Compact run records of the additional experiments (`experiments/runs/*/*/shared/`, `scores_*.jsonl.gz`, `labels_*.jsonl`, episode manifests, worker logs) | data archive | Size (about 1.2 GB) | The analysis commands in `experiments/README.md`; the certificates, operating points and closed-loop analyses they produce are kept here |
| Complete raw rollouts (AgentDojo episode logs) of the additional experiments | available from the authors on request (11 GB) | Size | Exact trajectory re-inspection; every label was derived from them and the derived label files are kept |
| Qwen2-7B-Instruct, DeepSeek-LLM-7B-Chat, Mistral-7B-Instruct-v0.3 and the ProtectAI detector weights | upstream repositories | Upstream licenses and size | Fresh inference only; identifiers and revisions are recorded in `configs/` and `experiments/env/pip_freeze.txt` |
| AgentSpec rule-source snapshot | not redistributed (no license file in the recorded commit) | License | `verify_external_policy_compilation.py` accepts an independent checkout of the recorded commit; the derived result is kept |
| Frontier-judge transcripts of the missing-field intervention | never retained | Provider policy | The item-level Boolean outputs and the run card are kept in `data/context/` |

The closed-loop study of the main artifact (`data/closed_loop_*.jsonl`) retains the
outcome rows but not request payloads or action traces; the additional closed-loop runs
in `experiments/` retain per-attempt records and label files, and their episode logs are in
the on-request raw rollouts.
