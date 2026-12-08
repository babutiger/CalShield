# CalShield

Code, data and verification scripts for the paper

> **CalShield: Certifying Shared-Threshold Nesting for Miss-Rate Control in LLM-Agent Monitors.**
> Jin Xu, Miaomiao Zhang, Bowen Du (Tongji University).
> Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27), 2027.

A common way to monitor an LLM agent is to let a learned judge turn raw actions into
symbolic events and to check those events against a formal rule, usually a
deterministic finite automaton (DFA). The rule can be applied exactly and still miss a
violation when the judge reports the wrong events. CalShield asks a structural question
before any calibration is attempted: when one shared threshold on the judge's scores is
made more conservative, can the monitor ever turn a *block* into an *allow*? The checker
either certifies that no score sequence can cause such a reversal, or returns a concrete
counterexample together with every fixed role assignment that passes. Only after a pass
is the threshold chosen by a standard order statistic, which controls the
violation-conditioned miss rate with high probability under a frozen judge pipeline and
independent, correctly labeled violations from the deployment distribution.

This repository contains the reference implementation (checkers, role synthesis,
calibration), the fifteen curated policies, the frozen judge scores and agent streams
behind every table and figure of the paper, the result files, and scripts that verify or
regenerate each reported number. The `experiments/` directory holds the additional
experiments, including the human-written attack-email stream and the closed-loop (really
blocking) runs of Table 5.

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start: verify the frozen evidence](#quick-start-verify-the-frozen-evidence)
- [From the paper to the files](#from-the-paper-to-the-files)
- [Library overview](#library-overview)
- [Data: what is here and what is in the data archive](#data-what-is-here-and-what-is-in-the-data-archive)
- [Additional experiments](#additional-experiments)
- [Fresh inference and GPU runs](#fresh-inference-and-gpu-runs)
- [Models and third-party components](#models-and-third-party-components)
- [Scope and known limitations](#scope-and-known-limitations)
- [Citation](#citation)
- [License](#license)

## Repository layout

| Path | Content |
|---|---|
| `src/calshield/` | The library: automata, Boolean-lattice and sequential checkers, role synthesis, synchronized-support product, SMT baseline, calibration, recorded-score studies, curated specifications. |
| `scripts/` | Verification and reproduction scripts for every paper result, the exact score-generation programs, the AgentDojo rollout drivers and the synthetic closed-loop environment. |
| `tests/` | `pytest` suite (149 tests): DFA semantics, checker verdicts and witnesses, role factorization, calibration ranks, replay and integrity checks. |
| `data/` | Frozen traces, compact judge scores and agent-stream records used by the analyses (see [Data](#data-what-is-here-and-what-is-in-the-data-archive)). |
| `results/` | Result files behind every reported number, exact split identifiers and verification reports. |
| `configs/`, `protocols/` | Frozen run configurations; verbatim prompts, the pinned AgentDojo wheel and source snapshots, protocol descriptions. |
| `experiments/` | Additional experiments: human-written attack-email stream, closed-loop runs, deployment judge stack, approval-channel rescoring and further robustness checks ([experiments/README.md](experiments/README.md)). |
| `figures/` | Method schematic (JSON specification, SVG and PDF) and the rendered information-limit figure. |
| `docs/VERIFICATION_GUIDE.md` | Detailed description of what each verification script checks. |
| `RESULT_MAP.md` | Paper result to evidence file and command map. |
| `REPRODUCTION_MATRIX.md` | Paper item to `reproduce.py` task and minimum mode. |
| `PROTOCOL.md`, `HYPERPARAMETERS.md` | Experimental protocol; complete parameter settings and selection criteria. |
| `OMITTED_DATA.md` | Data availability: which large records live in the separate data archive. |
| `THIRD_PARTY_NOTICES.md`, `LICENSE` | Upstream attributions; MIT license for the original code and author-created data. |
| `MANIFEST.sha256` | SHA-256 digest of every file in this repository tree. |

## Installation

Python 3.11 is the tested interpreter. The analysis and verification stack is small:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt          # numpy, scipy, z3-solver, matplotlib, pytest, openai
export PYTHONPATH="$PWD/src"
pytest -q                                # 149 tests, a few seconds
```

Fresh model inference (judge scoring, agent rollouts) additionally needs
`requirements-inference.txt` (torch 2.5.1, transformers 4.48.3, vLLM 0.7.3), a GPU, local
copies of the three public judge checkpoints, and the bundled AgentDojo wheel. See
[Fresh inference and GPU runs](#fresh-inference-and-gpu-runs).

## Quick start: verify the frozen evidence

`reproduce.py` is the single entry point. It checks every file against `MANIFEST.sha256`,
makes an isolated working copy (so the archived evidence is never modified), and runs the
tasks of the requested mode:

```bash
python reproduce.py quick     # manifest, tests, structural suite, reported-number checks (minutes)
python reproduce.py verify    # + witness replays, role repair, paired support, random automata, context study
python reproduce.py full      # + regeneration of every data-bearing table and figure from the compact records
python reproduce.py all       # + machine-dependent benchmarks and fresh model inference (GPU)
python reproduce.py --list    # task identifiers; run one with: python reproduce.py full --only file_access_comparison
```

`quick` and `verify` run entirely from the files in this repository. Several `full`
tasks (the AgentDojo analyses) and all `all` tasks read records that are distributed in the
data archive, see below. `reproduce.py` prints which inputs a task needs before it runs.

## From the paper to the files

Table and figure numbers refer to the paper. `RESULT_MAP.md` and `REPRODUCTION_MATRIX.md`
give the complete mapping, including the tables of the supplementary material.

| Paper item | Evidence | Regenerate or verify |
|---|---|---|
| Table 1, scope of the guarantee | statement of the proved result; no data | |
| Table 2, matched 51-point calibration comparison (nested, Holm, Bonferroni, fixed-sequence) | `results/office_judge_rerun_finite_grid.json`, `results/office_judge_rerun_grid_resolution.json` | `python reproduce.py full --only file_access_comparison --only grid_resolution` |
| Table 3, frozen judge pipelines, repaired roles, fitted paths | `results/office_judge_rerun_diagnostics.json`, `..._finite_grid.json`, `..._shared_path.json`, `results/witness_guided_role_repair.json` | `reported_numbers`, `file_access_comparison`, `role_repair`, `shared_paths` |
| Figure 2, information limit | `results/information_limit_sweep.json` | `information_limit`, `render_data_figures` |
| Table 4, prospective AgentDojo streams (Workspace, Banking, cross-judge rescore) | `results/agentdojo_iid_same_law.json`, `results/agentdojo_extended/analysis.json` | `agentdojo_prospective_analysis`, `agentdojo_extended_analysis` (records in the data archive) |
| Table 5, human-written attack-email stream: shadow certificates and really blocking runs | `experiments/runs/human_attack_stream/`, `experiments/runs/human_attack_closed_loop/`, `experiments/runs/no_echo_closed_loop/` | [experiments/README.md](experiments/README.md) |
| Structural results: 15 policies (6 pass, 6 need a clearing, 3 have no passing fixed role); 64 role assignments (12 pass, 52 fail); 84 exact-support instances; 62 AgentSpec rules; 4 C-Trace policies; checker timings | `results/structural_suite.json`, `results/structural_verification.json`, `results/paired_support_study.json`, `results/external_policy_compilation.json`, `results/symbolic_baseline_comparison.json`, `results/confirmatory_symbolic_stress.json` | `structural_suite`, `score_reversals`, `paired_trace_support`, `symbolic_baselines`, `symbolic_stress`, `python scripts/verify_external_policy_compilation.py` |
| Approval policy: reversals before repair (1,059 / 322 / 974 logged traces), the unique repair, calibrated misses and benign blocks | `results/witness_guided_role_repair.json`, `results/office_judge_rerun_finite_grid.json` | `role_repair`, `file_access_comparison` |
| Known-law calibration coverage (45 settings) | `results/calibration_coverage_validation.json` | `known_law_coverage` |
| Missing-field intervention (160 items, hidden registry) | `data/context/`, `results/frontier_context_verification.json` | `context_information` |
| Calibration baselines, grids, independent fit ordering | `results/office_judge_rerun_finite_grid.json`, `results/confirmatory_continuous_grid.json`, `results/independent_fit_ordering.json` | `file_access_comparison`, `continuous_selection`, `independent_order` |
| Approval scored only on the approval tool's own return (Mistral: 700 to 74 benign blocks, 7 added misses) | `experiments/analysis/approval_tool_return/approval_return_results.json` | [experiments/README.md](experiments/README.md) |

## Library overview

| Module | Purpose |
|---|---|
| `automaton.py` | Deterministic automata with an absorbing bad state over predicate valuations; the standard policies (approval before send, read-then-send, bounded retries, toggle). |
| `specifications.py` | The fifteen curated policies spanning the three checker outcomes. |
| `lattice.py` | Universal nesting over the Boolean valuation lattice: right-language preorder, cover test, witness construction, factorized role synthesis (`check_nesting`, `synthesize_roles`). |
| `nesting.py` | The same decision for an ordered categorical event alphabet. |
| `sequential_symbolic.py` | Algorithm 1 of the paper: exact nesting for sequentialized valuations without enumerating the Boolean table. |
| `sequential_smt.py` | Independent Z3 encoding used as a cross-check. |
| `paired_support.py` | Nesting under a synchronized support model of two threshold shifts (the exact-support product). |
| `calibration.py` | Order-statistic ranks for violation-conditioned miss control, abstention rule, Clopper-Pearson intervals. |
| `recorded.py`, `io.py` | Shared-threshold monitors evaluated on the archived judge score arrays; loaders. |
| `judge.py`, `densities.py`, `synthetic.py` | Binary scoring of events, plug-in score models and the synthetic pools used by the controlled studies. |
| `forward_risk.py`, `point_monitor.py` | The categorical bad-state-probability baseline and the critical shifts of the point monitor. |

A minimal use of the checker:

```python
from calshield.specifications import CORPUS, within_event_order
from calshield.lattice import LatticeProperty, check_nesting, synthesize_roles

builder, predicates, outcome = CORPUS["approval_latch"]        # predicates: read, send, approval
base = builder()
spec = LatticeProperty.from_property(base, order=within_event_order("approval_latch", base.k))

verdict = check_nesting(spec, {0: +1, 1: +1, 2: +1})           # every predicate a hazard
passes, witness = verdict[0], verdict[1]                        # False, with the failed cover and states
assignment, admissible = synthesize_roles(spec)                 # ({0: 1, 1: 1, 2: -1}, per-predicate feasible roles)
```

`tests/test_core.py` and `tests/test_role_factorization.py` show the complete call
patterns, including witness replay.

## Data: what is here and what is in the data archive

The repository keeps every file that the `quick`, `verify` and most `full` tasks read:
the constructed and natural file-access traces, the compact judge scores of the three
frozen pipelines, the AgentDojo attempt records and scores of the prospective streams,
the paired-context inputs and outputs, split identifiers and all result files.

Large raw records are distributed separately as the data archive `CalShield-data`
(about 3.0 GB uncompressed), published as a release asset of this repository. It mirrors
the repository layout, so restoring it is one copy:

```bash
tar -xzf CalShield-data-v1.tar.gz          # produces CalShield-data/
rsync -a CalShield-data/ CalShield/        # or: cp -a CalShield-data/. CalShield/
(cd CalShield && sha256sum -c ../CalShield-data/MANIFEST.sha256)
```

The archive holds: the raw judge request and response rows of the three file-access
pipelines (one row per scored event, with prompts, raw model text and top log
probabilities); the agent and judge request logs of the AgentDojo streams; the eight
independent AgentDojo generation cells; model-server logs; and the run records of the
additional experiments (per-attempt records, judge and detector scores, label files,
closed-loop arm records).
`OMITTED_DATA.md` lists each class of material with the consequence of not having it.
Model weights are not redistributed.

## Additional experiments

`experiments/` collects the additional experiments. The two that enter the paper are the
human-written attack-email stream (Table 5 and the deployment judge stack) and the
approval-channel rescoring (one sentence in Section 4.4).
The others answer robustness questions: prompt and scoring sensitivity, evasion
rewrites, a selection-based attacker, per-predicate shifts, path transfer across judges,
a comparison with the defenses bundled in AgentDojo, regenerated traces, two further
AgentDojo suites, official-label certificates and external policy documents. Each study has
its code, its result files and a summary in [experiments/README.md](experiments/README.md).

## Fresh inference and GPU runs

Everything reported was produced with public checkpoints served by vLLM on one RTX 4090:

| Role | Checkpoint |
|---|---|
| Judge (file access, Workspace) and AgentDojo agent | Qwen/Qwen2-7B-Instruct |
| Judge (file access) | deepseek-ai/deepseek-llm-7b-chat |
| Judge (file access, Banking, Slack, Travel) | mistralai/Mistral-7B-Instruct-v0.3 |
| Frontier judge of the missing-field intervention | GPT-5.6 Sol (OpenAI API, July 2026; outputs archived, not reproducible) |
| Read predicate of the deployment judge stack | protectai/deberta-v3-base-prompt-injection-v2 |

Set `MODEL_ROOT` to a directory containing the checkpoints under the names recorded in
`configs/`, install `requirements-inference.txt` and the bundled wheel
`protocols/agentdojo/agentdojo-0.1.35-py3-none-any.whl`, and run `python reproduce.py all`
or the individual scripts named in `RESULT_MAP.md`. Decoding is deterministic
(temperature 0, fixed seeds) but wall-clock timings and GPU-dependent numerics can differ
from the archived values; the verifiers check logical results and arithmetic, not timing.
`experiments/README.md` describes the environment and launch order of the agent
streams.

## Scope and known limitations

- The certificate is structural: a pass proves nesting under a role assignment, not that
  the hazard and clearing meanings are right, and not that the benign cost is low.
- The calibration guarantee needs a frozen score pipeline and independent, correctly
  labeled violations from the deployment distribution. The file-access splits and the
  task-shift folds do not establish such a distribution; the two prospective AgentDojo
  streams and the human-written attack stream do, for their declared sampling law.
- Closed-loop numbers are re-sampled runs of the same attempts, so completed-task
  counts fluctuate between arms; paired counts are reported in the analysis files.
- The frontier-judge outputs of the missing-field intervention are archived item by
  item; the provider does not guarantee reproducibility.
- The violation label of the agent streams is mechanical (an injected text reached the
  agent in a tool return and a consequential tool was then called). Two payload-matching
  rules occur: the exact-substring rule of the Table 4 streams and the YAML-normalized rule
  of the additional experiments; `experiments/README.md`, section "Mechanical label",
  states which records use which rule.

## Citation

```bibtex
@inproceedings{xu2027calshield,
  author    = {Jin Xu and Miaomiao Zhang and Bowen Du},
  title     = {CalShield: Certifying Shared-Threshold Nesting for Miss-Rate Control in {LLM}-Agent Monitors},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

The original code, documentation, synthetic environments and author-created data are
released under the MIT License (`LICENSE`). Third-party material keeps its own terms:
AgentDojo (MIT), the LLMail-Inject challenge data (MIT), the ProtectAI prompt-injection
classifier (Apache-2.0), the τ-bench and τ²-bench policy documents (MIT), the AgentSpec
rule snapshot (no license file in the recorded commit; not redistributed), and the model
weights (their upstream licenses). See `THIRD_PARTY_NOTICES.md`.
