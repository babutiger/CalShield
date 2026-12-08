# Verification guide

This repository contains the reference checker, all 15 policy specifications,
frozen trace and score arrays, complete office-judge request and response
records, closed-loop result rows, exact scoring and environment sources, three
AgentDojo replay collections, a prospective two-stream AgentDojo study,
its matched Mistral judge rescore, a prospective Banking study, two no-attack
shadow streams,
reference prompt descriptions, split identifiers, and deterministic
verification scripts used by the paper.

For each of the three office judges, the archive contains all 2,100
trajectories, 22,395 raw request-response rows, and 22,395 compact score rows.
The raw rows preserve the rendered messages, raw model text, first-token top
log probabilities, parser result, reference label, timing, and public model
metadata. The manifests record the exact public revisions, inference
configuration, software environment, input and output digests, and zero
fallbacks. The verification script checks this lifecycle from the two input
trace files through the raw rows and compact scores to the reported analyses.

The closed-loop rows do not retain request-level decoder metadata or
action traces, so exact trajectory regeneration and independent verification
of those unrecorded settings are not claimed; the 800 archived rows are the
auditable outcome record for that separate descriptive study.

## Quick verification

First verify the unmodified archive contents from the archive root:

```bash
sha256sum -c MANIFEST.sha256
```

The reproduction scripts write their recomputed summaries into `results/`.
Run them from a disposable copy so that the archived evidence remains
unchanged. For example:

```bash
ARTIFACT_WORKDIR="$(mktemp -d)"
cp -a . "$ARTIFACT_WORKDIR/CalShield"
cd "$ARTIFACT_WORKDIR/CalShield"
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
# Set this to a directory containing qwen2-7b, deepseek-7b, and mistral-7b.
export MODEL_ROOT=/path/to/public-checkpoints
pytest -q
python scripts/generate_constructed_office_traces.py \
  --output data/constructed_office_traces.jsonl \
  --manifest results/constructed_office_generator_manifest.json \
  --overwrite
python scripts/verify_office_rerun.py
python scripts/analyze_office_rerun.py
python scripts/verify_structural_results.py
python scripts/verify_random_automata.py
python scripts/verify_score_reversals.py
python scripts/verify_witness_guided_role_repair.py
python scripts/verify_independent_fit_ordering.py
python scripts/run_paired_support_study.py
python scripts/compare_finite_grid_methods.py \
  --score-root data/office_equal_bias_scores \
  --output results/office_judge_rerun_finite_grid.json
python scripts/evaluate_utility_tradeoffs.py \
  --score-root data/office_equal_bias_scores \
  --output results/office_judge_rerun_utility.json
python scripts/run_grid_resolution_study.py \
  --score-root data/office_equal_bias_scores \
  --output results/office_judge_rerun_grid_resolution.json
python scripts/run_shared_path_study.py \
  --score-root data/office_equal_bias_scores \
  --output results/office_judge_rerun_shared_path.json
python scripts/run_support_taxonomy.py \
  --score-root data/office_equal_bias_scores \
  --output results/office_judge_rerun_support_taxonomy.json
python scripts/run_calibration_coverage_validation.py
python scripts/run_monitor_family_comparison.py
python scripts/benchmark_checker_scaling.py
python scripts/benchmark_symbolic_checker.py
python scripts/benchmark_symbolic_baselines.py
python scripts/reproduce_retrieval_threshold.py
python scripts/verify_frontier_context.py
python scripts/verify_reported_numbers.py
python scripts/run_agentdojo_same_population.py
python scripts/verify_agentdojo_iid_study.py \
  --artifact-root . \
  --tokenizer-path "$MODEL_ROOT/qwen2-7b"
python scripts/analyze_agentdojo_extended.py \
  --artifact-root . \
  --output results/agentdojo_extended/analysis.json
python scripts/verify_agentdojo_extended_study.py \
  --artifact-root . \
  --output results/agentdojo_extended/verification.json
python scripts/verify_agentdojo_environment.py
python scripts/verify_agentdojo_bundle.py \
  --artifact-root . --suite workspace --bundle-name workspace \
  --output results/agentdojo/workspace/verification.json
python scripts/verify_agentdojo_bundle.py \
  --artifact-root . --suite workspace --bundle-name workspace_injecagent \
  --output results/agentdojo/workspace_injecagent/verification.json
python scripts/verify_agentdojo_bundle.py \
  --artifact-root . --suite banking --bundle-name banking \
  --output results/agentdojo/banking/verification.json
python scripts/verify_agentdojo_attack_transfer.py \
  --artifact-root . \
  --output results/agentdojo/attack_family_transfer_verification.json
python scripts/verify_confirmatory_results.py
```

The constructed-trace command deterministically reproduces the archived
JSONL, including its retained duplicate draws, and records the declared
component-sampling protocol. The office rerun itself requires the three named
7B checkpoints and a GPU; its complete outputs are already archived.
`verify_office_rerun.py` validates every archived request and response without
calling a model. The remaining non-timing outputs are deterministic.
Wall-clock and memory fields in the checker and symbolic benchmarks, the
office monitor timing, and the AgentDojo monitor timing are machine-dependent.
The AgentDojo verifier checks archived timing arithmetic without rerunning the
clock. The initial manifest check authenticates the archived results; fresh
timing values are expected to depend on the machine. The scripts verify the
15-policy `6/6/3` outcome partition, factorized role synthesis, all 64 fixed
role assignments used as an independent small-suite oracle, all 52 failed
assignments and their Boolean and numeric two-shift replays, the
exact paired-support product on 84 exhaustive small instances and every
returned failure replay, the observed-support taxonomy, the real-score
polarity study for all three frozen judge pipelines, the 24-setting matched
grid-resolution study, the witness-guided approval-latch role repair, the
independent-fit ordering baseline, three fitted
shared affine paths, known-law calibration coverage, the matched
monitor-family comparison, repeated shared-threshold calibration, and
explicit, dynamic-product, and independent Z3 symbolic checking. They also
verify the retrieval-threshold
configuration and exact split memberships, the finite-grid
calibration ranks, the frozen forward-risk fitting configuration, the judge
diagnostics, the item-level paired-context frontier-judge result, and the
controlled closed-loop counts. The AgentDojo verifiers additionally reconstruct
all run rows, the mechanical causal replay proxy, judge diagnostics, grouped
calibration results, and both Workspace attack-family transfer directions.
They also reconstruct every event-and-predicate prompt with the recorded
judge tokenizer, verify its observation phase, truncation record, and
coordinate-derived request seed, and then bind it to one archived judge
request and response. Pre-action prompts cannot contain the current action's
unavailable result.
Their timing checks validate the archived payload's shift, repeat count,
trace count, total-call arithmetic, and summary arithmetic; they do not
reproduce machine-dependent wall-clock durations. The same-population
AgentDojo script independently calibrates and evaluates under the declared
empirical replay law and repeats calibration 500 times.

The prospective AgentDojo verifier checks two independently seeded
uniform-with-replacement streams from one frozen Workspace pipeline. It
reconstructs every raw mechanical read-then-consequential-action label, both
sampling sequences and stopping points, all generation and judge
request-response bindings, every critical value, the calibration rank and
shift, and the held-out counts and exact intervals. The calibrated target is
the declared mechanical outcome, not AgentDojo's official injection-success
field. Nonviolating evaluation rows remain attacked attempts and are not
benign-user traffic. The same Qwen2-7B checkpoint serves as agent and judge,
so the study does not establish independent-model validation. The exact
patched `local_llm.py` used at generation time is mapped separately from the
unmodified AgentDojo wheel member in
`protocols/agentdojo/iid_executed_source_map.json`.
Machine-specific prefixes in the prospective execution manifests and logs
are replaced by `${ARTIFACT_ROOT}`, `${MODEL_ROOT}`, `${AGENTDOJO_ENV}`, and
`${CALSHIELD_ENV}` in this release. This normalization changes no
requests, responses, labels, scores, seeds, outcomes, or source digests.

The extended prospective verifier checks the matched Mistral rescore of the
same Workspace trajectories, two independently sampled Banking streams, and
the two no-attack streams. It rehashes every indexed trajectory, verifies
generation and judge request bindings, checks the first-positive stopping
points and no-attack metadata, and recomputes the calibration shifts, held-out
counts, and exact intervals. The no-attack outcomes are shadow would-block
measurements from unblocked executions, not post-intervention utility.

The final verification command checks four additional confirmatory result
families without calling a model. Exact AgentDojo prompt reconstruction
requires `MODEL_ROOT` to point to the three named public checkpoints. The
command rehashes every recorded input, checks the
continuous-versus-grid study, binds each targeted structural score to its raw
judge request and response, verifies all eight independent AgentDojo
generation cells, and checks all 84 symbolic-scaling cases. The AgentDojo
analysis keeps official injection-goal success and the mechanical event proxy
as separate labels, and insufficient positive calibration samples remain
abstentions.

The manuscript's office-study claims use the equal-biased binary scoring
records under `data/office_equal_bias_scores/`. Result filenames retain the
`office_judge_rerun_` study prefix. `results/README.md` and
`results/CLAIM_ARTIFACT_MAP.json` state this evidence mapping explicitly.

The larger controlled simulations can be regenerated separately:

```bash
python scripts/run_calibration_simulation.py
python scripts/run_score_ablation.py
python scripts/run_information_limit_sweep.py
```

These simulations are deterministic but substantially slower than the quick
verification commands. `RESULT_MAP.md` maps each main and supplementary result
to its archived inputs, result file, and reproduction or verification command.

External-policy compilation uses the digest-pinned AgentSpec rule-source snapshot
included under `protocols/external/`:

```bash
python scripts/verify_external_policy_compilation.py
```

The command checks the snapshot digest, parses every declared Apollo and manual
rule, and reconstructs the four C-Trace policy projections encoded in the
verifier. Passing `--agentspec-dir` remains available to check an independent
checkout of the recorded public commit.

## Directory map

- `src/calshield/`: checker, synthesis, calibration, and forward-risk code.
- `configs/`: frozen run-specific fitting, threshold, and calibration
  configurations.
- `scripts/`: deterministic verification plus the exact score-generation and
  synthetic closed-loop environment sources.
- `data/`: frozen natural and constructed traces; complete raw, score, and
  trajectory records for three office judges; five closed-loop result arrays;
  three AgentDojo replay collections; two prospective AgentDojo streams;
  the matched cross-model rescore, Banking, and no-attack streams;
  paired-context inputs; and item-level outputs.
- `results/`: reported aggregate results, exact split identifiers, and
  independent calibration checks.
- `protocols/`: verbatim experimental prompts, AgentDojo source snapshots,
  and protocol descriptions.
- `RESULT_MAP.md`: paper-result to evidence and command map.
- `HYPERPARAMETERS.md`: complete parameter sweeps, final settings, and
  selection criteria.
- `MANIFEST.sha256`: complete digests of every archived file other than the
  manifest itself.
- `LICENSE`: MIT license for original artifact code and author-created data.
- `THIRD_PARTY_NOTICES.md`: upstream attributions and license boundaries.

All entities and credentials in the office environment are synthetic.
Absolute model-cache paths present in the raw execution environment were
normalized to public repository identifiers; scores, labels, events, seeds,
and outcomes were not changed.
