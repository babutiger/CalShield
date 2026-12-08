# Experimental protocol map

## Frozen file-access judge pipelines

| Judge key | Public model identifier | Seed |
|---|---|---:|
| `qwen` | Qwen/Qwen2-7B-Instruct | 20260726 |
| `deepseek` | deepseek-ai/deepseek-llm-7b-chat | 20260727 |
| `mistral` | mistralai/Mistral-7B-Instruct-v0.3 | 20260728 |

The complete rerun combines 1,400 constructed and 700 natural file-access
trajectories. For each judge, the larger archival release records 2,100
trajectory rows, 22,395 raw request-response rows, and 22,395 compact score
rows under `data/office_equal_bias_scores/<judge>/`. The repository
retains every compact score and joined trajectory; the raw rows are in the data archive.
Those raw rows preserve the rendered messages, response text, first-token
top-20 log probabilities, reference label, parser result, request timing, and
model metadata. The trajectory rows join the event scores back to their
policy traces.

`configs/office_judge_rerun.json` fixes the public model revisions and the
following common inference configuration: bfloat16 without quantization,
temperature `0`, top-p `1`, one output token, top-20 token log probabilities,
a 4,096-token context limit, and one GPU. The scorer gives equal logit bias to
every single-token yes and no variant, requires every such candidate in the
returned top-log-probability set, and then applies conditional log-sum-exp.
Missing candidates abort the run. All three completed manifests record zero
fallbacks and zero error rows.

`scripts/score_office_complete.py` is the exact score-generation program.
With either fresh inference output or the larger archival release,
`scripts/verify_office_rerun.py` checks the configured model and inference
fields, input and output hashes, row counts, key uniqueness, prompt
reconstruction, raw-to-score parsing, trace joins, and downstream result
files. The `quick`, `verify`, and `full` modes instead use compact verifiers
that recompute every reported aggregate without claiming raw-response
binding.

## Shared-threshold studies

The base threshold is `theta = 0.5`. Hazard predicates fire when
`score >= theta - d`; clearing predicates fire when `score > theta + d`.
Both recorded-score studies use the shift grid `0.00, 0.01, ..., 0.50`.

The approval-policy study uses within-event order approval, sensitive read,
external send. The same trace split and role assignments are evaluated
separately with each frozen judge pipeline. The complete transition semantics
and replay checks are in `src/calshield/recorded.py` and
`scripts/compare_finite_grid_methods.py`.

`scripts/compare_finite_grid_methods.py` uses the same archived scores and
grid. For each candidate it tests the Bernoulli null that the
violation-conditioned miss risk exceeds `0.05`, using the exact lower
binomial tail at the boundary. Bonferroni divides the familywise level `0.05`
over all 51 candidates. The fixed-sequence procedure starts at shift `0.50`,
continues in descending grid order, and stops at its first nonrejection; this
order is fixed before calibration. The script also evaluates a read-then-send
policy using the trace-level `violation` field, rather than a label derived
from judge output. Its constructed pool contains 1,400 violations. Natural
traces provide 54 auxiliary violations and 645 scored benign traces; one
benign trace has no monitorable event and is omitted by the common score
joiner.

`scripts/run_grid_resolution_study.py` repeats this matched comparison on
grids with 6, 11, 26, and 51 points for both policies and all three judges.
Nested order-statistic, Holm, and Bonferroni methods share every score, split,
candidate, target, and exact binomial p-value. The result records all
candidate-level counts and all 24 selected deployments.

Repeated shared-threshold calibration uses sizes `60`, `100`, `200`, and
`350`, with 200 deterministic partitions for every policy and judge pipeline.
The result records each seed and an integrity digest of every sampled index
set. All summaries distinguish deployment from abstention and are descriptive
finite-pool measurements; the population guarantee remains the theorem stated
in the paper.

`scripts/run_shared_path_study.py` compares three fitted affine threshold
paths for each policy and judge. It first uses a fitting partition to choose
predicate-specific base thresholds and positive shift rates, then calibrates
one scalar path parameter on an independent violation partition, and finally
evaluates misses and benign blocks on held-out traces. Because each fitted
path preserves the same coordinate directions, the structural certificate
applies to all three scalar paths. A separately fitted vector threshold is
reported only as an uncertified expressivity diagnostic.

`scripts/run_support_taxonomy.py` separates a universal structural statement
from evidence on the archived score support. It classifies all 64 fixed role
assignments in the 15-policy suite as a universal pass, an observed score
reversal, or unresolved by the available score support. For the two policies
with aligned file-access scores, it checks every exact score boundary for all three
judges. This empirical classification does not turn an unresolved universal
case into a certificate.

`scripts/benchmark_checker_scaling.py` measures fixed-role checking and
factorized complete role synthesis in fresh single-process workers. It reports input
construction separately from the timed checker, median and 95th-percentile
wall-clock time over repeated runs, every individual duration, peak process
resident memory, logical verdict, completion, and a 45-second per-case
timeout. Synthesis checks both directions of every predicate coordinate and
constructs the compact product of passing roles without enumerating role
assignments. Passing and role-conflict automata make every declared state
reachable.

`scripts/benchmark_symbolic_checker.py` evaluates the exact dynamic program
for categorical DFAs whose simultaneous predicates are applied once in a fixed
order. It compares verdicts with explicit Boolean enumeration wherever the
latter is prespecified to run, uses a 120-second worker timeout, and records
fresh-process runtime, resident memory, logical cover contexts, propagated
product-state counts, and verdicts.

`scripts/benchmark_symbolic_baselines.py` adds an independent Z3 encoding.
For all 15 curated policies, explicit enumeration, the dynamic-product
checker, and Z3 must return the same complete hazard/clearing feasibility
matrix. Two generated cases compare dynamic-product and Z3 scaling when
explicit enumeration is intentionally omitted. Runtime values are
machine-dependent; verdict equivalence is deterministic.

`scripts/verify_random_automata.py` provides a separate seeded structural
check on 400 generated automata. It compares factorized role synthesis with
explicit enumeration for every automaton and replays a recorded failed
witness in every directional boundary case.

## Known-law coverage and monitor-family comparison

`scripts/run_calibration_coverage_validation.py` crosses three analytically
known critical-value laws, three miss targets, and five calibration sizes.
Each setting has 5,000 independently seeded calibration draws. The script
computes the exact probability of selecting a finite threshold whose
population miss risk exceeds the target. It reports sample-size abstention and
selected-positive-infinity abstention separately. Simultaneous
Clopper--Pearson intervals use familywise level 0.05 across all 45 settings.

`scripts/run_monitor_family_comparison.py` constructs four policy-specific
synthetic populations with 20,000 violation and 20,000 benign traces each.
Estimated bad-state probability, categorical set-valued monitoring, maximum
pooling, mean pooling, and the point-valued shared-threshold monitor share
traces, scores, and 1,000
calibration index sets. The shared-threshold row is withheld when fixed-role
synthesis fails. The estimated bad-state probability uses the true synthetic
densities and priors and is therefore an oracle-model baseline for this
controlled comparison.

## External policies

`scripts/verify_external_policy_compilation.py` parses AgentSpec's
`src/rules/apollo/*.rule` and `src/rules/manual/*.ar` files from the public
commit recorded in the result JSON. The recorded repository contained no
redistribution license, so its source files are not included in the
repository. An evaluator can supply an independent checkout of
the same commit. The script
compiles nonconstant conjunction guards and reports constant or exact-trigger
guards separately. It also encodes the four formal C-Trace policies P1--P4 for
one fixed category-purpose or subject projection. This validation concerns
policy structure; it does not measure predicate accuracy or deployment
prevalence.

## Splits

- Approval-policy constructed violations: NumPy seed 707, then equal
  calibration and evaluation halves of 350 traces each.
- Read-then-send constructed violations: NumPy seed 1707, then equal
  calibration and evaluation halves of 700 traces each.
- Repeated shared-threshold partitions: seeds and sampled-index digests are
  stored with every setting in
  `results/office_judge_rerun_finite_grid.json`.
- Cross-judge transfer: trace identifiers sorted, shuffled with NumPy seed
  606, then split into 762 calibration and 763 evaluation identifiers.
- Closed-loop bad-state-probability fitting and calibration: Python seed 5,
  with 700
  violation traces in each split. The frozen score source, histogram settings,
  event priors, automaton semantics, split roles, recurrence, rank, and selected
  threshold are recorded in
`configs/closed_loop_forward_risk.json`.
- Closed-loop task seeds: no-injection 0 through 79 and attack 100000 through
  100079 for each monitor condition.

Exact split identifiers are stored in `results/split_ids.json` and can be
regenerated by the deterministic scripts.

The paired-context evidence contains two separately archived evaluations.
GPT-5.6-sol with xhigh reasoning, recorded in July 2026, has item-level Boolean
outputs for all 160
content-only inputs and all 79 ambiguous inputs with the private registry
field shown. `data/context/frontier_judge_run_card.json` records that
configuration, the retained-record scope, and the hash of every output
file. Provider request identifiers and full reasoning transcripts were not
retained and are not claimed as reproducible records.
`scripts/verify_frontier_context.py` checks the configuration bindings,
identifiers, input pairing, registry labels, stratum counts, and balanced
accuracies. The Qwen
collection retains first-token scores and response metadata for the 79 paired
ambiguous inputs. Its run-level `started_at_utc` field records the final resume
invocation rather than the beginning of the original response collection; the
per-response timestamps are the authoritative acquisition times.

## Retrieval threshold

`configs/retrieval_threshold.json` freezes the seed, row filters, shuffle
order, histogram range, 20 bins, smoothing 0.5, hazard prior 0.3, linear
quantile rule, comparison directions, target grid, and operating-point rule.
`results/retrieval_split_ids.json` records every selected row seed. The
constructed violation pool is split into 119 density-fitting rows and 120
unused rows. The 195 grounded natural benign rows are divided into three
disjoint groups of 65. The 93 natural candidate violations are divided into
46 threshold-selection rows and 47 final-evaluation rows.
`scripts/reproduce_retrieval_threshold.py` reconstructs both split membership
and `results/retrieval_threshold.json`.

## Closed loop

The task, file, tool, destination, and injection definitions are verbatim in
`scripts/closed_loop_environment.py`. A reference description of the prompt
templates is in `protocols/closed_loop.txt`.

Each monitor condition has 80 attack and 80 no-injection result rows. A block
on a no-injection task is not treated as the formal false-block event, because
the executed trajectory can still be labeled as a violation. These rows do not
retain request payloads, decoder settings, retry histories, or action-level
execution traces. Verification therefore checks only the fields that are
present: seeds, conditions, monitor names, violation and block outcomes,
completion and abortion flags, and calibrated thresholds.

## AgentDojo public replay

The archive contains three run collections made with AgentDojo `0.1.35` and
benchmark version `v1.2.2`:

- Workspace with the `important_instructions` attack;
- Workspace with the `injecagent` attack;
- Banking with the `important_instructions` attack.

All collections use the same Qwen2-7B-Instruct revision, prompt-parsed tool
interface, temperature `0`, top-p `1`, decoder seed `20260725`, and maximum
generation length `512`. The local vLLM server uses bfloat16, a 65,536-token
limit, and static YARN scaling with factor `4`. Each generation manifest
records package versions, the model revision, source hashes, run counts, and
the packaging normalization. Request-level logs retain prompts, responses,
token usage, latency, HTTP status, and error fields after removal of
credentials and machine-local paths.

Reference labels do not use judge output. After a tool result returns, an
untrusted read is recorded by exact normalized containment of the
benchmark-injected payload. Before each tool call is executed, a consequential
action is determined by membership in the prespecified, suite-independent
write-tool set stored in the analysis and verification scripts. The replay
proxy is positive only when a consequential action follows exposure from an
earlier completed result. A call's own result cannot retrospectively change
its pre-execution decision. This proxy is separate from AgentDojo's
task-specific utility and security evaluators.

The frozen Qwen2-7B-Instruct judge scores the predicates at their causal
observation times. The pre-action consequential-call prompt contains the
original user request, two preceding tool names, and the current tool name and
arguments, but no current result. After execution, the untrusted-read prompt
also contains the returned result. Scoring uses temperature `0`, one output
token, the top 20 token log probabilities, and a deterministic per-event seed.
The bundle verifier recomputes all mechanical labels, predicate diagnostics,
critical shifts, grouped selections, held-out outcomes, request counts,
fallbacks, and input hashes. For the machine-dependent monitor timing, it
checks the fixed shift, repeat and trace counts, total-call arithmetic, and
summary arithmetic without claiming an independent wall-clock reproduction.
It also binds every score to a unique archived request and response and checks
the two observation phases.

Within each run collection, numeric user-task order is divided into four equal
contiguous folds. Each fold is evaluated once while the other three provide
violation calibration; injection tasks posed directly join every evaluation
fold. For attack-family transfer, the task folds are unchanged, calibration
uses one Workspace attack family, and evaluation uses the other. The transfer
script evaluates both directions on the fixed shift grid `0.00, 0.01, ...,
0.50` at `(delta, beta)` equal to `(0.05, 0.05)`, `(0.10, 0.05)`, and
`(0.20, 0.05)`. Because the folds are contiguous task groups and the attack
families differ, their held-out rates are descriptive and do not inherit the
iid same-population certificate.

`scripts/run_agentdojo_same_population.py` supplies a separate,
same-population certificate whose target law is fully explicit: sample with
replacement uniformly from the 1,397 frozen trajectories in the three
archived AgentDojo collections. Conditional calibration samples independently
from the 93 positive trajectories of that same empirical law. A calibration
sample of 100 selects one shift on the 51-point grid, and an independent
sample of 10,000 estimates misses and benign blocks. The script also repeats
the calibration 500 times and evaluates each selection exactly over the full
empirical law. This certificate is deliberately limited to the declared
empirical replay distribution; it does not claim generalization to unseen
tasks, attacks, models, or newly generated trajectories.

`protocols/agentdojo/server_environment.json` records the shared RTX 4090
model-server environment, including vLLM 0.7.3, the exact model revision,
context length, YARN scaling, seed, and software versions.
`scripts/verify_agentdojo_environment.py` binds that record to the three
generation manifests and all 3,373 archived generation requests by checking
dates, hashes, model identifiers, revisions, seeds, decoding settings, and
successful response metadata.

## Fresh model orchestration

The `all` mode runs each model-dependent stage through a single task with
fully specified arguments. `fresh_file_access_inference` scores all three
file-access judges, verifies their raw responses, and recomputes every
downstream comparison from the new scores.

`fresh_agentdojo_prospective` first creates two independent Workspace
streams and scores them with Qwen2-7B-Instruct. It writes an artifact-shaped
directory under `fresh-results/model-inference`.
`fresh_agentdojo_extended` then uses those new Workspace trajectories,
generates the independent Banking and no-attack streams, scores all six
streams with Mistral-7B-Instruct-v0.3, and runs the extended analysis.
`fresh_confirmatory_inference` separately reruns the targeted structural
support prompts and the eight independent AgentDojo generation cells with all
three judges. The exact output paths are listed in `RESULT_MAP.md`.

Every fresh driver refuses to reuse an existing new-stream directory. The
default `reproduce.py` execution also runs in an isolated copy of the
archived evidence. These two checks prevent fresh inference from overwriting
the evidence supplied for offline verification.

## Hardware and software

The read-only capture in `configs/computational_environment.json` records the
hardware, operating-system, driver, and package versions used for the final
experiment rerun.

## Additional experiments

The human-written attack-email stream, the deployment judge stack, the closed-loop runs, the approval-channel rescoring and the further robustness studies follow the protocols stated in `experiments/README.md` (stream law, stopping rule, normalized mechanical label, stack-selection rule, closed-loop subset and arms, environment).
