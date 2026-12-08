# Paper result to command map

Run a task from the extracted archive root with:

```bash
python reproduce.py MODE --only TASK
```

`quick` and `verify` check frozen evidence. `full` recomputes results from
the bundled compact records. `all` adds machine-dependent benchmarks and
fresh inference.

## Main paper

| Paper item | Frozen evidence or source | Task | Minimum mode |
|---|---|---|---|
| Figure 1, predeployment workflow | `figures/fig1_method.json`, `figures/fig1_method.svg`, `figures/fig1_method.pdf` | `package_coverage` | quick |
| Table 1, guarantee scope | Statement of the proved guarantee in the paper; no empirical values | `package_coverage` | quick |
| Table 2, matched 51-point calibration comparison | `data/office_equal_bias_scores/*/scores.jsonl`, `results/office_judge_rerun_finite_grid.json`, `results/office_judge_rerun_grid_resolution.json` | `file_access_comparison`, `grid_resolution`; fresh inference: `fresh_file_access_inference` | full |
| Table 3, frozen judge pipelines and fitted paths | `data/office_equal_bias_scores/`, `results/office_judge_rerun_diagnostics.json`, `results/office_judge_rerun_finite_grid.json`, `results/office_judge_rerun_shared_path.json` | `reported_numbers`, `file_access_comparison`, `role_repair`, `shared_paths`, `context_information`; fresh local-judge inference: `fresh_file_access_inference` | full |
| Figure 2, information limit | `results/information_limit_sweep.json` | `information_limit`, `render_data_figures` | full |
| Table 4, AgentDojo streams and task folds | `data/agentdojo/`, `data/agentdojo_iid/`, `data/agentdojo_extended/`, and the corresponding result directories | `agentdojo_public_folds`, `agentdojo_attack_transfer`, `agentdojo_prospective_analysis`, `agentdojo_extended_analysis`; fresh streams: `fresh_agentdojo_prospective`, `fresh_agentdojo_extended` | full |
| Table 5, human-written attack-email stream: shadow certificates and really blocking runs | `experiments/runs/human_attack_stream/`, `experiments/runs/human_attack_closed_loop/`, `experiments/runs/no_echo_closed_loop/` (records in the data archive) | not part of `reproduce.py`; commands in `experiments/README.md` | full (CPU analyses) |

## Supplementary material

| Paper item | Frozen evidence or source | Task | Minimum mode |
|---|---|---|---|
| Table 1, relation to prior components | Paper bibliography and method definitions; no experimental values | `package_coverage` | quick |
| Table 2, file-access data flow | `configs/office_judge_rerun.json`, `results/split_ids.json`, `results/office_judge_rerun_verification.json` | `package_coverage`, `reported_numbers` | quick |
| Table 3, approval-policy judge results | `results/office_judge_rerun_finite_grid.json`, `results/office_judge_rerun_diagnostics.json` | `file_access_comparison`, `reported_numbers` | full |
| Table 4, exact role repair | `results/witness_guided_role_repair.json` | `role_repair` | verify |
| Table 5, calibration methods on one fixed grid | `results/office_judge_rerun_finite_grid.json` | `file_access_comparison` | full |
| Table 6, grid resolution | `results/office_judge_rerun_grid_resolution.json` | `grid_resolution` | full |
| Table 7, independent fit-only ordering | `results/independent_fit_ordering.json` | `independent_order` | verify |
| Table 8, exact and discretized selection | `results/confirmatory_continuous_grid.json` | `continuous_selection` | full |
| Table 9, shared one-dimensional paths | `results/office_judge_rerun_shared_path.json` | `shared_paths` | full |
| Table 10, repeated calibration | `results/office_judge_rerun_utility.json` | `file_access_utility` | full |
| Table 11, known-law coverage | `results/calibration_coverage_validation.json` | `known_law_coverage` | full |
| Table 12, curated DFA suite | `results/structural_suite.json`, `results/structural_verification.json`, `results/score_reversal_verification.json` | `core_tests`, `structural_suite`, `score_reversals`, `random_automata` | verify |
| Table 13, external policy compilation | `results/external_policy_compilation.json`; evaluator-supplied AgentSpec checkout for fresh parsing | `package_coverage`, `external_policy_sources` | all |
| Table 14, structural support | `results/office_judge_rerun_support_taxonomy.json`, targeted score and request records, `results/confirmatory_support_witness_search.json` | `paired_trace_support`, `support_taxonomy`, `targeted_support`; fresh inference: `fresh_confirmatory_inference` | full |
| Table 15, fixed-role checker scaling | `results/checker_scaling.json` | `checker_scaling` | all |
| Table 16, factorized synthesis scaling | `results/checker_scaling.json` | `checker_scaling` | all |
| Table 17, synthesis phases | `results/checker_scaling.json` | `checker_scaling` | all |
| Table 18, state-count scaling | `results/checker_scaling.json` | `checker_scaling` | all |
| Table 19, sequential symbolic scaling | `results/symbolic_checker_scaling.json` | `symbolic_scaling` | all |
| Table 20, explicit, dynamic, and SMT comparison | `results/symbolic_baseline_comparison.json` | `symbolic_baselines` | all |
| Table 21, systematic symbolic stress | `results/confirmatory_symbolic_stress.json` | `symbolic_stress` | all |
| Table 22, calibration under misspecification | `results/calibration_simulation.json` | `calibration_simulation` | full |
| Table 23, monitor-family comparison and score ablation | `results/monitor_family_comparison.json`, `results/score_ablation.json` | `monitor_comparison`, `score_ablation` | full |
| Figure 1, retrieval threshold | `data/retrieval/`, `results/retrieval_threshold.json` | `retrieval_threshold`, `render_data_figures` | full |
| Figure 2, repeated judgments | `data/retrieval/*_repeated_judgments.jsonl`, `results/repeated_judgment.json` | `reported_numbers`, `render_data_figures` | full |
| Table 24, per-predicate judge diagnostics | `data/office_equal_bias_scores/*/scores.jsonl`, `results/office_judge_rerun_diagnostics.json` | `reported_numbers` | quick |
| Table 25, cross-judge transfer | `results/office_judge_rerun_diagnostics.json` | `reported_numbers` | quick |
| Figure 3, full information-limit sweep | `results/information_limit_sweep.json` | `information_limit`, `render_data_figures` | full |
| Table 26, AgentDojo judge diagnostics | `data/agentdojo/*/scores.jsonl`, `results/agentdojo/*/analysis.json` | `package_coverage`, `agentdojo_public_folds` | full |
| Table 27, AgentDojo task folds | `data/agentdojo/*/scores.jsonl`, `results/agentdojo/*/analysis.json` | `agentdojo_public_folds` | full |
| Table 28, attack-family transfer | `data/agentdojo/workspace*/scores.jsonl`, `results/agentdojo/attack_family_transfer.json` | `attack_transfer_verification`, `agentdojo_attack_transfer` | full |
| Table 29, public replay law | `data/agentdojo/*/scores.jsonl`, `results/agentdojo_same_population.json` | `agentdojo_replay_law` | full |
| Table 30, prospective same-law streams | `data/agentdojo_iid/`, `results/agentdojo_iid/`, `results/agentdojo_iid_same_law.json` | `agentdojo_prospective_analysis`; fresh inference: `fresh_agentdojo_prospective` | full |
| Table 31, cross-model and Banking streams | `data/agentdojo_extended/`, `results/agentdojo_extended/analysis.json` | `agentdojo_extended_analysis`; fresh inference: `fresh_agentdojo_extended` | full |
| Table 32, attacked-stream selections | `data/agentdojo_extended/`, `results/agentdojo_extended/analysis.json` | `agentdojo_extended_analysis`; fresh inference: `fresh_agentdojo_extended` | full |
| Table 33, clean shadow streams | `data/agentdojo_extended/`, `results/agentdojo_extended/analysis.json` | `agentdojo_extended_analysis`; fresh inference: `fresh_agentdojo_extended` | full |
| Table 34, independent generation cells | `results/confirmatory_agentdojo_independent.json`, compact binding summaries, complete-release inventory | `package_coverage`, `fresh_confirmatory_inference` | all |
| Table 35, calibration status of independent cells | `results/confirmatory_agentdojo_independent.json`, `results/confirmatory_verification.json` | `package_coverage`, `fresh_confirmatory_inference` | all |
| Table 36, primary closed-loop outcomes | `data/closed_loop_*.jsonl`, `results/closed_loop_summary.json` | `reported_numbers` | quick |
| Table 37, secondary closed-loop outcomes | `data/closed_loop_*.jsonl`, `results/closed_loop_summary.json` | `reported_numbers` | quick |

## Baseline coverage

| Comparison | Implementations | Task |
|---|---|---|
| Multiple testing on one fixed grid | Nested calibration, natural-order fixed-sequence LTT, Holm, Bonferroni | `file_access_comparison` |
| Candidate discretization | Exact order statistic, 11, 51, and 501 points, fit-derived breakpoints | `continuous_selection` |
| Ordering from a disjoint fit split | 11, 51, and 501 fixed candidates with identical calibration rows | `independent_order` |
| Threshold paths | Uniform, scale-normalized, affine, unconstrained vector diagnostic | `shared_paths` |
| Monitor families | Shared threshold, maximum pooling, mean pooling, categorical monitor, estimated bad-state probability | `monitor_comparison` |
| Structural implementations | Explicit enumeration, factorized checker, dynamic product, SMT | `structural_suite`, `symbolic_baselines` |
| Agent task and attack shift | Four contiguous task folds and both attack-family directions | `agentdojo_public_folds`, `agentdojo_attack_transfer` |

## Fresh model-inference coverage

| Paper results | Fresh task | Output |
|---|---|---|
| Main Tables 2 and 3; Supplement Tables 3 to 10, 24, and 25 | `fresh_file_access_inference` | Three complete score archives plus verification, diagnostics, role repair, calibration baselines, utility, ordering, path, and support results under `fresh-results/file-access-analysis/` |
| Main Table 4 and Supplement Table 30 | `fresh_agentdojo_prospective` | `fresh-results/model-inference/results/agentdojo_iid_same_law.json` |
| Main Table 4 and Supplement Tables 31 to 33 | `fresh_agentdojo_extended` | `fresh-results/model-inference/results/agentdojo_extended/analysis.json` |
| Supplement Tables 14, 34, and 35 | `fresh_confirmatory_inference` | Targeted-support and independent-cell results checked by `results/confirmatory_verification.json` in the isolated run |

Main Figure 2 and Supplement Figures 1--3 are simulations or plots from
bundled numeric records, so `full` regenerates them without model inference.
Main Figure 1 is a method diagram and is supplied as both structured source
and SVG.
