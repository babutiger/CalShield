# Result authority

The manuscript's office-study tables and numerical claims use the fully
archived rerun. Its result files have the `office_judge_rerun_` prefix, their
sole authoritative raw inputs are under `data/office_equal_bias_scores/`, and
the complete-row verifier is `office_judge_rerun_verification.json`. The
result-file prefix names the study; it does not identify a second score source.

`CLAIM_ARTIFACT_MAP.json` gives the machine-readable mapping from each current
claim family to its result and verification files.

`witness_guided_role_repair.json` and `independent_fit_ordering.json` are the
authoritative structural-repair and fit-ordering results. Their fixed,
artifact-local protocol is
`protocols/structural_repair_and_ordering.md`.
