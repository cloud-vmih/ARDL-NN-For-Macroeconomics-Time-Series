# Research Decisions Log

## Fixed by the principal investigator

### D-001: Exclude VMD completely

- **Decision:** VMD will not appear in the method, title, experiments,
  ablations, contribution claims, or future work.
- **Rationale:** The research scope is ARDL-guided lag selection and optimization
  for neural forecasting.
- **Evidence:** Explicit principal-investigator instruction.
- **Alternatives considered:** None; non-negotiable.

### D-002: Evidence precedes manuscript production

- **Decision:** Complete repository/experiment and literature audits, then agree
  on direction and structure before writing LaTeX.
- **Rationale:** Avoid unsupported novelty and post-hoc storytelling.
- **Status:** Phase 1 and Phase 2 initial audits completed; discussion pending.

## Provisional collaborator recommendations (not yet approved)

### P-001: Use “ARDL-guided” rather than “hybrid ARDL--NN predictor”

- **Rationale:** ARDL ranks/selects lag blocks; only the FFNN produces the
  Proposed forecast.
- **Supporting evidence:** Code path and training audit.
- **Alternative:** “Two-stage econometric--neural framework,” provided the text
  explicitly defines ARDL as a filter.
- **Uncertainty:** Final terminology requires PI approval.

### P-002: Center the paper on accuracy--cost trade-offs, not superiority

- **Rationale:** The validation-selected Proposed model underperforms ARDL,
  LSTM, and VAR-NN on test, while its average across configurations is only
  marginally better than LSTM and lacks inference.
- **Alternative:** Accuracy-centered paper after new nested/budget-matched
  experiments demonstrate a robust effect.
- **Uncertainty:** Required experiments and compute budget are not approved.

### P-003: Do not combine current SARIMAX and benchmark metrics

- **Rationale:** Feature sets and preprocessing differ.
- **Alternative:** Re-run SARIMAX on the exact four-feature transformed panel and
  common protocol.
- **Uncertainty:** Awaiting permission to run matched experiments.

## Open decisions

1. Central contribution: predictive accuracy, search efficiency, or an explicit
   accuracy--cost Pareto analysis.
2. Whether to recover/rebuild the exact benchmark runner before further study.
3. Whether additional economic datasets and nested rolling-origin experiments
   are feasible.
4. Target IEEE venue and page limit.

## Approved in discussion round 1

### D-003: Direction C with accuracy as the primary emphasis

- **Decision:** Frame the study as an econometric filter--neural wrapper for
  multivariate lag selection, with forecasting accuracy as the primary outcome.
- **Rationale:** The completed CPI benchmark evaluates Proposed, VAR-NN, LSTM,
  and ARDL over a predeclared nine-configuration neural grid (and three ARDL IC
  choices) on a common dataset.
- **Qualification:** The nine-configuration comparison measures model and
  hyperparameter sensitivity; it does not by itself identify the causal benefit
  of ARDL guidance. A matched ARDL rank-1 ablation remains necessary.
- **Alternatives considered:** Efficiency-centered Direction B; rejected as the
  central framing, though runtime/search cost remains a secondary result.
- **Remaining uncertainty:** Exact hypothesis and acceptable result if Proposed
  does not outperform ARDL rank-1 on the locked test.

### D-004: Limit new model experiments to ARDL rank-1 and matched SARIMAX

- **Decision:** Rebuild only (i) an ARDL rank-1 FFNN ablation and (ii) SARIMAX
  under the common four-feature CPI protocol.
- **Rationale:** These are the minimum additions that directly test the value of
  the neural wrapper and add a strong statistical baseline without expanding the
  experimental matrix excessively.
- **Alternatives considered:** Random, greedy, exhaustive, and multi-budget lag
  searches; deferred.
- **Remaining uncertainty:** Whether rank-1 shares the same nine FFNN
  configurations/five seeds and how the single final winner is locked.

### D-005: CPI case study with reconstructed source provenance

- **Decision:** Keep CPI as the sole empirical dataset and reconstruct dataset
  provenance, primarily from FRED sources.
- **Rationale:** No second dataset is currently planned; source traceability is
  required for a defensible case study.
- **Qualification:** Reconstructed provenance must distinguish newly recovered
  evidence from contemporaneously saved evidence. Series IDs, observation
  frequency, units, transformations, retrieval date, release timing, and file
  hashes must be recorded. Vintage availability cannot be claimed unless ALFRED
  or another vintage source is actually verified.
- **Remaining uncertainty:** Exact sources for non-FRED/Vietnamese series and
  whether the benchmark panel can be reproduced byte-for-byte.

### D-006: Ten-page IEEE conference target

- **Decision:** Design the final manuscript for a 10-page IEEE conference limit.
- **Rationale:** Provides enough space for method, audit-quality experiments,
  ablation, limitations, and references.
- **Remaining uncertainty:** Specific conference/template bibliography policy
  and whether references count toward the ten pages.

## Approved in discussion round 2

### D-007: Operational definition of the ARDL rank-1 ablation

- **Decision:** Use exactly one lag combination: the ARDL candidate with the
  best aggregate IC rank/score under the same train-only filter. Retain the full
  nine FFNN configurations and five reporting seeds. Select width and learning
  rate by minimum mean validation RMSE across those seeds.
- **Rationale:** This holds the dataset, ARDL filter, neural grid, seeds,
  validation objective, and refit protocol fixed while removing only the
  16-LagSpec neural wrapper search.
- **Interpretation:** The comparison identifies the incremental value of wrapper
  search over ARDL rank-1, not the total value of ARDL guidance versus unguided
  lags.

### D-008: Matched SARIMAX preprocessing

- **Decision:** Use the same four-feature CPI panel and the same train-locked
  transformations for exogenous variables as Proposed. Allow SARIMAX orders
  \(d,D\) to model target integration according to the declared validation grid.
- **Rationale:** This preserves a common information set while allowing SARIMAX
  its native target dynamics.
- **Protocol:** Exogenous observations are available only through \(t-1\);
  orders are selected on validation; the selected model is refit on
  train+validation; test forecasts update state with observed targets without
  re-estimating parameters at each origin unless a different protocol is
  explicitly approved.

### O-001: Narrative under a negative primary result remains open

- **Decision status:** Deferred until ARDL rank-1 and matched SARIMAX results are
  available.
- **Constraint:** No best-test reselection, seed removal, or post-hoc change of
  primary estimand is permitted.
- **Possible outcomes:** superiority claim if supported; competitive-accuracy
  claim if differences are small/uncertain; or empirical negative finding if
  wrapper search does not generalize.

## Executed decisions and evidence

### D-009: ARDL rank-1 and matched SARIMAX completed

- **Decision:** Execute the two experiments defined in D-007 and D-008 without
  changing the legacy VMD implementation.
- **Evidence:** `results/cpi-paper-additions/cpi-rank1-sarimax-01`; complete
  45-seed/configuration rank-1 forecasts, 15-candidate SARIMAX validation
  search, manifests, hashes, and common-date forecasts are retained.
- **Result:** Rank-1 FFNN test RMSE is 0.55034 (SD 0.01721); matched SARIMAX
  test RMSE is 0.54883. The wrapper-selected Proposed result remains 0.59155
  (SD 0.07683).
- **Interpretation:** The wrapper has no observed primary accuracy benefit over
  ARDL rank-1 in this CPI experiment. The final scientific narrative remains
  subject to PI approval; test-based reselection is prohibited.

### D-010: Concise provenance presentation in the paper

- **Decision:** Describe CPI provenance concisely in the main paper, consistent
  with typical conference space constraints.
- **Rationale:** The manuscript targets ten pages and provenance is supporting,
  not the central methodological contribution.
- **Qualification:** Reproducibility records must still retain source/provider
  attribution, series identifiers where recoverable, transformations, dataset
  hash, and retrieval limitations. The paper must not claim vintage-safe data
  availability without verified release-vintage evidence.

## Final approval

### D-011: Research direction and manuscript plan approved

- **Decision:** Proceed with the full ten-page IEEE-style paper under Direction
  C, emphasizing configuration-grid accuracy and selection stability.
- **Approved framing:** ARDL-guided FFNN has the lowest observed average RMSE
  across the predefined neural grid, while the larger lag-combination wrapper
  does not improve the locked validation-selected test result over ARDL rank-1.
- **Primary estimand:** Equal-weight average of per-configuration, five-seed
  neural metrics. ARDL is summarized over three IC choices; validation-selected
  SARIMAX is reported as a single deterministic baseline.
- **Statistical language:** Report HLN-corrected DM tests and block-bootstrap
  intervals; do not claim statistical superiority when tests do not reject.
- **Approval evidence:** Explicit principal-investigator approval to begin the
  full IEEE LaTeX paper.

