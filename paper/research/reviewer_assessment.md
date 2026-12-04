# IEEE-Style Reviewer Assessment

## Summary judgment

The manuscript is complete as a scientific case study and is appropriately
cautious about negative results. Its strongest contribution is not a new
generic filter--wrapper concept, but a controlled demonstration that ARDL
screening can yield competitive neural inputs while a larger validation-driven
lag search can fail to generalize in a small macroeconomic sample.

## Strengths

- Code-faithful separation between ARDL screening and FFNN forecasting.
- Chronological split, lagged information set, train-only transformations, and
  five-seed neural reporting.
- All nine declared configurations are reported; the best test configuration
  is not substituted for the validation winner.
- Matched rank-1 and SARIMAX additions use the common panel and dates.
- Forecast-comparison inference uses paired origin losses and explicitly notes
  limited power.
- Negative wrapper result and reproducibility limitations are disclosed.

## Material weaknesses

1. One CPI dataset and 54 test origins limit external validity.
2. Training ends in 2015 while the test includes the post-2020 regime, making
   selection instability difficult to separate from distribution shift.
3. The primary grid-average estimand is descriptive and not a deployable
   single-model rule; baseline tuning budgets are asymmetric.
4. No real-time vintage/release audit supports a vintage-safe claim.
5. The exact original benchmark runner is absent from tracked source, although
   extensive artifacts and a new isolated addition runner are retained.
6. The supplied IEEE template archive is absent and LaTeX is unavailable in
   the environment, so page count and final typesetting remain unverified.

## Claim audit

- **Supported:** lowest observed equal-weight configuration-grid mean RMSE.
- **Supported:** wrapper-selected test result is worse than matched rank-1.
- **Supported with qualification:** practical validation/test rank instability.
- **Not supported:** universal or statistically significant superiority.
- **Not supported:** novelty of generic filter--wrapper neural selection.
- **Not supported:** real-time data-vintage availability.

## Readiness

Scientifically, the draft is defensible for a focused conference case study if
the venue accepts single-dataset evidence and the claims remain narrow. It is
not technically submission-ready until author metadata, venue/template policy,
LaTeX compilation, PDF inspection, and page-limit verification are completed.
