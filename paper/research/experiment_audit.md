# Phase 1 Experiment Audit

## CPI ARDL--FFNN benchmark evidence

- Data: 360 monthly observations, January 1995--December 2024.
- Target: monthly CPI inflation.
- Four exogenous inputs: broad money, WTI, policy rate, USD/VND.
- Split: 251 train, 55 validation, 54 test observations. Differencing leaves
  250 transformed training rows; common hold-back six yields 244 selection
  samples and 299 refit samples.
- Train-only transformations: target and policy rate in levels; broad money,
  WTI, and USD/VND first-differenced.
- Neural grid: hidden width {16,32,64}, tanh, learning rate
  {0.0003,0.001,0.003}, 100 epochs maximum, batch 32, patience 12, seeds
  {7,42,123,2024,2025}; no dropout or L2.
- Proposed winner by mean validation RMSE: 64 units, LR 0.003, 15 inputs,
  1,089 parameters. LagSpec: target 1--6; broad money 1--3; WTI 1;
  policy rate 1--3; USD/VND 1--2.

## Primary validation-selected results

| Model | Validation RMSE | Test RMSE mean (SD) | Test MAE | Test R2 |
|---|---:|---:|---:|---:|
| ARDL-HQIC | 0.5512 | 0.5211 (det.) | 0.3813 | 0.1392 |
| LSTM | 0.5104 | 0.5336 (0.0073) | 0.3890 | 0.0972 |
| VAR-NN | 0.5334 | 0.5543 (0.0202) | 0.4138 | 0.0250 |
| ARDL-guided FFNN | **0.4959** | 0.5916 (0.0768) | 0.4535 | -0.1244 |

The Proposed model wins validation but is last on the held-out test. This is
evidence of validation-selection instability, distribution shift, or both; it
is not evidence that ARDL guidance improves generalization.

Across all nine predeclared neural configurations (an exploratory sensitivity
summary, not the primary estimand), Proposed has mean test RMSE 0.5302 versus
0.5338 for LSTM, 0.5393 for ARDL's three IC configurations, and 0.5742 for
VAR-NN. The Proposed advantage over LSTM is only 0.0037 and has no paired
uncertainty/significance analysis. This cannot support a superiority claim.

## Earlier SARIMAX evidence and non-comparability

The successful `cpi-sarimax-02` run selects SARIMAX(1,0,0) with no seasonal ARMA
terms, exogenous lag one, and intercept. It reports validation RMSE 0.5667 and
test RMSE 0.5868. Eleven of fifteen candidates converged and were eligible.

These values must **not** be compared directly with the benchmark table:

- SARIMAX used eight exogenous variables; the benchmark used four.
- SARIMAX used raw level inputs (with train-fitted standardization and a
  constant `ppi_qoq` dropped); the benchmark used train-selected stationarity
  transformations.
- SARIMAX was run under a different software/runtime snapshot.
- The SARIMAX manifest says `expanding_refit_rolling_one_step`, but the code fits
  once and appends observed targets to the state without re-estimating
  parameters. The correct label is fixed-parameter rolling one-step state
  updating.

The dates and target are aligned, but that alone is insufficient for a fair
forecast comparison.

## Newly matched experiments (authorized after the initial audit)

Two isolated, non-VMD experiments were run with the audited four-variable CPI
panel, the same train-locked transformations, the same chronological split,
and exogenous information lagged by at least one month. Artifacts are stored in
`results/cpi-paper-additions/cpi-rank1-sarimax-01`.

### ARDL rank-1 FFNN ablation

The train-only ARDL filter's top aggregate-AIC combination is target lags 1--6,
broad-money lags 1--2, WTI lag 1, policy-rate lags 1--3, and USD/VND lags 1--5.
The ablation retained all nine width/learning-rate settings and five seeds,
external validation early stopping, frozen train-only MinMax scaling to
[-1,1], and fresh fixed-best-epoch train+validation refits. This required 45
selection fits and 45 refits.

Validation selected 64 hidden units and learning rate 0.003 (mean validation
RMSE 0.52481). Its locked test RMSE was 0.55034 (SD 0.01721 across seeds). The
corresponding wrapper-selected Proposed configuration also used 64 units and
learning rate 0.003, but obtained test RMSE 0.59155 (SD 0.07683). Thus the
16-LagSpec wrapper search worsened the primary locked-test result by 0.04121
RMSE relative to ARDL rank-1; it does not support an accuracy-improvement claim.

The best test configuration is not a valid primary selector. For sensitivity
only, the lowest test RMSE among the nine Proposed configurations was 0.51215,
whereas the lowest among rank-1 configurations was 0.53818. This reversal is
additional evidence that one validation block does not reliably rank neural
configurations; it must not be used for post-hoc reselection.

### Matched SARIMAX

All 15 declared SARIMAX candidates fitted successfully on the common panel.
Validation selected SARIMAX(1,1,1) with no seasonal ARMA or seasonal
differencing terms, a constant, and exogenous lag one. Validation RMSE was
0.54329. After refitting on train+validation, fixed-parameter rolling one-step
state updating produced test RMSE 0.54883, MAE 0.39900, and R2 0.04506.

### Revised primary comparison

| Validation-selected model | Test RMSE mean (SD) |
|---|---:|
| ARDL-HQIC | **0.52106** (det.) |
| LSTM | 0.53360 (0.0073) |
| Matched SARIMAX | 0.54883 (det.) |
| ARDL rank-1 FFNN | 0.55034 (0.0172) |
| VAR-NN | 0.55426 (0.0202) |
| 16-LagSpec wrapper FFNN | 0.59155 (0.0768) |

The empirical evidence now favors a negative-result framing: ARDL screening
produces a compact competitive FFNN input, but validation-driven wrapper search
over lag combinations does not generalize in this small-sample CPI case study.
The deterministic methods also outperform the selected neural wrapper.

## Scientific strengths

- Chronological train/validation/test separation and explicit test lock.
- All model inputs are lagged by at least one month.
- Stationarity decisions and scalers are based on train data only.
- Hyperparameters are selected by the mean validation score across five seeds,
  not by the best seed.
- Complete per-seed forecasts, configuration rankings, runtime, coverage, and
  hashes are retained.
- Negative test findings and sensitivity across all planned configurations are
  documented rather than hidden.

## Methodological weaknesses and threats

1. **Single dataset and 54 test origins.** External validity is weak.
2. **Repeated reuse of one validation block.** Sixteen LagSpecs x nine network
   configurations are selected on the same 55 months. This large wrapper search
   can overfit the validation period; the observed winner reversal is consistent
   with that risk.
3. **No direct ablation of guidance.** There is no matched FFNN with fixed/common
   lags, random lag sets, exhaustive search, or ARDL-only ranking without the
   wrapper. Therefore the benefit of ARDL screening is unidentified.
4. **No equal-budget search comparison.** Proposed has 765 fits versus 90 for
   VAR-NN and LSTM. Accuracy comparisons do not isolate the value of the search
   algorithm.
5. **No statistical forecast comparison.** There is no paired DM/HLN test or
   block-bootstrap interval on the common test dates.
6. **Vintage/release timing unverified.** Lagging by one month prevents direct
   contemporaneous leakage but does not prove that every monthly value was
   publicly available at the forecast origin.
7. **Feature selection evidence is incomplete.** Four variables were selected
   using economic relevance plus a train-only ridge proxy, but the selection
   runner/ranking is not included in the benchmark package.
8. **MAPE is unsuitable here.** Inflation is near zero, producing MAPE above
   100%; RMSE/MAE and a scaled error metric should be primary.
9. **Exact executable provenance is missing.** The benchmark runner/version is
   absent from tracked code, and current generic FFNN defaults conflict with the
   recorded run protocol.
10. **Structural break risk.** Test includes the COVID/inflation-shock period,
    whereas training ends in 2015 and validation in mid-2020. A regime-sensitive
    analysis is needed.

## Minimum missing experiments before a defensible IEEE submission

1. Re-run all comparators on the identical four-feature panel, transformations,
   split, information set, and test dates; add naïve seasonal/last-value and
   SARIMAX baselines.
2. Matched lag-selection ablation: ARDL-guided staged search vs fixed lag-6,
   random/budget-matched LagSpecs, rank-1 ARDL only, full Cartesian/exhaustive
   search where feasible, and a simple greedy/forward alternative.
3. Report accuracy--cost Pareto curves at search budgets {1,4,8,16,full}, with
   wall time and completed model fits.
4. Use nested rolling-origin validation inside the pre-test period; lock one
   configuration before touching the final test.
5. Add paired loss-differential inference on the common 54 dates using the
   Harvey--Leybourne--Newbold correction and a dependence-aware bootstrap as a
   robustness check. Treat power as limited.
6. Recover and version the exact benchmark runner, environment, dataset builder,
   and source-release audit.
7. Prefer at least one additional small-sample economic dataset or multiple
   rolling CPI forecast origins; one series is inadequate for broad claims.

