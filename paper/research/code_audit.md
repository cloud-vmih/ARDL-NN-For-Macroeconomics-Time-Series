# Phase 1 Code Audit: ARDL-Guided FFNN (No VMD)

## Scope and evidence hierarchy

This audit excludes VMD. The relevant implementation is the no-VMD path in
`experiment_fixed.py`, with lag generation in `lag_selection.py`, lagged design
construction in `features.py`, and the Keras regressor in `models/ffnn.py`.
For the completed CPI benchmark, the run artifacts are authoritative when they
conflict with the current checkout. The exact benchmark runner is not present in
the tracked source: the artifact names pipeline `ardl-ffnn-benchmark`, while no
current or historical tracked file contains that entry point. This is a material
reproducibility limitation.

## Implemented forecasting problem

For monthly target \(y_t\) and exogenous series \(x_{j,t}\), a candidate lag
specification \(S\) creates

\[
z_t(S) = [y_{t-\ell}:\ell\in L_y,\;
          x_{j,t-k}:k\in L_j,\;j=1,\ldots,m].
\]

All forecast features use lags at least one. The FFNN estimates

\[
\hat y_t = b_2 + W_2\tanh(b_1 + W_1 z_t(S)),
\]

with one hidden layer in the CPI benchmark and a linear scalar output. Training
minimizes MSE with Adam. This is a nonlinear autoregressive distributed-lag
predictor whose input vector is guided by ARDL; it is not an additive,
residual-correction, or forecast-combination ARDL--NN hybrid.

## Reconstructed pipeline

1. **Load and split.** Data are sorted monthly and split chronologically into
   70% train, 15% validation, and 15% test.
2. **Stationarity screen.** ADF and KPSS are computed on train only. A series is
   kept in level only when ADF rejects a unit root and KPSS does not reject
   stationarity; otherwise first differences are applied to the full series.
3. **Target-lag selection.** `statsmodels.ardl_select_order` searches target
   lags up to six and exogenous orders up to six by an information criterion on
   train only. Lag 1 can be forced. In the CPI benchmark's Proposed winner, the
   retained target set is \(L_y=\{1,2,3,4,5,6\}\).
4. **Per-variable exogenous screening.** For every variable and maximum order
   \(q\in\{1,\ldots,6\}\), a separate ARDL is fit with the locked target lags and
   the cumulative block \(x_{j,t-1},\ldots,x_{j,t-q}\). AIC/BIC ranks these
   maximum orders; the top three per variable are retained. Thus the atomic
   decision is a cumulative lag block, not an arbitrary sparse subset of lags.
5. **Combination construction.** The Cartesian product of retained per-variable
   orders is ranked by the sum of their univariate ARDL IC scores. The `staged`
   rule keeps the all-rank-1 baseline, one-variable perturbations, and then the
   best remaining score combinations until `max_lag_specs=16`.
6. **Wrapper evaluation.** In the CPI benchmark, each of 16 LagSpecs is fit for
   every declared FFNN configuration and five seeds, then scored on the same
   fixed validation period. The winning LagSpec/configuration is determined by
   mean validation level RMSE across seeds.
7. **Epoch selection and refit.** External validation early stopping determines
   a best epoch per seed. A fresh model is then fit on train+validation for that
   fixed epoch, with the train-fitted MinMax scaler frozen.
8. **Forecasting.** One-step predictions at validation/test dates use observed
   target and exogenous history through \(t-1\). The test set is not used to
   choose LagSpec, architecture, learning rate, or epoch.
9. **Evaluation.** RMSE, MAE, MAPE, \(R^2\), and directional accuracy are
   reported. Neural metrics are computed per seed and summarized; the primary
   metric is not the mean-prediction ensemble metric.

## Answers to the technical investigation questions

1. Candidate target/exogenous maximum lags are 1--6.
2. ARDL estimates linear conditional-mean regressions solely to score/select
   target and cumulative exogenous lag blocks.
3. Target lags come from joint `ardl_select_order`; exogenous maximum orders are
   ranked within variable by IC.
4. Variable selection is not cleanly separate in the Proposed run: every one of
   the four preselected variables remains, while its lag-block length varies.
   Dataset-level feature selection happened earlier via a ridge proxy and
   economic relevance.
5. Candidate combinations are a budgeted staged subset of the Cartesian product
   of the top-three per-variable block orders.
6. ARDL screening uses AIC in the Proposed benchmark; wrapper/final selection
   uses mean validation RMSE across five seeds.
7. Proposed uses 720 selection fits (16 specs x 9 configurations x 5 seeds) and
   45 refits, 765 neural fits total. Internal ARDL regressions are not counted in
   the reported high-level fit total.
8. The final FFNN is freshly trained on train+validation for the validation-
   determined epoch, independently for each seed.
9. Forecasts are rolling one-step/teacher-forced with actual lagged history.
10. Metrics are computed over 55 validation and 54 test months.
11. ARDL and SARIMAX are deterministic conditional on software; FFNN is
    stochastic and evaluated over five seeds.
12. At origin \(t\), the design uses values dated through \(t-1\). Actual
    release/vintage availability has not been verified.

## Implementation fidelity warnings

- Current `models/ffnn.py` uses scaler range [0,1], `shuffle=False`, internal
  `validation_split`, and ReduceLROnPlateau. Benchmark artifacts record [-1,1],
  `shuffle=True`, an external validation set, no ReduceLR, and frozen scalers.
  Therefore the current generic no-VMD code cannot be cited as an exact
  executable reproduction of the benchmark without recovering the benchmark
  runner/version.
- The manifest contains legacy VMD configuration fields, but the audited
  Proposed pipeline has `uses_vmd=False`; these fields should not appear in the
  paper methodology.
- The benchmark's “ARDL--FFNN” label should be qualified as ARDL-guided input
  selection. ARDL coefficient forecasts are not passed into the FFNN.

