# Phase 2 Focused Literature Review

## Comparison matrix

| Work | Verified method/evidence | Relation to this project | Limitation for our claim |
|---|---|---|---|
| Pesaran, Shin, Smith (2001), JAE, DOI 10.1002/jae.616 | ARDL/ECM bounds testing for level relationships under uncertain I(0)/I(1) status | Canonical ARDL foundation | Primarily inference/cointegration, not neural input selection or forecast wrappers |
| Stoica & Selen (2004), IEEE SPM, DOI 10.1109/MSP.2004.1311138 | Review of information-criterion rules for discrete model-order selection | Supports IC-based lag/order screening | Does not establish that IC-ranked lags optimize nonlinear FFNN forecasts |
| Tang & Fishwick (1993), ORSA J. Computing, DOI 10.1287/ijoc.5.4.374 | Feedforward nets compared with Box--Jenkins over 16 series | Early basis for lagged-input FFNN forecasting | Univariate/older design; no ARDL-guided multivariate search |
| Zhang (2003), Neurocomputing, DOI 10.1016/S0925-2312(01)00702-0 | ARIMA models linear structure and ANN models residual nonlinear structure; forecasts are combined | Closest classical statistical--neural hybrid narrative | Our implementation does not model ARDL residuals or combine ARDL and NN forecasts |
| Luxhøj, Riis, Stensballe (1996), IJPE, DOI 10.1016/0925-5273(96)00039-4 | Three-stage econometric--NN sales forecaster with sequential filtering and averaged forecasts | Demonstrates older econometric--neural integration | Architecturally different; evidence is one firm and six-month evaluation |
| Crone & Kourentzes (2010), Neurocomputing, DOI 10.1016/j.neucom.2010.01.017 | Combined filter/wrapper selection, construction, transformation, and MLP specification | Closest conceptual prior: statistical filtering plus neural wrapper | Broad automated method; makes a blanket novelty claim for filter+wrapper unsafe |
| Peralta Donate et al. (2011), GECCO Companion, DOI 10.1145/2001858.2001950 | Evolutionary algorithm jointly selects time lags and time-lagged FFNN parameters | Direct precedent for combinatorial lag/NN optimization | Short conference paper and univariate setting, but it defeats claims that joint lag/NN search is new |
| Espinosa, Jiménez, Palma (2024), IEEE TNNLS, DOI 10.1109/TNNLS.2023.3234629 | Filter, wrapper, and surrogate-assisted multiobjective feature selection for deep models; time-series applications | Strong modern efficiency comparator and motivation for surrogate/budget-aware selection | More general/high-dimensional; not ARDL-specific |
| Markham & Ragsdale (1998), C&OR, DOI 10.1016/S0305-0548(97)00074-9 | Studies ANN vs regression under varying sample size/noise | Supports caution for small-sample neural claims | Simulation setting does not validate this CPI application |
| Bergmeir, Hyndman, Koo (2018), CSDA, DOI 10.1016/j.csda.2017.11.003 | Conditions under which ordinary K-fold CV is valid for autoregression | Supports careful dependence-aware evaluation | Does not justify random CV here; chronological rolling validation remains safer under nonstationarity |
| Diebold & Mariano (1995), JBES, DOI 10.1080/07350015.1995.10524599 | Tests equal predictive accuracy with dependent forecast errors and general loss | Appropriate paired forecast-comparison foundation | Asymptotic test can be unreliable with only 54 observations |
| Harvey, Leybourne, Newbold (1997), IJF, DOI 10.1016/S0169-2070(96)00719-4 | Finite-sample modifications for equal predictive MSE tests | Recommended correction for short test sample | Still limited power and sensitive to loss/dependence assumptions |

## Closest related methods

1. **Crone--Kourentzes filter/wrapper methodology** is the closest conceptual
   precedent. Our differentiator can only be the specific use of ARDL
   information criteria to rank multivariate cumulative lag blocks under an
   explicit search budget, not the generic idea of filter+wrapper selection.
2. **Peralta Donate et al.** is the closest direct lag/FFNN optimization prior.
   It uses evolutionary joint search; our possible contribution is a more
   interpretable econometric screen and deterministic budgeted construction for
   small multivariate economic samples.
3. **Zhang and Luxhøj et al.** are genuine hybrid statistical/econometric--NN
   systems. They show why our paper must avoid claiming a hybrid predictor: our
   ARDL is a selector, not a forecasting stage in the final model.
4. **Espinosa et al.** establishes that wrapper cost is a current research issue
   and that surrogate/filter hybrids are established. Any efficiency claim must
   be empirical and budget-matched.

## Candidate research gap

A defensible, deliberately narrow gap is:

> Limited evidence exists on whether interpretable ARDL information-criterion
> screening can provide a useful accuracy--cost trade-off for selecting target
> and exogenous lag blocks before fitting stochastic FFNNs in small-sample,
> multivariate economic forecasting under strict rolling-origin evaluation.

This is an empirical gap, not a claim that statistical filters, lag search,
econometric--neural combinations, or wrapper feature selection are new.

## Novelty risks

- “First ARDL--NN hybrid” is almost certainly indefensible and mismatches code.
- “Novel combinatorial lag optimization” is too strong without a formal new
  algorithm and comparisons to greedy/evolutionary/surrogate methods.
- “ARDL improves accuracy” is contradicted by the validation-selected CPI test
  result and currently lacks an identifying ablation.
- A single CPI panel cannot support general claims about multivariate economic
  forecasting.

## Recommended core references

- [Pesaran, Shin, and Smith (2001)](https://doi.org/10.1002/jae.616)
- [Stoica and Selen (2004)](https://doi.org/10.1109/MSP.2004.1311138)
- [Tang and Fishwick (1993)](https://doi.org/10.1287/ijoc.5.4.374)
- [Zhang (2003)](https://doi.org/10.1016/S0925-2312(01)00702-0)
- [Luxhøj, Riis, and Stensballe (1996)](https://doi.org/10.1016/0925-5273(96)00039-4)
- [Crone and Kourentzes (2010)](https://doi.org/10.1016/j.neucom.2010.01.017)
- [Peralta Donate et al. (2011)](https://doi.org/10.1145/2001858.2001950)
- [Espinosa, Jiménez, and Palma (2024)](https://doi.org/10.1109/TNNLS.2023.3234629)
- [Bergmeir, Hyndman, and Koo (2018)](https://doi.org/10.1016/j.csda.2017.11.003)
- [Diebold and Mariano (1995)](https://doi.org/10.1080/07350015.1995.10524599)
- [Harvey, Leybourne, and Newbold (1997)](https://doi.org/10.1016/S0169-2070(96)00719-4)

Full-text methodological details were available for Crone--Kourentzes,
Peralta Donate et al., Bergmeir et al., and Zhang via author/preprint copies.
For several publisher-restricted items, the matrix is limited to publisher
metadata and abstracts; no inaccessible full-text claims are attributed.

