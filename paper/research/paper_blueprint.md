# Paper Blueprint

## Approved framing

**Working title:** ARDL-Guided Neural Forecasting for Small-Sample CPI Data:
Accuracy, Lag Optimization, and Selection Stability.

The paper evaluates an econometric filter--neural wrapper. ARDL supplies lag
screening scores; it is not a forecast-combination stage. The primary claim is
the lowest observed configuration-grid average RMSE, not statistical
superiority. The negative ablation result is a central finding.

## Claim chain

| RQ | Method | Experiment | Result | Permitted claim | Section |
|---|---|---|---|---|---|
| RQ1 | ARDL screen + FFNN | 9 configurations, 5 seeds | RMSE 0.5302 | Lowest observed grid-average RMSE | V-A |
| RQ1 | Matched baselines | ARDL, SARIMAX, LSTM, VAR-NN | 0.5393, 0.5488, 0.5338, 0.5742 | Competitive across declared plan | V-A |
| RQ2 | 16-spec wrapper | Rank-1 matched ablation | 0.5916 vs 0.5503 | Wrapper did not improve locked winner | V-C |
| RQ3 | Validation ranking | Nine configurations | rho=-0.467, p=0.205 | Practical rank instability; limited power | V-B |
| RQ1 | Paired origin losses | HLN DM + block bootstrap | all HLN p>0.05 | No statistical superiority claim | V-D |
| Cost | Fit audit | Completed model fits | 765 vs 90 rank-1 | Wrapper is materially more expensive | V-C |

## Ten-page allocation

1. Introduction: 1 page.
2. Related work: 1--1.25 pages.
3. Methodology: 2 pages.
4. Experimental setup: 1.25 pages.
5. Results and discussion: 2.5--3 pages.
6. Conclusion: 0.5 page.
7. References: remaining space, subject to venue policy.

## Figures and tables

- Fig. 1: code-faithful ARDL filter--wrapper--FFNN workflow (TikZ).
- Fig. 2: three test-RMSE configuration heatmaps from all seed metrics.
- Fig. 3: validation/test configuration scatter for selection stability.
- Fig. 4: common-date forecasts for validation-selected models.
- Table I: CPI variables, transformations, and split.
- Table II: declared model/training protocol.
- Table III: overall grid-average performance plus SARIMAX.
- Table IV: all nine ARDL--FFNN configurations.
- Table V: rank-1/wrapper accuracy and computational cost.
- Table VI: HLN DM and block-bootstrap results.

## Approval and remaining constraints

The PI approved the direction, contributions, experimental design, and paper
structure. Author names, affiliations, target venue, and funding remain
unverified; the draft uses anonymous review metadata. The supplied IEEE archive
was not found in the workspace, so the manuscript targets standard IEEEtran.
