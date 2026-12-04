# Evidence Map

| Manuscript evidence | Source artifact | Verification |
|---|---|---|
| 360 monthly observations, dates and variables | `cpi-ardl-ffnn-benchmark-01/paper_dataset_summary.csv` | Row/date audit |
| 251/55/54 split | `paper_split_summary.csv` | Exact date coverage |
| Panel/source hashes | `source_audit.json` | SHA-256 retained |
| Neural grid and seeds | `all_config_settings.csv` | 9 configurations/model, 5 seeds |
| Per-seed metrics | `all_config_seed_metrics.csv` | Recomputed from forecasts in benchmark audit |
| Grid-average model metrics | `MEAN_ACROSS_CONFIGURATIONS.md` and `paper/tables/overall_accuracy.csv` | Two-stage equal-weight aggregation |
| Selected configurations | `configuration_ranking.csv` | Minimum mean validation RMSE |
| Fit counts/runtime | `efficiency_summary.csv` | Completed-fit audit |
| Rank-1 ablation | `results/cpi-paper-additions/cpi-rank1-sarimax-01` | 45 selection + 45 refits, complete forecasts |
| Matched SARIMAX | same additions directory | 15 candidates, common panel and dates |
| HLN/DM tests | `paper/tables/forecast_comparison_tests.csv` | 54 paired origin-level average losses |
| Rank stability | `paper/tables/rank_stability.csv` | Spearman and Kendall tests |
| Figures | `paper/figures/` | Generated only from listed CSV artifacts |

No number in the paper may be replaced by a best-test result after validation
selection. Configuration-grid summaries and validation-selected summaries are
labelled separately.
