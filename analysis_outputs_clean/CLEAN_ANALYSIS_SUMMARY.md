# Clean Analysis Summary

## Leakage audit
wheat: target_chg1 formula, lag2 missingness, predictor exclusions, and lagged spatial features passed.
corn: target_chg1 formula, lag2 missingness, predictor exclusions, and lagged spatial features passed.
chickpea: target_chg1 formula, lag2 missingness, predictor exclusions, and lagged spatial features passed.
potato: target_chg1 formula, lag2 missingness, predictor exclusions, and lagged spatial features passed.
Old engineered snapshot audited from git HEAD; leakage detected in old change features.
wheat: wheat_chg1 matches current-year percentage change more than lag-only change (current_match=0.950, past_match=0.000); 51 rows have missing lag2 but non-missing change.
corn: corn_chg1 matches current-year percentage change more than lag-only change (current_match=0.950, past_match=0.000); 51 rows have missing lag2 but non-missing change.
chickpea: chickpea_chg1 matches current-year percentage change more than lag-only change (current_match=0.950, past_match=0.029); 51 rows have missing lag2 but non-missing change.
potato: potato_chg1 matches current-year percentage change more than lag-only change (current_match=0.950, past_match=0.018); 51 rows have missing lag2 but non-missing change.
Spatial KNN means are built from neighbor target_lag1 values keyed to the same target year, so they reference yield_{j,t-1}, not yield_{j,t}.

Clean engineering prevents leakage by excluding all raw current-year crop yield columns from predictors and using only target_lag1, target_lag2, target_roll3, target_chg1, and lagged neighbor means.

## Main CV results
| crop | feature_block | model | r2 | rmse | mae | smape |
| --- | --- | --- | --- | --- | --- | --- |
| chickpea | Basic + Lag + Spatial | Linear Regression | 0.6444 | 22.3 | 15.78 | 12.82 |
| chickpea | Basic + Lag | Linear Regression | 0.6442 | 22.32 | 15.88 | 12.93 |
| chickpea | Basic + Lag | ElasticNet | 0.6433 | 22.33 | 15.95 | 12.99 |
| corn | Basic + Lag + Spatial | Random Forest | 0.8363 | 123.3 | 84.73 | 15.19 |
| corn | Full | Random Forest | 0.8356 | 123.6 | 84.72 | 15.2 |
| corn | Basic + Lag | Random Forest | 0.8356 | 123.7 | 84.85 | 15.16 |
| potato | Full | ElasticNet | 0.8836 | 312.1 | 209.2 | 8.099 |
| potato | Basic + Lag | ElasticNet | 0.8834 | 312.5 | 210.5 | 8.179 |
| potato | Basic + Lag + Spatial | ElasticNet | 0.8826 | 313.5 | 210.8 | 8.17 |
| wheat | Basic + Lag | ElasticNet | 0.743 | 41.07 | 32.36 | 12.54 |
| wheat | Basic + Lag + Spatial | ElasticNet | 0.7428 | 41.14 | 32.23 | 12.49 |
| wheat | Full | ElasticNet | 0.739 | 41.69 | 32.75 | 12.63 |

## Main 2022-2023 holdout results
| crop | selected_model | selected_feature_block | model_r2 | model_rmse | model_mae | model_smape | naive_lag1_r2 | naive_lag1_rmse | naive_lag1_mae | rmse_model_minus_naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chickpea | Linear Regression | Basic + Lag + Spatial | 0.608 | 24.21 | 17.25 | 13.75 | 0.5255 | 26.64 | 19.18 | -2.425 |
| corn | Random Forest | Basic + Lag + Spatial | 0.7907 | 147.2 | 104 | 17.43 | 0.7798 | 150.9 | 98.67 | -3.766 |
| potato | ElasticNet | Full | 0.9062 | 287.9 | 195.9 | 7.896 | 0.8934 | 307 | 183 | -19.06 |
| wheat | ElasticNet | Basic + Lag | 0.5153 | 56.17 | 43.22 | 15.56 | 0.2653 | 69.15 | 53.15 | -12.98 |

## Interpretation
Negative RMSE/MAE differences mean the selected model improved over naive lag-1 persistence; positive differences mean naive persistence was better.
Spatial and year sensitivities are saved as CSVs and figures. Use these clean, leakage-controlled values to reframe the manuscript rather than preserving older high R² values.

## Output tables
See the CSV files in analysis_outputs_clean/ and figures in analysis_outputs_clean/figures/.