# Clean Analysis Summary V2

## Leakage
wheat: lag-only target_chg1, non-current-year change diagnostic, missing lag2 behavior, predictor exclusions, and lagged spatial features passed.
corn: lag-only target_chg1, non-current-year change diagnostic, missing lag2 behavior, predictor exclusions, and lagged spatial features passed.
chickpea: lag-only target_chg1, non-current-year change diagnostic, missing lag2 behavior, predictor exclusions, and lagged spatial features passed.
potato: lag-only target_chg1, non-current-year change diagnostic, missing lag2 behavior, predictor exclusions, and lagged spatial features passed.
Temporal CV folds passed: every train_end_year is earlier than test_year.
Holdout checks passed: every fitted model trains only on years before the holdout window.
Old leakage confirmed from git HEAD:analysis_outputs/engineered_dataset_snapshot.csv: wheat wheat_chg1: current_match=0.950, past_match=0.000, missing_lag2_with_change=51; corn corn_chg1: current_match=0.950, past_match=0.000, missing_lag2_with_change=51; chickpea chickpea_chg1: current_match=0.950, past_match=0.029, missing_lag2_with_change=51; potato potato_chg1: current_match=0.950, past_match=0.018, missing_lag2_with_change=51
Spatial KNN means use neighbor target_lag1 values keyed to target year t, therefore yield_{j,t-1}.

V2 prevents leakage by excluding all current-year crop yield columns from predictors, using only target-specific lagged features, and computing spatial KNN means from neighboring yield at t-1.

## Package and importance status
XGBoost available after setup: True. LightGBM available after setup: True. SHAP available after setup: True. See package_availability_report.txt and feature_importance_method_report.txt.

## Best overall models
| crop | feature_block | model | r2 | rmse | mae | smape |
| --- | --- | --- | --- | --- | --- | --- |
| chickpea | Basic + Lag + Spatial | Linear Regression | 0.6444 | 22.3 | 15.78 | 12.82 |
| corn | Basic + Lag + Spatial | Random Forest | 0.8373 | 123 | 84.45 | 15.13 |
| potato | Basic | Naive lag-1 | 0.8912 | 301.6 | 187 | 7.088 |
| wheat | Basic + Lag | ElasticNet | 0.743 | 41.07 | 32.36 | 12.54 |

## Best non-naive models
| crop | feature_block | model | r2 | rmse | mae | smape |
| --- | --- | --- | --- | --- | --- | --- |
| chickpea | Basic + Lag + Spatial | Linear Regression | 0.6444 | 22.3 | 15.78 | 12.82 |
| corn | Basic + Lag + Spatial | Random Forest | 0.8373 | 123 | 84.45 | 15.13 |
| potato | Full | ElasticNet | 0.8836 | 312.1 | 209.2 | 8.099 |
| wheat | Basic + Lag | ElasticNet | 0.743 | 41.07 | 32.36 | 12.54 |

## 2022-2023 holdout
| crop | best_overall_model | best_non_naive_model | selected_feature_block | model_r2 | model_rmse | model_mae | model_smape | naive_lag1_r2 | naive_lag1_rmse | naive_lag1_mae | naive_lag1_smape | rmse_model_minus_naive | mae_model_minus_naive | r2_model_minus_naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chickpea | Linear Regression | Linear Regression | Basic + Lag + Spatial | 0.608 | 24.21 | 17.25 | 13.75 | 0.5255 | 26.64 | 19.18 | 16.18 | -2.425 | -1.922 | 0.08246 |
| corn | Random Forest | Random Forest | Basic + Lag + Spatial | 0.7917 | 146.8 | 103.3 | 17.42 | 0.7798 | 150.9 | 98.67 | 16.6 | -4.127 | 4.654 | 0.01188 |
| potato | Naive lag-1 | ElasticNet | Full | 0.9062 | 287.9 | 195.9 | 7.896 | 0.8934 | 307 | 183 | 7.081 | -19.06 | 12.87 | 0.01283 |
| wheat | ElasticNet | ElasticNet | Basic + Lag | 0.5153 | 56.17 | 43.22 | 15.56 | 0.2653 | 69.15 | 53.15 | 20.03 | -12.98 | -9.925 | 0.25 |

## Manuscript interpretation
Best non-naive improves over naive by 2022-2023 RMSE for: chickpea, corn, potato, wheat.
Improvement is modest, metric-dependent, or absent for: none by RMSE; inspect MAE/sMAPE differences before making broad superiority claims.
Leakage-free results should replace the older high-R² narrative. The manuscript should distinguish best overall performance from best fitted ML performance and explicitly benchmark against lag-1 persistence.

## Sensitivity summaries
Spatial k sensitivity RMSE ranges by crop:
| crop | min | max |
| --- | --- | --- |
| chickpea | 24.21 | 24.48 |
| corn | 145.9 | 146.8 |
| potato | 287 | 287.9 |
| wheat | 56.17 | 56.17 |
Year-removed and alternative holdout results are saved as CSVs and figures; use them to discuss temporal variability rather than reporting a single optimistic window.