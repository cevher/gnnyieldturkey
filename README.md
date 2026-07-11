# Annual Province-Level Crop-Yield Prediction in Türkiye

This repository contains the data-processing, modelling, validation, sensitivity-analysis, and interpretation code used for the manuscript:

**Annual province-level crop-yield prediction in Türkiye: Chronological validation and persistence benchmarking**

The analysis evaluates annual province-level yield prediction for **wheat, corn, chickpea, and potato** using a balanced panel of **51 provinces** covering **2004–2023**.

## Study scope

The framework combines:

- climate variables;
- fertilizer inputs;
- macroeconomic indicators;
- geographic descriptors;
- strictly lagged yield-derived variables;
- lagged k-nearest-neighbor yield summaries; and
- selected climate–fertilizer interaction terms.

The study is designed as a **temporally ordered annual prediction exercise**. Because annual climate, fertilizer, and macroeconomic covariates are matched to the target year, the results should **not** be interpreted as strict pre-season forecasts.

## Recommended analysis script

Use:

```bash
python revision_clean_analysis_v2.py
```

`revision_clean_analysis_v2.py` imports functions from `revision_clean_analysis.py`, so both files must remain in the same directory.

Run the script from the repository root, where the input workbook is located:

```text
Veriler_old.xlsx
```

The analysis reads the worksheet:

```text
Sayfa1
```

## Installation

A clean virtual environment is recommended.

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install numpy pandas scipy matplotlib openpyxl scikit-learn xgboost lightgbm shap
python revision_clean_analysis_v2.py
```

### macOS/Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install numpy pandas scipy matplotlib openpyxl scikit-learn xgboost lightgbm shap
python revision_clean_analysis_v2.py
```

The analysis was developed and tested with:

- Python 3.13.5
- Scikit-learn 1.8.0
- XGBoost 3.3.0
- LightGBM 4.6.0

A fixed random seed of **42** is used wherever applicable.

## Data structure

The raw workbook contains annual province-level observations for 2004–2023. Province names are normalized before analysis; in particular, the source label `ANTAKYA` is standardized to `HATAY`.

After lag construction, the common usable modelling period begins in **2007**.

The balanced panel contains:

- 51 provinces
- 20 original years
- 4 crop-yield targets
- 1,020 province-year rows in the raw analytical workbook

The complete province audit is written to:

```text
analysis_outputs_clean_v2/data_audit_summary.txt
```

## Predictor timing and leakage control

For target crop \(c\), province \(i\), and target year \(t\), the analysis excludes all current-year crop-yield columns from the predictor matrix.

Yield-derived predictors use only previously observed values:

- lag-1 yield: \(y_{i,t-1}^{(c)}\)
- lag-2 yield: \(y_{i,t-2}^{(c)}\)
- three-year moving average: \(y_{i,t-1}^{(c)}, y_{i,t-2}^{(c)}, y_{i,t-3}^{(c)}\)
- lagged yield change: comparison of \(t-1\) with \(t-2\)
- spatial summary: neighboring-province yields at \(t-1\)

No contemporaneous focal-province or neighboring-province crop yield is used as a predictor.

Preprocessing is fitted separately within each training fold:

- numeric missing values are imputed using training-fold medians;
- Linear Regression and Elastic Net predictors are standardized;
- tree-based models use unscaled predictors;
- no logarithmic transformation, winsorization, automated outlier removal, or target-based filtering is applied.

## Models

The following fitted models are compared with a naive lag-1 persistence benchmark:

- Linear Regression
- Elastic Net
- Random Forest
- HistGradientBoosting
- XGBoost
- LightGBM

No data-driven grid search is used. Fixed model configurations are applied consistently across crops, predictor blocks, and temporal folds.

The crop-specific non-naive specification is selected using:

1. lowest mean expanding-window RMSE;
2. MAE as a secondary sorting criterion.

## Validation design

### Expanding-window temporal validation

The first validation fold trains on 2007–2016 and tests on 2017. The training period then expands by one year at each step:

```text
Train: 2007–2016 → Test: 2017
Train: 2007–2017 → Test: 2018
Train: 2007–2018 → Test: 2019
Train: 2007–2019 → Test: 2020
Train: 2007–2020 → Test: 2021
Train: 2007–2021 → Test: 2022
Train: 2007–2022 → Test: 2023
```

All preprocessing and model fitting are restricted to the training portion of each fold.

### Chronologically separated 2022–2023 evaluation window

For the latest-period evaluation, the selected crop-specific specification is refitted using observations available through 2021 and then applied to both 2022 and 2023.

The same procedure is also repeated for retrospective two-year evaluation windows:

- 2018–2019
- 2020–2021
- 2022–2023

A separate sensitivity analysis removes the year variable.

> Some output filenames retain the term `holdout` for continuity with the analysis pipeline. In the manuscript, these results are described as chronologically separated or retrospective evaluation windows.

## Nested feature-block comparison

Four nested predictor blocks are evaluated:

1. **Basic**  
   climate, fertilizer, macroeconomic, and geographic variables

2. **Basic + Lag**  
   Basic plus lag-1, lag-2, three-year moving average, and lagged yield change

3. **Basic + Lag + Spatial**  
   Basic + Lag plus the lagged neighborhood summary

4. **Full**  
   Basic + Lag + Spatial plus interaction terms

Within each feature block, the non-naive specification with the lowest mean cross-validated RMSE is retained. Therefore, this analysis represents the **best performance obtained within each nested feature block**, not a fixed-algorithm causal decomposition.

## Spatial feature

The neighborhood structure is constructed from province-centroid latitude and longitude using k-nearest neighbors.

Main setting:

```text
k = 5
```

Sensitivity settings:

```text
k = 3, 5, 7, 10
```

The spatial feature is the mean lag-1 yield of the selected neighboring provinces.

## Performance metrics

The following metrics are reported:

- R²
- RMSE
- MAE
- MAPE
- sMAPE

Comparisons are made primarily within crops because yield levels and variability differ substantially across crops.

## Statistical comparisons

Fold-wise RMSE and MAE differences are evaluated using the Wilcoxon signed-rank test.

Reported quantities include:

- paired mean differences;
- standardized paired-difference effect sizes;
- percentile bootstrap 95% confidence intervals based on 2,000 resamples.

Because only seven overlapping expanding-window folds are available and the same fold-level results are used for model ranking, inferential comparisons are treated as exploratory.

## Model interpretation

Selected specifications are refitted using observations available before 2022.

- Tree-based models: mean absolute SHAP values
- Linear Regression and Elastic Net: absolute standardized coefficients

Importance measures are interpreted within each crop and should not be compared numerically across crops.

## Output directory

The recommended script writes results to:

```text
analysis_outputs_clean_v2/
```

Important outputs include:

```text
clean_v2_all_cv_predictions.csv
clean_v2_cv_fold_metadata.csv
clean_v2_summary_main_model_comparison.csv
clean_v2_best_overall_model_per_target.csv
clean_v2_best_non_naive_model_per_target.csv
clean_v2_ablation_summary.csv
clean_v2_final_holdout_results.csv
clean_v2_final_holdout_predictions.csv
clean_v2_naive_holdout_benchmark.csv
clean_v2_alternative_holdout_results.csv
clean_v2_year_removed_sensitivity.csv
clean_v2_k_sensitivity.csv
clean_v2_best_vs_second_comparison.csv
clean_v2_best_non_naive_vs_naive_comparison.csv
clean_v2_statistical_significance_tests.csv
clean_v2_feature_importance_all_targets.csv
leakage_diagnostics.txt
data_audit_summary.txt
reproducibility_report.txt
feature_importance_method_report.txt
package_availability_report.txt
CLEAN_ANALYSIS_SUMMARY_V2.md
```

Figures are written to:

```text
analysis_outputs_clean_v2/figures/
```

Both PNG and SVG versions are generated when Matplotlib is available.

## Repository structure

```text
.
├── README.md
├── Veriler_old.xlsx
├── revision_clean_analysis.py
├── revision_clean_analysis_v2.py
├── included_provinces.csv
├── data_audit_summary.txt
└── analysis_outputs_clean_v2/
```

## Legacy files

The following notebooks belong to earlier development stages and are **not used to reproduce the revised manuscript results**:

```text
code.ipynb
new_trial_v1.ipynb
new_trial_v3.ipynb
```

The revised manuscript results should be reproduced only from:

```text
revision_clean_analysis.py
revision_clean_analysis_v2.py
Veriler_old.xlsx
```

Keeping legacy notebooks in a separate `legacy/` directory, or removing them from the public release, is recommended to prevent confusion.

## Reproducibility checklist

Before archiving a release, verify that:

- both Python scripts are present;
- `Veriler_old.xlsx` is in the repository root;
- the script runs from a clean environment;
- `analysis_outputs_clean_v2/` is regenerated successfully;
- package versions are recorded;
- figures correspond to the current manuscript;
- legacy notebooks are clearly marked or separated;
- no old analytical output is used as a modelling input.

## Authors

- Cevher Özden — Çukurova University
- Esma Uzan — Niğde Ömer Halisdemir University

## Citation

Until the article is formally published, please cite the manuscript as:

> Özden, C. and Uzan, E. *Annual province-level crop-yield prediction in Türkiye: Chronological validation and persistence benchmarking.* Manuscript under review.

Update this section with the final journal citation and DOI after publication.
