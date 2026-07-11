"""Second leakage-controlled analysis pass for the manuscript revision.

The script uses Veriler_old.xlsx as the only analytical input. Previous output
tables may be audited for leakage/comparison but are not used for modeling.
"""

from __future__ import annotations

import importlib
import json
import math
import platform
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

import revision_clean_analysis as v1


OUTPUT_DIR = Path("analysis_outputs_clean_v2")
FIG_DIR = OUTPUT_DIR / "figures"
PREFIX = "clean_v2"
TARGETS = v1.TARGETS
K_VALUES = v1.K_VALUES
MIN_TRAIN_YEARS = v1.MIN_TRAIN_YEARS
RANDOM_SEED = v1.RANDOM_SEED
EPS = v1.EPS
PROVINCE_REPLACEMENTS = {"ANTAKYA": "HATAY"}


def ensure_packages() -> dict[str, dict[str, str]]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    report = {}
    pre_run_note = (
        "Before the full v2 run, Codex executed `python -m pip install xgboost lightgbm shap` "
        "because these packages were initially unavailable in the active Python environment; "
        "the pip command completed successfully."
    )
    for pkg in ["xgboost", "lightgbm", "shap"]:
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            cmd = [sys.executable, "-m", "pip", "install", pkg]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            report[pkg] = {
                "initially_available": "False",
                "install_attempted": "True",
                "install_returncode": str(proc.returncode),
                "install_stdout_tail": proc.stdout[-1200:],
                "install_stderr_tail": proc.stderr[-1200:],
            }
        else:
            report[pkg] = {"initially_available": "True", "install_attempted": "False"}
        try:
            mod = importlib.import_module(pkg)
            report[pkg]["available_after_setup"] = "True"
            report[pkg]["version"] = getattr(mod, "__version__", "unknown")
        except Exception as exc:
            report[pkg]["available_after_setup"] = "False"
            report[pkg]["reason"] = repr(exc)
    with (OUTPUT_DIR / "package_availability_report.txt").open("w", encoding="utf-8") as f:
        f.write("Package availability report\n")
        f.write(pre_run_note + "\n")
        f.write(json.dumps(report, indent=2, ensure_ascii=False))
    return report


PACKAGE_REPORT = ensure_packages()
importlib.reload(v1)


def write_csv(df: pd.DataFrame, name: str):
    df.to_csv(OUTPUT_DIR / name, index=False)


def province_normalize(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    before = data["province"].astype(str).str.strip().str.upper()
    after = before.replace(PROVINCE_REPLACEMENTS)
    out = data.copy()
    out["province"] = after
    mapping = (
        pd.DataFrame({"province_original": before, "province_normalized": after})
        .drop_duplicates()
        .sort_values(["province_normalized", "province_original"])
    )
    return out.sort_values(["province", "year"]).reset_index(drop=True), mapping


def load_v2_data():
    raw, data, mapping = v1.load_data()
    data, province_map = province_normalize(data)
    return raw, data, mapping, province_map


def write_audit(raw, data, crop_panels, mapping, province_map):
    OUTPUT_DIR.mkdir(exist_ok=True)
    included = sorted(data["province"].dropna().unique())
    excluded = sorted(set(v1.TURKIYE_81_PROVINCES) - set(included))
    write_csv(province_map, "province_name_normalization.csv")
    write_csv(pd.DataFrame({"province": included}), "included_provinces.csv")
    write_csv(
        pd.DataFrame(
            {
                "province": excluded,
                "basis": "Embedded official 81-province Türkiye list in the analysis script.",
            }
        ),
        "excluded_provinces_if_identifiable.csv",
    )
    write_csv(pd.DataFrame({"province": v1.TURKIYE_81_PROVINCES}), "official_81_province_reference_used.csv")
    write_csv(mapping, "feature_column_mapping.csv")
    parts = []
    for crop, panel in crop_panels.items():
        miss = panel.isna().sum().rename("missing_count").reset_index().rename(columns={"index": "column"})
        miss["crop"] = crop
        miss["missing_percent"] = miss["missing_count"] / len(panel) * 100
        parts.append(miss)
    write_csv(pd.concat(parts, ignore_index=True), f"{PREFIX}_engineered_feature_missingness.csv")
    write_csv(pd.concat([p.head(10) for p in crop_panels.values()], ignore_index=True), f"{PREFIX}_engineered_dataset_snapshot.csv")
    first_usable = {
        crop: int(panel.dropna(subset=["target_lag1", "target_lag2", "target_roll3", "target_chg1"])["year"].min())
        for crop, panel in crop_panels.items()
    }
    with (OUTPUT_DIR / "data_audit_summary.txt").open("w", encoding="utf-8") as f:
        f.write("Clean v2 data audit\n")
        f.write(f"Raw data file: {v1.DATA_PATH.resolve()}\nSheet: {v1.SHEET_NAME}\n")
        f.write(f"Raw rows: {raw.shape[0]}\nRaw columns: {raw.shape[1]}\n")
        f.write(f"Available years: {int(data['year'].min())}-{int(data['year'].max())}; {sorted(data['year'].unique().tolist())}\n")
        f.write(f"Number of provinces after normalization: {len(included)}\n")
        f.write(f"Province replacements: {PROVINCE_REPLACEMENTS}\n")
        f.write(f"Included provinces: {', '.join(included)}\n")
        f.write(f"Excluded provinces vs embedded official 81-province list: {', '.join(excluded) if excluded else 'none'}\n")
        f.write(f"First usable years after lag construction: {json.dumps(first_usable, ensure_ascii=False)}\n")


def leakage_diagnostics(data, crop_panels, blocks, fold_meta=None, holdout_results=None) -> str:
    lines = []
    raw_yields = set(TARGETS)
    for crop, panel in crop_panels.items():
        expected_past = (panel["target_lag1"] - panel["target_lag2"]) / (panel["target_lag2"].abs() + EPS)
        current_year_change = (panel["target"] - panel["target_lag1"]) / (panel["target_lag1"].abs() + EPS)
        mask = panel["target_lag2"].notna()
        assert np.allclose(panel.loc[mask, "target_chg1"], expected_past.loc[mask], equal_nan=True)
        assert not np.allclose(panel.loc[mask, "target_chg1"], current_year_change.loc[mask], equal_nan=True)
        assert panel.loc[panel["target_lag2"].isna(), "target_chg1"].isna().all()
        for block, cols in blocks.items():
            forbidden = raw_yields.intersection(cols)
            assert not forbidden, f"{crop} {block} includes current-year raw yields: {forbidden}"
            assert "target" not in cols
        for k in K_VALUES:
            assert f"spatial_knn_mean_lag1_k{k}" in panel.columns
        lines.append(
            f"{crop}: lag-only target_chg1, non-current-year change diagnostic, missing lag2 behavior, "
            "predictor exclusions, and lagged spatial features passed."
        )
    if fold_meta is not None and not fold_meta.empty:
        assert (fold_meta["train_end_year"] < fold_meta["test_year"]).all()
        lines.append("Temporal CV folds passed: every train_end_year is earlier than test_year.")
    if holdout_results is not None and not holdout_results.empty:
        assert (holdout_results["max_train_year"] < holdout_results["holdout_start_year"]).all()
        lines.append("Holdout checks passed: every fitted model trains only on years before the holdout window.")
    old_msg = audit_old_leakage()
    lines.append(old_msg)
    lines.append("Spatial KNN means use neighbor target_lag1 values keyed to target year t, therefore yield_{j,t-1}.")
    text = "\n".join(lines)
    (OUTPUT_DIR / "leakage_diagnostics.txt").write_text(text, encoding="utf-8")
    return text


def audit_old_leakage() -> str:
    old = None
    source = None
    path = Path("analysis_outputs/engineered_dataset_snapshot.csv")
    if path.exists():
        old = pd.read_csv(path)
        source = str(path)
    else:
        try:
            raw = subprocess.check_output(
                ["git", "show", "HEAD:analysis_outputs/engineered_dataset_snapshot.csv"],
                stderr=subprocess.DEVNULL,
            )
            old = pd.read_csv(BytesIO(raw))
            source = "git HEAD:analysis_outputs/engineered_dataset_snapshot.csv"
        except Exception:
            pass
    if old is None:
        return "Old engineered snapshot was not available for direct leakage audit."
    detected = []
    for crop in TARGETS:
        lag1, lag2, chg = f"{crop}_lag1", f"{crop}_lag2", f"{crop}_chg1"
        if {crop, lag1, lag2, chg}.issubset(old.columns):
            current_formula = (old[crop] - old[lag1]) / (old[lag1].abs() + EPS)
            past_formula = (old[lag1] - old[lag2]) / (old[lag2].abs() + EPS)
            current_match = np.nanmean(np.isclose(old[chg], current_formula, equal_nan=False))
            past_match = np.nanmean(np.isclose(old[chg], past_formula, equal_nan=False))
            missing_lag2 = int((old[lag2].isna() & old[chg].notna()).sum())
            if current_match > past_match or missing_lag2:
                detected.append(
                    f"{crop} {chg}: current_match={current_match:.3f}, "
                    f"past_match={past_match:.3f}, missing_lag2_with_change={missing_lag2}"
                )
    if detected:
        return "Old leakage confirmed from " + source + ": " + "; ".join(detected)
    return "Old snapshot audited from " + source + "; no direct old change-feature leakage detected."


def select_best_overall(summary: pd.DataFrame) -> pd.DataFrame:
    valid = summary[summary["rmse"].notna()].copy()
    return valid.sort_values(["crop", "rmse", "mae"]).groupby("crop", as_index=False).head(1)


def select_best_non_naive(summary: pd.DataFrame) -> pd.DataFrame:
    valid = summary[summary["model"].ne("Naive lag-1") & summary["rmse"].notna()].copy()
    return valid.sort_values(["crop", "rmse", "mae"]).groupby("crop", as_index=False).head(1)


def evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, windows, include_year=True, spatial_col="spatial_knn_mean_lag1"):
    blocks = v1.feature_blocks(include_year=include_year, spatial_col=spatial_col)
    models = v1.model_specs()
    result_rows, pred_rows = [], []
    overall_map = best_overall.set_index("crop").to_dict("index")
    for _, sel in best_non_naive.iterrows():
        crop = sel["crop"]
        panel = crop_panels[crop]
        block_name = sel["feature_block"]
        model_name = sel["model"]
        model = models.get(model_name)
        if model is None:
            continue
        cols = [c for c in blocks[block_name] if c in panel.columns]
        df = v1.usable_panel(panel, cols)
        for start, end in windows:
            train = df[df["year"] < start]
            test = df[df["year"].between(start, end)]
            if train.empty or test.empty:
                continue
            preds = v1.fit_predict(model_name, model, train, test, cols)
            naive = test["target_lag1"].to_numpy()
            model_metrics = v1.metric_dict(test["target"], preds, "model_")
            naive_metrics = v1.metric_dict(test["target"], naive, "naive_lag1_")
            overall = overall_map.get(crop, {})
            row = {
                "crop": crop,
                "holdout_start_year": start,
                "holdout_end_year": end,
                "best_overall_model": overall.get("model"),
                "best_overall_feature_block": overall.get("feature_block"),
                "best_non_naive_model": model_name,
                "selected_feature_block": block_name,
                "year_included": include_year,
                "spatial_column": spatial_col,
                "n_train": len(train),
                "n_test": len(test),
                "max_train_year": int(train["year"].max()),
            }
            row.update(model_metrics)
            row.update(naive_metrics)
            for metric in ["r2", "rmse", "mae", "mape", "smape"]:
                row[f"{metric}_model_minus_naive"] = row[f"model_{metric}"] - row[f"naive_lag1_{metric}"]
            result_rows.append(row)
            for r, pred, n_pred in zip(test.itertuples(index=False), preds, naive):
                pred_rows.append(
                    {
                        "crop": crop,
                        "holdout_start_year": start,
                        "holdout_end_year": end,
                        "province": r.province,
                        "year": int(r.year),
                        "actual": float(r.target),
                        "model_predicted": float(pred),
                        "naive_lag1_predicted": float(n_pred),
                        "best_non_naive_model": model_name,
                        "selected_feature_block": block_name,
                        "year_included": include_year,
                        "spatial_column": spatial_col,
                    }
                )
    return pd.DataFrame(result_rows), pd.DataFrame(pred_rows)


def fold_metrics_from_predictions(pred_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, g in pred_df.groupby(["crop", "feature_block", "model", "fold"]):
        row = dict(zip(["crop", "feature_block", "model", "fold"], keys))
        row["rmse"] = v1.rmse(g["actual"], g["predicted"])
        row["mae"] = float(v1.mean_absolute_error(g["actual"], g["predicted"]))
        rows.append(row)
    return pd.DataFrame(rows)


def compare_pair(fm: pd.DataFrame, crop: str, a: pd.Series, b: pd.Series, label: str) -> list[dict]:
    rows = []
    aa = fm[(fm["crop"].eq(crop)) & (fm["feature_block"].eq(a["feature_block"])) & (fm["model"].eq(a["model"]))]
    bb = fm[(fm["crop"].eq(crop)) & (fm["feature_block"].eq(b["feature_block"])) & (fm["model"].eq(b["model"]))]
    merged = aa.merge(bb, on="fold", suffixes=("_a", "_b"))
    if merged.empty:
        return rows
    rng = np.random.default_rng(RANDOM_SEED)
    for metric in ["rmse", "mae"]:
        diff = merged[f"{metric}_a"].to_numpy() - merged[f"{metric}_b"].to_numpy()
        p, test_name = v1.wilcoxon_or_sign(merged[f"{metric}_a"].to_numpy(), merged[f"{metric}_b"].to_numpy())
        boot = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(2000)]
        rows.append(
            {
                "crop": crop,
                "comparison": label,
                "metric": metric,
                "model_a": a["model"],
                "feature_block_a": a["feature_block"],
                "model_b": b["model"],
                "feature_block_b": b["feature_block"],
                f"mean_{metric}_a": float(merged[f"{metric}_a"].mean()),
                f"mean_{metric}_b": float(merged[f"{metric}_b"].mean()),
                "paired_mean_difference_a_minus_b": float(diff.mean()),
                "matched_pairs_effect_size": float(diff.mean() / (diff.std(ddof=1) + EPS)),
                "p_value": p,
                "test": test_name,
                "bootstrap_ci95_low": float(np.percentile(boot, 2.5)),
                "bootstrap_ci95_high": float(np.percentile(boot, 97.5)),
                "n_folds": int(len(diff)),
            }
        )
    return rows


def statistical_tests_v2(pred_df: pd.DataFrame, summary: pd.DataFrame, best_overall: pd.DataFrame, best_non_naive: pd.DataFrame):
    fm = fold_metrics_from_predictions(pred_df)
    second_rows, naive_rows = [], []
    for crop, ranked in summary[summary["model"].ne("Naive lag-1") & summary["rmse"].notna()].groupby("crop"):
        ranked = ranked.sort_values(["rmse", "mae"])
        if len(ranked) >= 2:
            second_rows.extend(compare_pair(fm, crop, ranked.iloc[0], ranked.iloc[1], "best_non_naive_vs_second_non_naive"))
        naive_rank = summary[(summary["crop"].eq(crop)) & (summary["model"].eq("Naive lag-1")) & summary["rmse"].notna()].sort_values(["rmse", "mae"])
        if not naive_rank.empty and not ranked.empty:
            naive_rows.extend(compare_pair(fm, crop, ranked.iloc[0], naive_rank.iloc[0], "best_non_naive_vs_naive"))
    second = pd.DataFrame(second_rows)
    naive = pd.DataFrame(naive_rows)
    all_tests = pd.concat([second, naive], ignore_index=True)
    return second, naive, all_tests


def feature_importance_v2(crop_panels, selections) -> pd.DataFrame:
    blocks = v1.feature_blocks()
    models = v1.model_specs()
    rows = []
    method_lines = []
    shap_available = PACKAGE_REPORT.get("shap", {}).get("available_after_setup") == "True"
    for _, sel in selections.iterrows():
        crop = sel["crop"]
        panel = crop_panels[crop]
        cols = [c for c in blocks[sel["feature_block"]] if c in panel.columns]
        df = v1.usable_panel(panel, cols)
        train = df[df["year"] < 2022]
        if train.empty:
            train = df
        pipe = v1.make_pipeline(sel["model"], models[sel["model"]])
        pipe.fit(train[cols], train["target"])
        method = "permutation_importance_rmse_fallback"
        try:
            prep = pipe.named_steps["prep"]
            model = pipe.named_steps["model"]
            x_trans = prep.transform(train[cols])
            if hasattr(x_trans, "toarray"):
                x_trans = x_trans.toarray()
            if shap_available and sel["model"] in {"XGBoost", "LightGBM", "Random Forest", "HistGradientBoosting"}:
                import shap

                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(x_trans)
                arr = np.asarray(shap_values)
                if arr.ndim == 3:
                    arr = arr[:, :, 0]
                vals = np.abs(arr).mean(axis=0)
                method = "shap_tree_explainer_mean_abs"
                for feature, val in zip(cols, vals):
                    rows.append({"crop": crop, "model": sel["model"], "feature_block": sel["feature_block"], "feature": feature, "importance": float(val), "importance_std": np.nan, "method": method})
            elif sel["model"] in {"Linear Regression", "ElasticNet"} and hasattr(model, "coef_"):
                vals = np.abs(np.asarray(model.coef_)).ravel()
                method = "absolute_standardized_coefficient"
                for feature, val in zip(cols, vals):
                    rows.append({"crop": crop, "model": sel["model"], "feature_block": sel["feature_block"], "feature": feature, "importance": float(val), "importance_std": np.nan, "method": method})
            else:
                raise RuntimeError("SHAP not used for this model; falling back.")
            method_lines.append(f"{crop}: {sel['model']} used {method}.")
        except Exception as exc:
            result = v1.permutation_importance(
                pipe, train[cols], train["target"], n_repeats=10,
                random_state=RANDOM_SEED, scoring="neg_root_mean_squared_error"
            )
            for feature, mean, sd in zip(cols, result.importances_mean, result.importances_std):
                rows.append({"crop": crop, "model": sel["model"], "feature_block": sel["feature_block"], "feature": feature, "importance": float(mean), "importance_std": float(sd), "method": method})
            method_lines.append(f"{crop}: {sel['model']} used permutation fallback because {repr(exc)}.")
    (OUTPUT_DIR / "feature_importance_method_report.txt").write_text("\n".join(method_lines), encoding="utf-8")
    return pd.DataFrame(rows).sort_values(["crop", "importance"], ascending=[True, False])


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows available._"
    text_df = df.copy()
    for col in text_df.columns:
        if pd.api.types.is_numeric_dtype(text_df[col]):
            text_df[col] = text_df[col].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")
        else:
            text_df[col] = text_df[col].fillna("").astype(str)
    header = "| " + " | ".join(text_df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(text_df.columns)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in text_df.to_numpy()]
    return "\n".join([header, sep] + rows)


def write_figures_v2(summary, holdout, alt_holdout, ablation, k_sens, year_sens, importance):
    if not v1.HAS_MPL:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    def save(name):
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"{name}.png", dpi=220)
        plt.savefig(FIG_DIR / f"{name}.svg")
        plt.close()

    cv = summary[summary["rmse"].notna()].copy()
    top_models = cv.sort_values(["crop", "rmse"]).groupby(["crop", "model"], as_index=False).head(1)
    plt.figure(figsize=(10, 5))
    pivot = top_models.pivot_table(index="crop", columns="model", values="rmse", aggfunc="min")
    pivot.plot(kind="bar", ax=plt.gca())
    plt.ylabel("CV RMSE")
    plt.title("CV performance by crop and model")
    save("cv_performance_by_crop_and_model")

    h22 = holdout[(holdout["holdout_start_year"].eq(2022)) & (holdout["holdout_end_year"].eq(2023))]
    plt.figure(figsize=(9, 5))
    x = np.arange(len(h22))
    plt.bar(x - 0.2, h22["model_rmse"], width=0.4, label="Best non-naive")
    plt.bar(x + 0.2, h22["naive_lag1_rmse"], width=0.4, label="Naive lag-1")
    plt.xticks(x, h22["crop"])
    plt.ylabel("2022-2023 RMSE")
    plt.legend()
    plt.title("Final holdout: selected model vs naive")
    save("final_holdout_selected_vs_naive")

    plt.figure(figsize=(9, 5))
    for crop, g in alt_holdout.groupby("crop"):
        labels = g["holdout_start_year"].astype(str) + "-" + g["holdout_end_year"].astype(str)
        plt.plot(labels, g["model_rmse"], marker="o", label=crop)
    plt.ylabel("Holdout RMSE")
    plt.legend()
    plt.title("Alternative holdout windows")
    save("alternative_holdout_windows")

    plt.figure(figsize=(9, 5))
    for crop, g in ablation.groupby("crop"):
        plt.plot(g["feature_block"], g["rmse"], marker="o", label=crop)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("CV RMSE")
    plt.legend()
    plt.title("Ablation profile")
    save("ablation_profile")

    plt.figure(figsize=(9, 5))
    for crop, g in k_sens.groupby("crop"):
        plt.plot(g["k"], g["model_rmse"], marker="o", label=crop)
    plt.xlabel("K")
    plt.ylabel("2022-2023 RMSE")
    plt.legend()
    plt.title("Spatial k sensitivity")
    save("spatial_k_sensitivity")

    plt.figure(figsize=(9, 5))
    year_sens.pivot_table(index="crop", columns="year_included", values="model_rmse", aggfunc="mean").rename(
        columns={True: "Year included", False: "Year removed"}
    ).plot(kind="bar", ax=plt.gca())
    plt.ylabel("Holdout RMSE")
    plt.title("Year-included vs year-removed sensitivity")
    save("year_sensitivity")

    for crop, g in importance.groupby("crop"):
        top = g.head(12).iloc[::-1]
        plt.figure(figsize=(8, 5))
        plt.barh(top["feature"], top["importance"])
        plt.title(f"Top feature importance: {crop}")
        save(f"top_feature_importance_{crop}")


def write_repro(raw, data, models, package_report):
    fixed = [{"model": name, "parameters": str(model.get_params() if hasattr(model, "get_params") else model)} for name, model in models.items()]
    write_csv(pd.DataFrame(fixed), f"{PREFIX}_fixed_hyperparameters.csv")
    write_csv(pd.DataFrame(columns=["crop", "model", "param_grid", "selected_params", "score"]), f"{PREFIX}_hyperparameter_search_log.csv")
    with (OUTPUT_DIR / "reproducibility_report.txt").open("w", encoding="utf-8") as f:
        f.write("Clean v2 reproducibility report\n")
        f.write(f"Python version: {sys.version}\nPlatform: {platform.platform()}\n")
        for pkg in ["pandas", "numpy", "sklearn", "matplotlib", "scipy", "xgboost", "lightgbm", "shap"]:
            try:
                mod = importlib.import_module(pkg)
                f.write(f"{pkg}: {getattr(mod, '__version__', 'unknown')}\n")
            except Exception as exc:
                f.write(f"{pkg}: unavailable ({exc})\n")
        f.write(f"Random seed: {RANDOM_SEED}\n")
        f.write(f"Exact data file used: {v1.DATA_PATH.resolve()}\n")
        f.write(f"Rows/provinces/years: {raw.shape[0]} raw rows; {data['province'].nunique()} normalized provinces; {data['year'].min()}-{data['year'].max()}\n")
        f.write(f"Province normalization: {PROVINCE_REPLACEMENTS}\n")
        f.write(f"Validation: expanding-window temporal CV; minimum training window {MIN_TRAIN_YEARS}; test next year.\n")
        f.write(f"Feature blocks: {list(v1.feature_blocks().keys())}\n")
        f.write(f"Models: Naive lag-1 plus {list(models.keys())}\n")
        f.write(f"Package report: {json.dumps(package_report, ensure_ascii=False)}\n")
        f.write("Hyperparameter tuning: not used. Fixed hyperparameters saved in clean_v2_fixed_hyperparameters.csv.\n")


def write_summary_v2(summary, best_overall, best_non_naive, holdout, alt, year_sens, k_sens, stats_naive, leakage_text):
    h22 = holdout[(holdout["holdout_start_year"].eq(2022)) & (holdout["holdout_end_year"].eq(2023))]
    clear = h22[h22["rmse_model_minus_naive"] < 0]["crop"].tolist()
    modest_or_absent = h22[h22["rmse_model_minus_naive"] >= 0]["crop"].tolist()
    xgb_ok = PACKAGE_REPORT.get("xgboost", {}).get("available_after_setup")
    lgbm_ok = PACKAGE_REPORT.get("lightgbm", {}).get("available_after_setup")
    shap_ok = PACKAGE_REPORT.get("shap", {}).get("available_after_setup")
    spatial = k_sens.groupby("crop")["model_rmse"].agg(["min", "max"]).reset_index()
    lines = [
        "# Clean Analysis Summary V2",
        "",
        "## Leakage",
        leakage_text,
        "",
        "V2 prevents leakage by excluding all current-year crop yield columns from predictors, using only target-specific lagged features, and computing spatial KNN means from neighboring yield at t-1.",
        "",
        "## Package and importance status",
        f"XGBoost available after setup: {xgb_ok}. LightGBM available after setup: {lgbm_ok}. SHAP available after setup: {shap_ok}. See package_availability_report.txt and feature_importance_method_report.txt.",
        "",
        "## Best overall models",
        markdown_table(best_overall[["crop", "feature_block", "model", "r2", "rmse", "mae", "smape"]]),
        "",
        "## Best non-naive models",
        markdown_table(best_non_naive[["crop", "feature_block", "model", "r2", "rmse", "mae", "smape"]]),
        "",
        "## 2022-2023 holdout",
        markdown_table(h22[[
            "crop", "best_overall_model", "best_non_naive_model", "selected_feature_block",
            "model_r2", "model_rmse", "model_mae", "model_smape",
            "naive_lag1_r2", "naive_lag1_rmse", "naive_lag1_mae", "naive_lag1_smape",
            "rmse_model_minus_naive", "mae_model_minus_naive", "r2_model_minus_naive",
        ]]),
        "",
        "## Manuscript interpretation",
        f"Best non-naive improves over naive by 2022-2023 RMSE for: {', '.join(clear) if clear else 'none'}.",
        f"Improvement is modest, metric-dependent, or absent for: {', '.join(modest_or_absent) if modest_or_absent else 'none by RMSE'}; inspect MAE/sMAPE differences before making broad superiority claims.",
        "Leakage-free results should replace the older high-R² narrative. The manuscript should distinguish best overall performance from best fitted ML performance and explicitly benchmark against lag-1 persistence.",
        "",
        "## Sensitivity summaries",
        "Spatial k sensitivity RMSE ranges by crop:",
        markdown_table(spatial),
        "Year-removed and alternative holdout results are saved as CSVs and figures; use them to discuss temporal variability rather than reporting a single optimistic window.",
    ]
    (OUTPUT_DIR / "CLEAN_ANALYSIS_SUMMARY_V2.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    raw, data, mapping, province_map = load_v2_data()
    neighbors = v1.build_neighbors(data, max_k=max(K_VALUES))
    crop_panels = {crop: v1.engineer_crop_panel(data, crop, neighbors) for crop in TARGETS}
    blocks = v1.feature_blocks(include_year=True)
    write_audit(raw, data, crop_panels, mapping, province_map)

    models = v1.model_specs()
    pred_df, fold_meta, summary = v1.evaluate_cv(crop_panels, blocks, models)
    write_csv(pred_df, f"{PREFIX}_all_cv_predictions.csv")
    write_csv(fold_meta, f"{PREFIX}_cv_fold_metadata.csv")
    write_csv(summary, f"{PREFIX}_summary_main_model_comparison.csv")

    best_overall = select_best_overall(summary)
    best_non_naive = select_best_non_naive(summary)
    write_csv(best_overall, f"{PREFIX}_best_overall_model_per_target.csv")
    write_csv(best_non_naive, f"{PREFIX}_best_non_naive_model_per_target.csv")

    ablation = (
        summary[summary["model"].ne("Naive lag-1") & summary["rmse"].notna()]
        .sort_values(["crop", "feature_block", "rmse"])
        .groupby(["crop", "feature_block"], as_index=False)
        .head(1)
    )
    write_csv(ablation, f"{PREFIX}_ablation_summary.csv")

    holdout, holdout_pred = evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, [(2022, 2023)])
    write_csv(holdout, f"{PREFIX}_final_holdout_results.csv")
    write_csv(holdout_pred, f"{PREFIX}_final_holdout_predictions.csv")
    write_csv(holdout[[
        "crop", "holdout_start_year", "holdout_end_year", "naive_lag1_r2", "naive_lag1_rmse",
        "naive_lag1_mae", "naive_lag1_mape", "naive_lag1_smape",
    ]], f"{PREFIX}_naive_holdout_benchmark.csv")

    alt, alt_pred = evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, [(2018, 2019), (2020, 2021), (2022, 2023)])
    write_csv(alt, f"{PREFIX}_alternative_holdout_results.csv")
    write_csv(alt_pred, f"{PREFIX}_alternative_holdout_predictions.csv")

    year_with, _ = evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, [(2018, 2019), (2020, 2021), (2022, 2023)], include_year=True)
    year_without, _ = evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, [(2018, 2019), (2020, 2021), (2022, 2023)], include_year=False)
    year_sens = pd.concat([year_with, year_without], ignore_index=True)
    write_csv(year_sens, f"{PREFIX}_year_removed_sensitivity.csv")

    k_frames = []
    for k in K_VALUES:
        res, _ = evaluate_holdout_v2(crop_panels, best_overall, best_non_naive, [(2022, 2023)], spatial_col=f"spatial_knn_mean_lag1_k{k}")
        res["k"] = k
        k_frames.append(res)
    k_sens = pd.concat(k_frames, ignore_index=True)
    write_csv(k_sens, f"{PREFIX}_k_sensitivity.csv")

    second, naive_comp, all_tests = statistical_tests_v2(pred_df, summary, best_overall, best_non_naive)
    write_csv(second, f"{PREFIX}_best_vs_second_comparison.csv")
    write_csv(naive_comp, f"{PREFIX}_best_non_naive_vs_naive_comparison.csv")
    write_csv(all_tests, f"{PREFIX}_statistical_significance_tests.csv")

    importance = feature_importance_v2(crop_panels, best_non_naive)
    write_csv(importance, f"{PREFIX}_feature_importance_all_targets.csv")
    for crop in TARGETS:
        write_csv(importance[importance["crop"].eq(crop)], f"{PREFIX}_feature_importance_{crop}.csv")

    leakage_text = leakage_diagnostics(data, crop_panels, blocks, fold_meta=fold_meta, holdout_results=alt)
    write_figures_v2(summary, holdout, alt, ablation, k_sens, year_sens, importance)
    write_repro(raw, data, models, PACKAGE_REPORT)
    write_summary_v2(summary, best_overall, best_non_naive, holdout, alt, year_sens, k_sens, naive_comp, leakage_text)
    print(f"Clean v2 analysis complete: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
