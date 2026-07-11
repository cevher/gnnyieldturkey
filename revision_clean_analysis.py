"""Leakage-controlled province-level crop yield analysis.

This script rebuilds all requested outputs from the raw workbook only.
Old CSV outputs are not used as analytical inputs.
"""

from __future__ import annotations

import json
import math
import platform
import re
import subprocess
import sys
import warnings
from pathlib import Path

BUNDLED_SITE = Path(
    r"C:\Users\efeoz\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages"
)
if BUNDLED_SITE.exists() and str(BUNDLED_SITE) not in sys.path:
    sys.path.append(str(BUNDLED_SITE))

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:
    HAS_MPL = False

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    import shap

    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


RANDOM_SEED = 42
DATA_PATH = Path("Veriler_old.xlsx")
SHEET_NAME = "Sayfa1"
OUTPUT_DIR = Path("analysis_outputs_clean")
FIG_DIR = OUTPUT_DIR / "figures"
EPS = 1e-9
MIN_TRAIN_YEARS = 10
TARGETS = ["wheat", "corn", "chickpea", "potato"]
K_VALUES = [3, 5, 7, 10]
MAIN_K = 5

CANONICAL_COLUMNS = {
    "province": "İl",
    "year": "Yıl",
    "gdp": "GSYH ($)",
    "export": "İhracat ($)",
    "import": "İthalat ($)",
    "tmax": "Maks Sıcaklık Ortalaması",
    "tmin": "Min Sıcaklık Ortalaması",
    "humidity": "Ortalama Nem",
    "tavg": "Ortalama sıcaklık",
    "rainfall": "Toplam Yağış",
    "nitrogen": "Toplam AZOT(N)",
    "phosphorus": "Toplam FOSFOR (P2O5)",
    "potash": "Toplam POTAS (K2O)",
    "wheat": "Buğday(Durum hariç)",
    "corn": "Mısır",
    "chickpea": "Nohut",
    "potato": "Patates",
    "lat": "lat",
    "lon": "lon",
    "northeast_lat": "northeast_lat",
    "northeast_lon": "northeast_lon",
    "southwest_lat": "southwest_lat",
    "southwest_lon": "southwest_lon",
}

TURKIYE_81_PROVINCES = [
    "ADANA", "ADIYAMAN", "AFYONKARAHİSAR", "AĞRI", "AMASYA", "ANKARA", "ANTALYA",
    "ARTVİN", "AYDIN", "BALIKESİR", "BİLECİK", "BİNGÖL", "BİTLİS", "BOLU",
    "BURDUR", "BURSA", "ÇANAKKALE", "ÇANKIRI", "ÇORUM", "DENİZLİ", "DİYARBAKIR",
    "EDİRNE", "ELAZIĞ", "ERZİNCAN", "ERZURUM", "ESKİŞEHİR", "GAZİANTEP",
    "GİRESUN", "GÜMÜŞHANE", "HAKKARİ", "HATAY", "ISPARTA", "MERSİN", "İSTANBUL",
    "İZMİR", "KARS", "KASTAMONU", "KAYSERİ", "KIRKLARELİ", "KIRŞEHİR",
    "KOCAELİ", "KONYA", "KÜTAHYA", "MALATYA", "MANİSA", "KAHRAMANMARAŞ",
    "MARDİN", "MUĞLA", "MUŞ", "NEVŞEHİR", "NİĞDE", "ORDU", "RİZE", "SAKARYA",
    "SAMSUN", "SİİRT", "SİNOP", "SİVAS", "TEKİRDAĞ", "TOKAT", "TRABZON",
    "TUNCELİ", "ŞANLIURFA", "UŞAK", "VAN", "YOZGAT", "ZONGULDAK", "AKSARAY",
    "BAYBURT", "KARAMAN", "KIRIKKALE", "BATMAN", "ŞIRNAK", "BARTIN", "ARDAHAN",
    "IĞDIR", "YALOVA", "KARABÜK", "KİLİS", "OSMANİYE", "DÜZCE",
]


def normalize_text(value: object) -> str:
    text = str(value).strip().upper()
    repl = str.maketrans({"ı": "I", "i": "İ"})
    return text.translate(repl)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()


def to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.replace(r"[^0-9.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def rmse(y_true, y_pred) -> float:
    return float(math.sqrt(mean_squared_error(y_true, y_pred)))


def metric_dict(y_true, y_pred, prefix: str = "") -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    near_zero = np.abs(y_true) < EPS
    mape_vals = np.where(near_zero, np.nan, np.abs((y_true - y_pred) / y_true) * 100)
    smape_den = np.abs(y_true) + np.abs(y_pred)
    smape_vals = np.where(smape_den < EPS, np.nan, 200 * np.abs(y_pred - y_true) / smape_den)
    return {
        f"{prefix}r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
        f"{prefix}rmse": rmse(y_true, y_pred),
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}mape": float(np.nanmean(mape_vals)),
        f"{prefix}smape": float(np.nanmean(smape_vals)),
    }


def make_preprocessor(scale: bool) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def model_specs() -> dict[str, object]:
    models = {
        "Linear Regression": LinearRegression(),
        "ElasticNet": ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=20000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, max_depth=8, min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=150, max_leaf_nodes=15, l2_regularization=0.05,
            random_state=RANDOM_SEED
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, objective="reg:squarederror", random_state=RANDOM_SEED,
            n_jobs=1,
        )
    if HAS_LGBM:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=RANDOM_SEED,
            n_jobs=1, verbose=-1
        )
    return models


def make_pipeline(model_name: str, model: object) -> Pipeline:
    scale = model_name in {"Linear Regression", "ElasticNet"}
    return Pipeline([("prep", make_preprocessor(scale)), ("model", clone(model))])


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)
    raw = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
    mapping_rows = []
    rename = {}
    for canonical, source in CANONICAL_COLUMNS.items():
        if source in raw.columns:
            rename[source] = canonical
            mapping_rows.append({"canonical_name": canonical, "source_column": source, "status": "mapped"})
        else:
            mapping_rows.append({"canonical_name": canonical, "source_column": source, "status": "missing"})
    data = raw.rename(columns=rename).copy()
    data = data.loc[:, ~data.columns.duplicated()]
    for col in data.columns:
        if col != "province":
            data[col] = to_numeric(data[col])
    data["province"] = data["province"].astype(str).str.strip().str.upper()
    data["year"] = data["year"].astype(int)
    data = data.sort_values(["province", "year"]).reset_index(drop=True)
    return raw, data, pd.DataFrame(mapping_rows)


def build_neighbors(data: pd.DataFrame, max_k: int = 10) -> dict[str, list[str]]:
    coords = data.groupby("province")[["lat", "lon"]].first().dropna()
    n_neighbors = min(max_k + 1, len(coords))
    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(coords[["lat", "lon"]].to_numpy())
    _, indices = nn.kneighbors(coords[["lat", "lon"]].to_numpy())
    result = {}
    names = coords.index.to_list()
    for i, province in enumerate(names):
        result[province] = [names[j] for j in indices[i] if names[j] != province][:max_k]
    return result


def engineer_crop_panel(data: pd.DataFrame, crop: str, neighbors: dict[str, list[str]]) -> pd.DataFrame:
    df = data.copy()
    df["target"] = df[crop]
    grouped = df.groupby("province")[crop]
    df["target_lag1"] = grouped.shift(1)
    df["target_lag2"] = grouped.shift(2)
    df["target_lag3"] = grouped.shift(3)
    df["target_roll3"] = df[["target_lag1", "target_lag2", "target_lag3"]].mean(axis=1, skipna=False)
    df["target_chg1"] = (df["target_lag1"] - df["target_lag2"]) / (df["target_lag2"].abs() + EPS)

    lag_lookup = df.set_index(["province", "year"])["target_lag1"].to_dict()
    for k in K_VALUES:
        col = f"spatial_knn_mean_lag1_k{k}"
        values = []
        for row in df.itertuples(index=False):
            neigh = neighbors.get(row.province, [])[:k]
            vals = [lag_lookup.get((n, row.year), np.nan) for n in neigh]
            values.append(float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan)
        df[col] = values
    df["spatial_knn_mean_lag1"] = df[f"spatial_knn_mean_lag1_k{MAIN_K}"]

    df["interaction_rainfall_tavg"] = df["rainfall"] * df["tavg"]
    df["interaction_rainfall_tmax"] = df["rainfall"] * df["tmax"]
    df["interaction_humidity_tavg"] = df["humidity"] * df["tavg"]
    df["interaction_nitrogen_rainfall"] = df["nitrogen"] * df["rainfall"]
    df["interaction_phosphorus_tavg"] = df["phosphorus"] * df["tavg"]
    df["crop"] = crop
    return df


def feature_blocks(include_year: bool = True, spatial_col: str = "spatial_knn_mean_lag1") -> dict[str, list[str]]:
    basic = [
        "gdp", "export", "import", "tmax", "tmin", "humidity", "tavg", "rainfall",
        "nitrogen", "phosphorus", "potash", "lat", "lon", "northeast_lat", "northeast_lon",
        "southwest_lat", "southwest_lon",
    ]
    if include_year:
        basic = ["year"] + basic
    lag = basic + ["target_lag1", "target_lag2", "target_roll3", "target_chg1"]
    spatial = lag + [spatial_col]
    full = spatial + [
        "interaction_rainfall_tavg", "interaction_rainfall_tmax", "interaction_humidity_tavg",
        "interaction_nitrogen_rainfall", "interaction_phosphorus_tavg",
    ]
    return {
        "Basic": basic,
        "Basic + Lag": lag,
        "Basic + Lag + Spatial": spatial,
        "Full": full,
    }


def usable_panel(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    required = ["province", "year", "target", "target_lag1", "target_lag2", "target_roll3", "target_chg1"]
    keep = panel.dropna(subset=required).copy()
    ordered = []
    for col in ["province", "year", "crop", "target", "target_lag1", "target_lag2", "target_roll3", "target_chg1"] + columns:
        if col not in ordered:
            ordered.append(col)
    return keep[ordered].copy()


def expanding_folds(years: list[int], min_train_years: int = MIN_TRAIN_YEARS) -> list[dict[str, object]]:
    years = sorted(int(y) for y in years)
    folds = []
    for pos in range(min_train_years, len(years)):
        folds.append({"fold": len(folds) + 1, "train_years": years[:pos], "test_year": years[pos]})
    return folds


def fit_predict(model_name: str, model: object, train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    pipe = make_pipeline(model_name, model)
    pipe.fit(train[cols], train["target"])
    return pipe.predict(test[cols])


def evaluate_cv(crop_panels: dict[str, pd.DataFrame], blocks: dict[str, list[str]], models: dict[str, object]):
    predictions = []
    fold_rows = []
    summary_rows = []
    for crop, panel in crop_panels.items():
        years = sorted(panel.dropna(subset=["target_roll3"])["year"].unique().tolist())
        folds = expanding_folds(years)
        for fold in folds:
            fold_rows.append({
                "crop": crop,
                "fold": fold["fold"],
                "train_start_year": min(fold["train_years"]),
                "train_end_year": max(fold["train_years"]),
                "test_year": fold["test_year"],
                "n_train_years": len(fold["train_years"]),
                "minimum_training_window": MIN_TRAIN_YEARS,
            })
        for block_name, cols in blocks.items():
            full_cols = [c for c in cols if c in panel.columns]
            cv_panel = usable_panel(panel, full_cols)
            for fold in folds:
                train = cv_panel[cv_panel["year"].isin(fold["train_years"])]
                test = cv_panel[cv_panel["year"].eq(fold["test_year"])]
                if train.empty or test.empty:
                    continue
                naive_pred = test["target_lag1"].to_numpy()
                predictions.extend([
                    {
                        "crop": crop, "feature_block": block_name, "model": "Naive lag-1",
                        "fold": fold["fold"], "year": int(r.year), "province": r.province,
                        "actual": float(r.target), "predicted": float(pred),
                    }
                    for r, pred in zip(test.itertuples(index=False), naive_pred)
                ])
                for model_name, model in models.items():
                    try:
                        preds = fit_predict(model_name, model, train, test, full_cols)
                    except Exception as exc:
                        summary_rows.append({
                            "crop": crop, "feature_block": block_name, "model": model_name,
                            "status": f"failed: {exc}",
                        })
                        continue
                    predictions.extend([
                        {
                            "crop": crop, "feature_block": block_name, "model": model_name,
                            "fold": fold["fold"], "year": int(r.year), "province": r.province,
                            "actual": float(r.target), "predicted": float(pred),
                        }
                        for r, pred in zip(test.itertuples(index=False), preds)
                    ])
    pred_df = pd.DataFrame(predictions)
    if pred_df.empty:
        return pred_df, pd.DataFrame(fold_rows), pd.DataFrame()
    metrics = []
    for keys, g in pred_df.groupby(["crop", "feature_block", "model", "fold"]):
        row = dict(zip(["crop", "feature_block", "model", "fold"], keys))
        row.update(metric_dict(g["actual"], g["predicted"]))
        metrics.append(row)
    fold_metrics = pd.DataFrame(metrics)
    summary = (
        fold_metrics.groupby(["crop", "feature_block", "model"], as_index=False)
        .agg(r2=("r2", "mean"), rmse=("rmse", "mean"), mae=("mae", "mean"),
             mape=("mape", "mean"), smape=("smape", "mean"), n_folds=("fold", "nunique"))
        .sort_values(["crop", "rmse", "mae"])
    )
    if summary_rows:
        failures = pd.DataFrame(summary_rows)
        summary = pd.concat([summary, failures], ignore_index=True, sort=False)
    return pred_df, pd.DataFrame(fold_rows), summary


def select_best(summary: pd.DataFrame) -> pd.DataFrame:
    valid = summary[summary["model"].ne("Naive lag-1") & summary["rmse"].notna()].copy()
    return valid.sort_values(["crop", "rmse", "mae"]).groupby("crop", as_index=False).head(1)


def evaluate_holdout(crop_panels, selections, windows, include_year=True, spatial_col="spatial_knn_mean_lag1"):
    blocks = feature_blocks(include_year=include_year, spatial_col=spatial_col)
    models = model_specs()
    result_rows = []
    pred_rows = []
    for _, sel in selections.iterrows():
        crop = sel["crop"]
        block_name = sel["feature_block"]
        model_name = sel["model"]
        model = models.get(model_name)
        if model is None:
            continue
        panel = crop_panels[crop]
        cols = [c for c in blocks[block_name] if c in panel.columns]
        df = usable_panel(panel, cols)
        for start, end in windows:
            train = df[df["year"] < start]
            test = df[df["year"].between(start, end)]
            if train.empty or test.empty:
                continue
            try:
                preds = fit_predict(model_name, model, train, test, cols)
            except Exception:
                continue
            naive = test["target_lag1"].to_numpy()
            model_metrics = metric_dict(test["target"], preds, "model_")
            naive_metrics = metric_dict(test["target"], naive, "naive_lag1_")
            row = {
                "crop": crop, "holdout_start_year": start, "holdout_end_year": end,
                "selected_model": model_name, "selected_feature_block": block_name,
                "n_train": len(train), "n_test": len(test), "year_included": include_year,
                "spatial_column": spatial_col,
            }
            row.update(model_metrics)
            row.update(naive_metrics)
            row["rmse_model_minus_naive"] = row["model_rmse"] - row["naive_lag1_rmse"]
            row["mae_model_minus_naive"] = row["model_mae"] - row["naive_lag1_mae"]
            row["r2_model_minus_naive"] = row["model_r2"] - row["naive_lag1_r2"]
            result_rows.append(row)
            for r, pred, n_pred in zip(test.itertuples(index=False), preds, naive):
                pred_rows.append({
                    "crop": crop, "holdout_start_year": start, "holdout_end_year": end,
                    "province": r.province, "year": int(r.year), "actual": float(r.target),
                    "model_predicted": float(pred), "naive_lag1_predicted": float(n_pred),
                    "selected_model": model_name, "selected_feature_block": block_name,
                    "year_included": include_year, "spatial_column": spatial_col,
                })
    return pd.DataFrame(result_rows), pd.DataFrame(pred_rows)


def wilcoxon_or_sign(a: np.ndarray, b: np.ndarray) -> tuple[float, str]:
    diffs = a - b
    try:
        from scipy.stats import wilcoxon

        return float(wilcoxon(diffs).pvalue), "wilcoxon"
    except Exception:
        nonzero = diffs[diffs != 0]
        if len(nonzero) == 0:
            return 1.0, "sign_test_fallback"
        wins = np.sum(nonzero > 0)
        n = len(nonzero)
        p = 2 * min(sum(math.comb(n, k) for k in range(0, wins + 1)), sum(math.comb(n, k) for k in range(wins, n + 1))) / (2 ** n)
        return float(min(1.0, p)), "sign_test_fallback"


def statistical_tests(pred_df: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fold_metrics = []
    for keys, g in pred_df.groupby(["crop", "feature_block", "model", "fold"]):
        row = dict(zip(["crop", "feature_block", "model", "fold"], keys))
        row["rmse"] = rmse(g["actual"], g["predicted"])
        row["mae"] = float(mean_absolute_error(g["actual"], g["predicted"]))
        fold_metrics.append(row)
    fm = pd.DataFrame(fold_metrics)
    for crop, s in summary[summary["model"].ne("Naive lag-1")].groupby("crop"):
        ranked = s.dropna(subset=["rmse"]).sort_values(["rmse", "mae"])
        if len(ranked) < 2:
            continue
        best = ranked.iloc[0]
        second = ranked.iloc[1]
        b = fm[(fm["crop"].eq(crop)) & (fm["feature_block"].eq(best["feature_block"])) & (fm["model"].eq(best["model"]))]
        c = fm[(fm["crop"].eq(crop)) & (fm["feature_block"].eq(second["feature_block"])) & (fm["model"].eq(second["model"]))]
        merged = b.merge(c, on="fold", suffixes=("_best", "_second"))
        if merged.empty:
            continue
        for metric in ["rmse", "mae"]:
            diff = merged[f"{metric}_best"].to_numpy() - merged[f"{metric}_second"].to_numpy()
            p, test_name = wilcoxon_or_sign(merged[f"{metric}_best"].to_numpy(), merged[f"{metric}_second"].to_numpy())
            rng = np.random.default_rng(RANDOM_SEED)
            boot = [rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(2000)]
            rows.append({
                "crop": crop, "metric": metric, "best_model": best["model"],
                "best_feature_block": best["feature_block"], "second_best_model": second["model"],
                "second_best_feature_block": second["feature_block"],
                f"mean_{metric}_best": float(merged[f"{metric}_best"].mean()),
                f"mean_{metric}_second": float(merged[f"{metric}_second"].mean()),
                "paired_mean_difference_best_minus_second": float(diff.mean()),
                "matched_pairs_effect_size": float(diff.mean() / (diff.std(ddof=1) + EPS)),
                "p_value": p, "test": test_name,
                "bootstrap_ci95_low": float(np.percentile(boot, 2.5)),
                "bootstrap_ci95_high": float(np.percentile(boot, 97.5)),
                "n_folds": int(len(diff)),
            })
    return pd.DataFrame(rows)


def feature_importance(crop_panels, selections) -> pd.DataFrame:
    blocks = feature_blocks()
    models = model_specs()
    rows = []
    for _, sel in selections.iterrows():
        crop = sel["crop"]
        panel = crop_panels[crop]
        cols = [c for c in blocks[sel["feature_block"]] if c in panel.columns]
        df = usable_panel(panel, cols)
        train = df[df["year"] < 2022]
        if train.empty:
            train = df
        pipe = make_pipeline(sel["model"], models[sel["model"]])
        try:
            pipe.fit(train[cols], train["target"])
            result = permutation_importance(
                pipe, train[cols], train["target"], n_repeats=10,
                random_state=RANDOM_SEED, scoring="neg_root_mean_squared_error"
            )
            for feature, mean, sd in zip(cols, result.importances_mean, result.importances_std):
                rows.append({
                    "crop": crop, "model": sel["model"], "feature_block": sel["feature_block"],
                    "feature": feature, "importance": float(mean), "importance_std": float(sd),
                    "method": "permutation_importance_train_rmse_fallback",
                })
        except Exception as exc:
            rows.append({"crop": crop, "model": sel["model"], "feature": "ERROR", "method": str(exc)})
    return pd.DataFrame(rows).sort_values(["crop", "importance"], ascending=[True, False])


def write_figures(summary, holdout, ablation, k_sens, year_sens, alt_holdout, importance):
    if not HAS_MPL:
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    def save_current(name):
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"{name}.png", dpi=220)
        plt.savefig(FIG_DIR / f"{name}.svg")
        plt.close()

    best_cv = summary[summary["model"].ne("Naive lag-1")].sort_values(["crop", "rmse"]).groupby("crop").head(1)
    h22 = holdout[(holdout["holdout_start_year"].eq(2022)) & (holdout["holdout_end_year"].eq(2023))]
    plt.figure(figsize=(9, 5))
    x = np.arange(len(best_cv))
    plt.bar(x - 0.2, best_cv["rmse"], width=0.4, label="CV RMSE")
    plt.bar(x + 0.2, h22.set_index("crop").reindex(best_cv["crop"])["model_rmse"], width=0.4, label="2022-2023 holdout RMSE")
    plt.xticks(x, best_cv["crop"])
    plt.ylabel("RMSE")
    plt.legend()
    plt.title("CV vs holdout performance")
    save_current("cv_vs_holdout_performance_by_crop")

    plt.figure(figsize=(9, 5))
    for crop, g in ablation.groupby("crop"):
        plt.plot(g["feature_block"], g["rmse"], marker="o", label=crop)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("CV RMSE")
    plt.legend()
    plt.title("Ablation profile")
    save_current("ablation_profile_by_crop")

    plt.figure(figsize=(9, 5))
    for crop, g in k_sens.groupby("crop"):
        plt.plot(g["k"], g["model_rmse"], marker="o", label=crop)
    plt.xlabel("K neighbors")
    plt.ylabel("Holdout RMSE")
    plt.legend()
    plt.title("Spatial k sensitivity")
    save_current("spatial_k_sensitivity")

    plt.figure(figsize=(9, 5))
    for crop, g in alt_holdout.groupby("crop"):
        labels = g["holdout_start_year"].astype(str) + "-" + g["holdout_end_year"].astype(str)
        plt.plot(labels, g["model_rmse"], marker="o", label=crop)
    plt.ylabel("Holdout RMSE")
    plt.legend()
    plt.title("Alternative holdout windows")
    save_current("alternative_holdout_results")

    plt.figure(figsize=(9, 5))
    y = year_sens.pivot_table(index="crop", columns="year_included", values="model_rmse", aggfunc="mean")
    y.rename(columns={True: "Year included", False: "Year removed"}).plot(kind="bar", ax=plt.gca())
    plt.ylabel("Holdout RMSE")
    plt.title("Year variable sensitivity")
    save_current("year_included_vs_removed_sensitivity")

    for crop, g in importance.groupby("crop"):
        top = g.head(12).iloc[::-1]
        plt.figure(figsize=(8, 5))
        plt.barh(top["feature"], top["importance"])
        plt.title(f"Top feature importance: {crop}")
        save_current(f"feature_importance_{crop}")


def write_audit(raw, data, crop_panels, mapping):
    OUTPUT_DIR.mkdir(exist_ok=True)
    included = sorted(data["province"].dropna().unique())
    included_df = pd.DataFrame({"province": included})
    included_df.to_csv(OUTPUT_DIR / "included_provinces.csv", index=False)
    excluded = sorted(set(TURKIYE_81_PROVINCES) - set(included))
    pd.DataFrame({
        "province": excluded,
        "note": "Compared against embedded complete list of 81 Türkiye provinces.",
    }).to_csv(OUTPUT_DIR / "excluded_provinces_if_identifiable.csv", index=False)
    mapping.to_csv(OUTPUT_DIR / "feature_column_mapping.csv", index=False)
    missing_raw = raw.isna().sum().rename("missing_count").reset_index().rename(columns={"index": "column"})
    parts = []
    for crop, panel in crop_panels.items():
        miss = panel.isna().sum().rename("missing_count").reset_index().rename(columns={"index": "column"})
        miss["crop"] = crop
        miss["missing_percent"] = miss["missing_count"] / len(panel) * 100
        parts.append(miss)
    engineered_missing = pd.concat(parts, ignore_index=True)
    engineered_missing.to_csv(OUTPUT_DIR / "clean_engineered_feature_missingness.csv", index=False)
    snapshot = pd.concat([p.head(10) for p in crop_panels.values()], ignore_index=True)
    snapshot.to_csv(OUTPUT_DIR / "clean_engineered_dataset_snapshot.csv", index=False)
    first_usable = {
        crop: int(panel.dropna(subset=["target_lag1", "target_lag2", "target_roll3", "target_chg1"])["year"].min())
        for crop, panel in crop_panels.items()
    }
    with (OUTPUT_DIR / "data_audit_summary.txt").open("w", encoding="utf-8") as f:
        f.write("Clean data audit\n")
        f.write(f"Raw data file: {DATA_PATH.resolve()}\n")
        f.write(f"Sheet: {SHEET_NAME}\n")
        f.write(f"Raw rows: {raw.shape[0]}\nRaw columns: {raw.shape[1]}\n")
        f.write(f"Available years: {int(data['year'].min())}-{int(data['year'].max())}; {sorted(data['year'].unique().tolist())}\n")
        f.write(f"Number of provinces: {len(included)}\n")
        f.write(f"Included provinces: {', '.join(included)}\n")
        f.write(f"Excluded provinces vs full 81 list: {', '.join(excluded) if excluded else 'none'}\n")
        f.write(f"First usable years after lag/rolling construction: {json.dumps(first_usable, ensure_ascii=False)}\n\n")
        f.write("Raw missingness by column:\n")
        f.write(missing_raw.to_string(index=False))
        f.write("\n\nMissingness after feature engineering saved to clean_engineered_feature_missingness.csv\n")


def leakage_diagnostics(data, crop_panels, blocks) -> str:
    lines = []
    raw_yields = set(TARGETS)
    for crop, panel in crop_panels.items():
        expected = (panel["target_lag1"] - panel["target_lag2"]) / (panel["target_lag2"].abs() + EPS)
        mask = panel["target_lag2"].notna()
        assert np.allclose(panel.loc[mask, "target_chg1"], expected.loc[mask], equal_nan=True)
        assert panel.loc[panel["target_lag2"].isna(), "target_chg1"].isna().all()
        for block, cols in blocks.items():
            forbidden = raw_yields.intersection(cols)
            assert not forbidden, f"{crop} {block} includes raw yield columns: {forbidden}"
            assert "target" not in cols
        for k in K_VALUES:
            col = f"spatial_knn_mean_lag1_k{k}"
            assert col in panel.columns
        lines.append(f"{crop}: target_chg1 formula, lag2 missingness, predictor exclusions, and lagged spatial features passed.")
    old_snapshot = Path("analysis_outputs/engineered_dataset_snapshot.csv")
    if old_snapshot.exists():
        old = pd.read_csv(old_snapshot, nrows=200)
        source = "working tree"
    else:
        old = None
        source = "git HEAD"
        try:
            old_bytes = subprocess.check_output(
                ["git", "show", "HEAD:analysis_outputs/engineered_dataset_snapshot.csv"],
                stderr=subprocess.DEVNULL,
            )
            from io import BytesIO

            old = pd.read_csv(BytesIO(old_bytes))
        except Exception:
            old = None
    if old is not None:
        detected = []
        for crop in TARGETS:
            lag1, lag2, chg = f"{crop}_lag1", f"{crop}_lag2", f"{crop}_chg1"
            if {crop, lag1, lag2, chg}.issubset(old.columns):
                current_formula = (old[crop] - old[lag1]) / (old[lag1].abs() + EPS)
                past_formula = (old[lag1] - old[lag2]) / (old[lag2].abs() + EPS)
                current_match = np.nanmean(np.isclose(old[chg], current_formula, equal_nan=False))
                past_match = np.nanmean(np.isclose(old[chg], past_formula, equal_nan=False))
                lag2_missing_chg_present = int((old[lag2].isna() & old[chg].notna()).sum())
                if current_match > past_match or lag2_missing_chg_present > 0:
                    detected.append(
                        f"{crop}: {chg} matches current-year percentage change more than lag-only change "
                        f"(current_match={current_match:.3f}, past_match={past_match:.3f}); "
                        f"{lag2_missing_chg_present} rows have missing lag2 but non-missing change."
                    )
        if detected:
            lines.append(f"Old engineered snapshot audited from {source}; leakage detected in old change features.")
            lines.extend(detected)
        else:
            lines.append(f"Old engineered snapshot audited from {source}; no direct change-feature leakage detected by this diagnostic.")
    else:
        lines.append("Old engineered snapshot not present in working tree or git HEAD; old leakage could not be directly audited.")
    lines.append("Spatial KNN means are built from neighbor target_lag1 values keyed to the same target year, so they reference yield_{j,t-1}, not yield_{j,t}.")
    text = "\n".join(lines)
    (OUTPUT_DIR / "leakage_diagnostics.txt").write_text(text, encoding="utf-8")
    return text


def write_repro(raw, data, models, skipped):
    fixed = []
    for name, model in models.items():
        fixed.append({"model": name, "parameters": str(model.get_params() if hasattr(model, "get_params") else model)})
    fixed_df = pd.DataFrame(fixed)
    fixed_df.to_csv(OUTPUT_DIR / "clean_fixed_hyperparameters.csv", index=False)
    pd.DataFrame(columns=["crop", "model", "param_grid", "selected_params", "score"]).to_csv(
        OUTPUT_DIR / "clean_hyperparameter_search_log.csv", index=False
    )
    with (OUTPUT_DIR / "reproducibility_report.txt").open("w", encoding="utf-8") as f:
        f.write("Reproducibility report\n")
        f.write(f"Python version: {sys.version}\n")
        f.write(f"Platform: {platform.platform()}\n")
        for pkg in ["pandas", "numpy", "sklearn", "matplotlib", "scipy"]:
            try:
                mod = __import__(pkg)
                f.write(f"{pkg}: {getattr(mod, '__version__', 'unknown')}\n")
            except Exception:
                f.write(f"{pkg}: unavailable\n")
        f.write(f"Random seed: {RANDOM_SEED}\n")
        f.write(f"Exact data file used: {DATA_PATH.resolve()}\n")
        f.write(f"Rows/provinces/years: {raw.shape[0]} rows; {data['province'].nunique()} provinces; {data['year'].min()}-{data['year'].max()}\n")
        f.write(f"Validation design: expanding-window temporal CV; minimum training window {MIN_TRAIN_YEARS} usable years; test one next year.\n")
        f.write(f"Feature blocks: {list(feature_blocks().keys())}\n")
        f.write(f"Model list: Naive lag-1 plus {list(models.keys())}; skipped: {skipped}\n")
        f.write("Hyperparameter tuning: none. Clean analysis used fixed hyperparameters, saved in clean_fixed_hyperparameters.csv.\n")
        f.write("Transformations: median imputation; scaling for Linear Regression and ElasticNet only; no log transforms applied.\n")


def write_summary(summary, best, holdout, alt, year_sens, k_sens, leakage_text):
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

    top_cv = summary[summary["model"].ne("Naive lag-1")].sort_values(["crop", "rmse"]).groupby("crop").head(3)
    h22 = holdout[(holdout["holdout_start_year"].eq(2022)) & (holdout["holdout_end_year"].eq(2023))]
    lines = [
        "# Clean Analysis Summary",
        "",
        "## Leakage audit",
        leakage_text,
        "",
        "Clean engineering prevents leakage by excluding all raw current-year crop yield columns from predictors and using only target_lag1, target_lag2, target_roll3, target_chg1, and lagged neighbor means.",
        "",
        "## Main CV results",
        markdown_table(top_cv[["crop", "feature_block", "model", "r2", "rmse", "mae", "smape"]]),
        "",
        "## Main 2022-2023 holdout results",
        markdown_table(h22[[
            "crop", "selected_model", "selected_feature_block", "model_r2", "model_rmse",
            "model_mae", "model_smape", "naive_lag1_r2", "naive_lag1_rmse",
            "naive_lag1_mae", "rmse_model_minus_naive",
        ]]),
        "",
        "## Interpretation",
        "Negative RMSE/MAE differences mean the selected model improved over naive lag-1 persistence; positive differences mean naive persistence was better.",
        "Spatial and year sensitivities are saved as CSVs and figures. Use these clean, leakage-controlled values to reframe the manuscript rather than preserving older high R² values.",
        "",
        "## Output tables",
        "See the CSV files in analysis_outputs_clean/ and figures in analysis_outputs_clean/figures/.",
    ]
    (OUTPUT_DIR / "CLEAN_ANALYSIS_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    raw, data, mapping = load_data()
    neighbors = build_neighbors(data, max_k=max(K_VALUES))
    crop_panels = {crop: engineer_crop_panel(data, crop, neighbors) for crop in TARGETS}
    blocks = feature_blocks(include_year=True)
    write_audit(raw, data, crop_panels, mapping)
    leakage_text = leakage_diagnostics(data, crop_panels, blocks)

    models = model_specs()
    skipped = []
    if not HAS_XGB:
        skipped.append("XGBoost unavailable")
    if not HAS_LGBM:
        skipped.append("LightGBM unavailable")
    if not HAS_SHAP:
        skipped.append("SHAP unavailable; permutation importance used")

    pred_df, fold_meta, summary = evaluate_cv(crop_panels, blocks, models)
    pred_df.to_csv(OUTPUT_DIR / "clean_all_cv_predictions.csv", index=False)
    fold_meta.to_csv(OUTPUT_DIR / "clean_cv_fold_metadata.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "clean_summary_main_model_comparison.csv", index=False)

    best = select_best(summary)
    best.to_csv(OUTPUT_DIR / "clean_best_model_per_target.csv", index=False)
    ablation = (
        summary[summary["model"].ne("Naive lag-1")]
        .sort_values(["crop", "feature_block", "rmse"])
        .groupby(["crop", "feature_block"], as_index=False)
        .head(1)
    )
    ablation.to_csv(OUTPUT_DIR / "clean_ablation_summary.csv", index=False)

    holdout, holdout_pred = evaluate_holdout(crop_panels, best, [(2022, 2023)])
    holdout.to_csv(OUTPUT_DIR / "clean_final_holdout_results.csv", index=False)
    holdout_pred.to_csv(OUTPUT_DIR / "clean_final_holdout_predictions.csv", index=False)
    holdout[[
        "crop", "holdout_start_year", "holdout_end_year", "naive_lag1_r2", "naive_lag1_rmse",
        "naive_lag1_mae", "naive_lag1_mape", "naive_lag1_smape",
    ]].to_csv(OUTPUT_DIR / "clean_naive_holdout_benchmark.csv", index=False)

    alt, alt_pred = evaluate_holdout(crop_panels, best, [(2018, 2019), (2020, 2021), (2022, 2023)])
    alt.to_csv(OUTPUT_DIR / "clean_alternative_holdout_results.csv", index=False)
    alt_pred.to_csv(OUTPUT_DIR / "clean_alternative_holdout_predictions.csv", index=False)

    year_with, _ = evaluate_holdout(crop_panels, best, [(2018, 2019), (2020, 2021), (2022, 2023)], include_year=True)
    year_without, _ = evaluate_holdout(crop_panels, best, [(2018, 2019), (2020, 2021), (2022, 2023)], include_year=False)
    pd.concat([year_with, year_without], ignore_index=True).to_csv(
        OUTPUT_DIR / "clean_year_removed_sensitivity.csv", index=False
    )

    k_frames = []
    for k in K_VALUES:
        res, _ = evaluate_holdout(
            crop_panels, best, [(2022, 2023)], include_year=True,
            spatial_col=f"spatial_knn_mean_lag1_k{k}",
        )
        res["k"] = k
        k_frames.append(res)
    k_sens = pd.concat(k_frames, ignore_index=True)
    k_sens.to_csv(OUTPUT_DIR / "clean_k_sensitivity.csv", index=False)

    stats = statistical_tests(pred_df, summary)
    stats.to_csv(OUTPUT_DIR / "clean_best_vs_second_comparison.csv", index=False)
    stats.to_csv(OUTPUT_DIR / "clean_statistical_significance_tests.csv", index=False)

    importance = feature_importance(crop_panels, best)
    importance.to_csv(OUTPUT_DIR / "clean_feature_importance_all_targets.csv", index=False)
    for crop in TARGETS:
        importance[importance["crop"].eq(crop)].to_csv(
            OUTPUT_DIR / f"clean_feature_importance_{crop}.csv", index=False
        )

    write_figures(summary, holdout, ablation, k_sens, pd.concat([year_with, year_without]), alt, importance)
    write_repro(raw, data, models, skipped)
    write_summary(summary, best, holdout, alt, pd.concat([year_with, year_without]), k_sens, leakage_text)
    print(f"Clean analysis complete: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
