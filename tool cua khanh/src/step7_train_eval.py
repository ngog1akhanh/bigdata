"""Step 7: Train, evaluate, explain, and save next-day temperature forecasting models."""

from __future__ import annotations

import json
import time
from typing import Callable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import ProjectPaths, configure_headless_matplotlib, save_figure

LogFn = Callable[[str], None]
RANDOM_STATE = 42


def _evaluate(y_true, y_pred, name: str, ref_mae: float | None = None) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    out = {
        "mo_hinh": name,
        "MAE": mae,
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }
    if ref_mae is not None:
        out["skill_vs_persistence_%"] = (1 - mae / ref_mae) * 100
    return out


def run_step7(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 7 model selection, training, evaluation, and export models & figures."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    feat_path = paths.features_dir / "ml_features.parquet"
    cfg_path = paths.features_dir / "feature_config.json"
    if not feat_path.exists() or not cfg_path.exists():
        raise FileNotFoundError("Thiếu ml_features.parquet hoặc feature_config.json cho Bước 7.")

    log(f"[Bước 7] Huấn luyện & đánh giá mô hình (scikit-learn {sklearn.__version__}) ...")
    df = pd.read_parquet(feat_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    features, target = cfg["features"], cfg["target"]
    train, val, test = (df[df["split"] == s].reset_index(drop=True) for s in ["train", "validation", "test"])

    # Ensure clim_monthly_train.csv exists even if ml_features.parquet came directly from Kaggle B6
    clim_csv = paths.features_dir / "clim_monthly_train.csv"
    if not clim_csv.exists():
        clim_fallback = (
            df.assign(month=df["target_date"].dt.month)
            .groupby(["STATION", "month"])["clim_t"]
            .mean()
            .reset_index()
        )
        clim_fallback.to_csv(clim_csv, index=False, encoding="utf-8-sig")

    # 1. Validation baselines & Ridge
    res_val = []
    mae_persist_val = mean_absolute_error(val[target], val["t_lag0"])
    res_val.append(_evaluate(val[target], val["t_lag0"], "Persistence (ngày mai = hôm nay)", mae_persist_val))
    res_val.append(_evaluate(val[target], val["clim_t"], "Climatology (TB tháng của trạm)", mae_persist_val))

    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(train[features], train[target])
    res_val.append(_evaluate(val[target], ridge.predict(val[features]), "Ridge", mae_persist_val))

    # 2. HistGradientBoosting selection
    configs = [
        {"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 31},
        {"learning_rate": 0.1, "max_iter": 300, "max_leaf_nodes": 63},
        {"learning_rate": 0.05, "max_iter": 600, "max_leaf_nodes": 31},
    ]
    hgb_rows = []
    for i, params in enumerate(configs):
        t0 = time.time()
        m = HistGradientBoostingRegressor(**params, min_samples_leaf=50, random_state=RANDOM_STATE)
        m.fit(train[features], train[target])
        r = _evaluate(val[target], m.predict(val[features]), f"HGB cấu hình {i + 1}", mae_persist_val)
        r.update(params)
        r["giay"] = round(time.time() - t0, 1)
        hgb_rows.append(r)

    hgb_table = pd.DataFrame(hgb_rows)
    best_i = int(hgb_table["MAE"].idxmin())
    best_params = configs[best_i]
    res_val.append(
        {k: hgb_rows[best_i][k] for k in ["MAE", "RMSE", "R2", "skill_vs_persistence_%"]}
        | {"mo_hinh": f"HGB (cấu hình {best_i + 1})"}
    )
    val_table = pd.DataFrame(res_val)[["mo_hinh", "MAE", "RMSE", "R2", "skill_vs_persistence_%"]].round(3)
    val_table.to_csv(paths.ml_dir / "validation_results.csv", index=False, encoding="utf-8-sig")
    log(f"  Cấu hình HGB tốt nhất trên validation: {best_params}")

    # 3. Retrain on train + validation and evaluate on test 2024-2025
    trainval = pd.concat([train, val], ignore_index=True)
    final_hgb = HistGradientBoostingRegressor(**best_params, min_samples_leaf=50, random_state=RANDOM_STATE)
    final_hgb.fit(trainval[features], trainval[target])

    final_ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    final_ridge.fit(trainval[features], trainval[target])

    test = test.assign(
        pred_persistence=test["t_lag0"],
        pred_climatology=test["clim_t"],
        pred_ridge=final_ridge.predict(test[features]),
        pred_hgb=final_hgb.predict(test[features]),
    )
    mae_persist_test = mean_absolute_error(test[target], test["pred_persistence"])
    test_table = pd.DataFrame(
        [
            _evaluate(test[target], test["pred_persistence"], "Persistence", mae_persist_test),
            _evaluate(test[target], test["pred_climatology"], "Climatology", mae_persist_test),
            _evaluate(test[target], test["pred_ridge"], "Ridge", mae_persist_test),
            _evaluate(test[target], test["pred_hgb"], "HistGradientBoosting", mae_persist_test),
        ]
    ).round(3)
    test_table.to_csv(paths.ml_dir / "test_results.csv", index=False, encoding="utf-8-sig")

    # 4. Figures
    err = test["pred_hgb"] - test[target]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    s = test.sample(min(20_000, len(test)), random_state=0)
    axes[0].hexbin(s[target], s["pred_hgb"], gridsize=60, bins="log", cmap="viridis")
    axes[0].plot([10, 35], [10, 35], color="red", lw=1)
    axes[0].set_xlabel("Thực tế (°C)")
    axes[0].set_ylabel("Dự báo (°C)")
    axes[0].set_title("HGB trên test: dự báo vs thực tế")
    axes[1].hist(err, bins=100, range=(-5, 5), color="#4C72B0")
    axes[1].axvline(0, color="red", lw=1)
    axes[1].set_title("Phân phối sai số (dự báo − thực tế)")
    axes[1].set_xlabel("°C")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "07_du_bao_vs_thuc_te")

    test["abs_err_hgb"] = err.abs()
    test["abs_err_persist"] = (test["pred_persistence"] - test[target]).abs()
    test["month"] = test["target_date"].dt.month
    by_month = test.groupby("month")[["abs_err_hgb", "abs_err_persist"]].mean()
    north = test["STATION"].str.startswith("VM") & (test["lat"] > 19)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    by_month.plot(ax=axes[0], marker="o")
    axes[0].set_title("MAE theo tháng (test, tất cả trạm)")
    axes[0].set_ylabel("°C")
    axes[0].set_xticks(range(1, 13))
    axes[0].legend(["HistGradientBoosting", "Persistence"])
    if north.any():
        test[north].groupby("month")[["abs_err_hgb", "abs_err_persist"]].mean().plot(ax=axes[1], marker="o", legend=False)
    axes[1].set_title("MAE theo tháng — miền Bắc Việt Nam (vĩ độ > 19°)")
    axes[1].set_xticks(range(1, 13))
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "07_sai_so_theo_thang")

    one = test[(test["STATION"] == "VMM00048825") & (test["target_date"].dt.year == 2024)].set_index("target_date")
    if len(one):
        fig, ax = plt.subplots(figsize=(13, 4.2))
        ax.plot(one.index, one[target], color="black", lw=1, label="Thực tế")
        ax.plot(one.index, one["pred_hgb"], color="#d62728", lw=1, label="Dự báo HGB")
        ax.set_title(f"Hà Đông 2024 — MAE = {mean_absolute_error(one[target], one['pred_hgb']):.2f} °C")
        ax.set_ylabel("°C")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "07_vi_du_ha_dong")

    sample_pi = test.sample(min(10_000, len(test)), random_state=RANDOM_STATE)
    pi = permutation_importance(
        final_hgb, sample_pi[features], sample_pi[target],
        scoring="neg_mean_absolute_error", n_repeats=3, random_state=RANDOM_STATE, n_jobs=1,
    )
    imp = pd.DataFrame({"tang_MAE_°C": pi.importances_mean, "do_lech": pi.importances_std}, index=features)
    imp = imp.sort_values("tang_MAE_°C", ascending=False)
    imp.round(4).to_csv(paths.ml_dir / "permutation_importance.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 6))
    top = imp.head(12)[::-1]
    ax.barh(top.index, top["tang_MAE_°C"], xerr=top["do_lech"], color="#4C72B0")
    ax.set_xlabel("MAE tăng thêm khi xáo trộn cột (°C)")
    ax.set_title("Mức độ quan trọng của đặc trưng (HGB, test)")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "07_feature_importance")

    # 5. Save models & metadata
    joblib.dump(final_hgb, paths.model_dir / "hgb_temp_next_day.joblib")
    joblib.dump(final_ridge, paths.model_dir / "ridge_temp_next_day.joblib")
    (paths.model_dir / "model_card.json").write_text(
        json.dumps(
            {
                "target": "temp_mean ngày mai (°C)",
                "features": features,
                "best_params": best_params,
                "train": "target_date 2016–2023 (train + validation)",
                "test": "2024–2025",
                "test_metrics": test_table.set_index("mo_hinh").round(4).to_dict(orient="index"),
                "sklearn_version": sklearn.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    pred_out = test[
        ["STATION", "country", "date", "target_date", target, "pred_persistence", "pred_climatology", "pred_ridge", "pred_hgb"]
    ].copy()
    num_cols = pred_out.select_dtypes("number").columns
    pred_out[num_cols] = pred_out[num_cols].round(3)
    pred_out.to_csv(paths.ml_dir / "test_predictions.csv", index=False, encoding="utf-8")

    hgb_mae = float(test_table.loc[test_table["mo_hinh"] == "HistGradientBoosting", "MAE"].iloc[0])
    log(f"[Bước 7] Hoàn tất trong {time.time() - t_total:.1f}s | HGB Test MAE = {hgb_mae:.3f} °C")
    return {"hgb_test_mae": hgb_mae, "test_rows": len(test)}
