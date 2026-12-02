"""Step 8 (Notebook B9): Extended ML evaluation, Block Bootstrap, 1-7 day horizon, and anomaly alerts."""

from __future__ import annotations

import json
import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import ProjectPaths, configure_headless_matplotlib, save_figure
from .step6_features import FEATURES

LogFn = Callable[[str], None]
RANDOM_STATE = 42
BOOTSTRAP_ITERATIONS = 5000
ANOMALY_THRESHOLD_C = 2.0


def _compute_block_bootstrap(
    test_preds: pd.DataFrame,
    n_iter: int = BOOTSTRAP_ITERATIONS,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run moving block bootstrap across test calendar dates to estimate 95% CI of HGB skill."""
    df = test_preds[["target_date", "target", "pred_hgb", "pred_persistence"]].copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    df["ae_hgb"] = (df["pred_hgb"] - df["target"]).abs()
    df["ae_per"] = (df["pred_persistence"] - df["target"]).abs()

    daily = df.groupby("target_date", sort=True)[["ae_hgb", "ae_per"]].agg(["sum", "count"])
    hgb_sum = daily[("ae_hgb", "sum")].to_numpy(dtype=np.float64)
    per_sum = daily[("ae_per", "sum")].to_numpy(dtype=np.float64)
    counts = daily[("ae_hgb", "count")].to_numpy(dtype=np.float64)
    n_days = len(counts)

    rng = np.random.default_rng(random_state)
    summary_rows = []
    sample_cols: dict[str, np.ndarray] = {}

    configs = [
        (1, "Khối theo ngày toàn vùng (1 ngày × 103 trạm)"),
        (7, "Khối trượt 7 ngày liên tiếp (bảo toàn tự tương quan tuần)"),
    ]
    for block_size, label in configs:
        n_blocks = int(np.ceil(n_days / block_size))
        max_start = max(n_days - block_size + 1, 1)
        skills = np.empty(n_iter, dtype=np.float64)
        mae_hgb_arr = np.empty(n_iter, dtype=np.float64)

        for i in range(n_iter):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n_days]
            tot_cnt = counts[idx].sum()
            mae_h = hgb_sum[idx].sum() / tot_cnt
            mae_p = per_sum[idx].sum() / tot_cnt
            mae_hgb_arr[i] = mae_h
            skills[i] = (1.0 - mae_h / mae_p) * 100.0

        ci_lo, ci_hi = np.percentile(skills, [2.5, 97.5])
        summary_rows.append(
            {
                "phuong_phap": label,
                "block_size_days": block_size,
                "n_iterations": n_iter,
                "skill_mean_%": round(float(skills.mean()), 3),
                "skill_std_%": round(float(skills.std(ddof=1)), 3),
                "ci95_low_%": round(float(ci_lo), 3),
                "ci95_high_%": round(float(ci_hi), 3),
                "mae_hgb_mean": round(float(mae_hgb_arr.mean()), 4),
                "p_beat_persistence": round(float((skills > 0).mean()), 6),
            }
        )
        sample_cols[f"skill_block_{block_size}d"] = np.round(skills, 4)

    return pd.DataFrame(summary_rows), pd.DataFrame(sample_cols)


def _evaluate_horizons_1_to_7(paths: ProjectPaths, log: LogFn) -> pd.DataFrame:
    """Train and evaluate direct HGB models for forecast horizons h = 1..7 days on test 2024-2025."""
    daily_path = paths.processed_dir / "daily_station.parquet"
    stations_path = paths.processed_dir / "stations.csv"
    feat_path = paths.features_dir / "ml_features.parquet"
    clim_path = paths.features_dir / "clim_monthly_train.csv"
    for p in (daily_path, stations_path, feat_path, clim_path):
        if not p.exists():
            raise FileNotFoundError(f"Thiếu {p} để đánh giá tầm dự báo 1–7 ngày.")

    daily = pd.read_parquet(daily_path, columns=["STATION", "date", "full_day", "temp_mean"])
    stations = pd.read_csv(stations_path)
    ml_stations = stations.loc[stations["dung_cho_ml"], "STATION"].astype(str).tolist()
    daily["STATION"] = daily["STATION"].astype(str)

    d = daily[daily["STATION"].isin(ml_stations)].copy()
    d.loc[~d["full_day"], "temp_mean"] = np.nan
    all_days = pd.date_range("2016-01-01", "2025-12-31", freq="D")
    full_idx = pd.MultiIndex.from_product([ml_stations, all_days], names=["STATION", "date"])
    t_series = d.set_index(["STATION", "date"])["temp_mean"].reindex(full_idx).reset_index()
    t_series = t_series.sort_values(["STATION", "date"]).reset_index(drop=True)

    g = t_series.groupby("STATION")["temp_mean"]
    target_cols = []
    for h in range(1, 8):
        col = f"y_h{h}"
        t_series[col] = g.shift(-h)
        target_cols.append(col)

    base_features = [f for f in FEATURES if f not in {"doy_sin", "doy_cos", "month", "clim_t"}]
    feat = pd.read_parquet(feat_path, columns=["STATION", "date"] + base_features)
    feat["STATION"] = feat["STATION"].astype(str)
    clim = pd.read_csv(clim_path)
    clim["STATION"] = clim["STATION"].astype(str)

    merged = feat.merge(t_series[["STATION", "date"] + target_cols], on=["STATION", "date"], how="left")

    rows = []
    for h in range(1, 8):
        y_col = f"y_h{h}"
        sub = merged[["STATION", "date"] + base_features + [y_col]].dropna(subset=[y_col, "t_lag0"]).copy()
        td = sub["date"] + pd.Timedelta(days=h)
        doy = td.dt.day_of_year
        sub["target_date"] = td
        sub["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
        sub["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
        sub["month"] = td.dt.month
        sub = sub.merge(clim, on=["STATION", "month"], how="left")

        tr = sub[sub["target_date"] <= "2023-12-31"]
        te = sub[(sub["target_date"] >= "2024-01-01") & (sub["target_date"] <= "2025-12-31")]

        model = HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=600,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            random_state=RANDOM_STATE,
        )
        model.fit(tr[FEATURES], tr[y_col])
        pred = model.predict(te[FEATURES])
        y_true = te[y_col]

        mae_hgb = float(mean_absolute_error(y_true, pred))
        rmse_hgb = float(np.sqrt(mean_squared_error(y_true, pred)))
        r2_hgb = float(r2_score(y_true, pred))
        mae_per = float(mean_absolute_error(y_true, te["t_lag0"]))
        mae_clim = float(mean_absolute_error(y_true, te["clim_t"]))
        skill = (1.0 - mae_hgb / mae_per) * 100.0

        rows.append(
            {
                "horizon_day": h,
                "n_test": int(len(te)),
                "hgb_mae": round(mae_hgb, 3),
                "hgb_rmse": round(rmse_hgb, 3),
                "hgb_r2": round(r2_hgb, 3),
                "persistence_mae": round(mae_per, 3),
                "climatology_mae": round(mae_clim, 3),
                "skill_vs_persistence_%": round(skill, 2),
            }
        )
        log(f"  [Tầm dự báo +{h} ngày] HGB MAE={mae_hgb:.3f}°C | Persistence={mae_per:.3f}°C | Skill={skill:.1f}%")

    return pd.DataFrame(rows)


def _export_anomaly_alerts(paths: ProjectPaths) -> pd.DataFrame:
    """Filter station-month records with |temp_mean_anomaly| >= 2.0 C for dashboard-qualified stations."""
    ms_path = paths.dashboard_dir / "ls_monthly_station.csv"
    if not ms_path.exists():
        raise FileNotFoundError("Thiếu data/dashboard/ls_monthly_station.csv để xuất cảnh báo dị thường.")

    ms = pd.read_csv(ms_path)
    mask = ms["temp_mean_anomaly"].abs() >= ANOMALY_THRESHOLD_C
    if "dung_cho_dashboard" in ms.columns:
        mask = mask & (ms["dung_cho_dashboard"] == "Có")

    alerts = ms.loc[mask].copy()
    alerts["abs_anomaly"] = alerts["temp_mean_anomaly"].abs().round(3)
    alerts["huong_di_thuong"] = np.where(alerts["temp_mean_anomaly"] > 0, "Nóng bất thường", "Lạnh bất thường")
    alerts["muc_do"] = np.where(
        alerts["abs_anomaly"] >= 3.0,
        "Nghiêm trọng (|Δ| ≥ 3°C)",
        "Cảnh báo (2°C ≤ |Δ| < 3°C)",
    )
    alerts["noi_dung_canh_bao"] = (
        alerts["station_name"].astype(str)
        + " ("
        + alerts["country"].astype(str)
        + ") tháng "
        + alerts["month"].astype(int).astype(str)
        + "/"
        + alerts["year"].astype(int).astype(str)
        + ": lệch "
        + alerts["temp_mean_anomaly"].map(lambda v: f"{v:+.2f}°C")
    )

    keep_cols = [
        "STATION",
        "station_name",
        "country",
        "month_start",
        "year",
        "month",
        "temp_mean",
        "temp_mean_anomaly",
        "abs_anomaly",
        "huong_di_thuong",
        "muc_do",
        "n_full_days",
        "noi_dung_canh_bao",
    ]
    alerts = alerts[[c for c in keep_cols if c in alerts.columns]].sort_values(
        ["abs_anomaly", "month_start"], ascending=[False, False]
    )
    for col in ("temp_mean", "temp_mean_anomaly"):
        if col in alerts.columns:
            alerts[col] = alerts[col].round(3)
    return alerts.reset_index(drop=True)


def _compute_error_breakdown(
    paths: ProjectPaths, test_preds: pd.DataFrame
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute overall error thresholds and country/station MAE tables on test 2024-2025."""
    df = test_preds.copy()
    df["err_hgb"] = df["pred_hgb"] - df["target"]
    df["ae_hgb"] = df["err_hgb"].abs()
    df["ae_per"] = (df["pred_persistence"] - df["target"]).abs()

    mae_hgb = float(df["ae_hgb"].mean())
    mae_per = float(df["ae_per"].mean())
    overall = {
        "n_test_rows": int(len(df)),
        "mae_hgb": round(mae_hgb, 3),
        "mae_persistence": round(mae_per, 3),
        "skill_vs_persistence_%": round((1.0 - mae_hgb / mae_per) * 100.0, 2),
        "bias_c": round(float(df["err_hgb"].mean()), 3),
        "pct_within_1c": round(float((df["ae_hgb"] <= 1.0).mean() * 100.0), 1),
        "pct_within_2c": round(float((df["ae_hgb"] <= 2.0).mean() * 100.0), 1),
    }

    by_country = (
        df.groupby("country")
        .agg(
            n_days=("ae_hgb", "size"),
            n_stations=("STATION", "nunique"),
            mae_hgb=("ae_hgb", "mean"),
            mae_persistence=("ae_per", "mean"),
            pct_within_1c=("ae_hgb", lambda s: (s <= 1.0).mean() * 100.0),
        )
        .reset_index()
    )
    by_country["skill_vs_persistence_%"] = (1.0 - by_country["mae_hgb"] / by_country["mae_persistence"]) * 100.0
    by_country = by_country.sort_values("mae_hgb").round(3).reset_index(drop=True)

    by_station = (
        df.groupby(["STATION", "country"])
        .agg(
            n_days=("ae_hgb", "size"),
            mae_hgb=("ae_hgb", "mean"),
            mae_persistence=("ae_per", "mean"),
            pct_within_1c=("ae_hgb", lambda s: (s <= 1.0).mean() * 100.0),
        )
        .reset_index()
    )
    by_station["skill_vs_persistence_%"] = (1.0 - by_station["mae_hgb"] / by_station["mae_persistence"]) * 100.0

    stations_path = paths.processed_dir / "stations.csv"
    if stations_path.exists():
        st = pd.read_csv(stations_path)[["STATION", "Station_name", "LATITUDE", "LONGITUDE", "ELEVATION"]]
        st["STATION"] = st["STATION"].astype(str)
        by_station["STATION"] = by_station["STATION"].astype(str)
        by_station = by_station.merge(st, on="STATION", how="left")

    by_station = by_station.sort_values("mae_hgb", ascending=False).round(3).reset_index(drop=True)
    return overall, by_country, by_station


def _plot_extended_figures(
    paths: ProjectPaths,
    boot_summary: pd.DataFrame,
    boot_samples: pd.DataFrame,
    horizon_df: pd.DataFrame,
    alerts_df: pd.DataFrame,
) -> None:
    """Export the 3 B9 figures to reports/figures/."""
    # 1. Block bootstrap distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    col = "skill_block_7d" if "skill_block_7d" in boot_samples.columns else boot_samples.columns[0]
    row = boot_summary.iloc[-1]
    ax.hist(boot_samples[col], bins=45, color="#2563eb", alpha=0.82, edgecolor="white")
    ax.axvline(row["ci95_low_%"], color="#dc2626", ls="--", lw=1.5, label=f"CI 95%: [{row['ci95_low_%']:.2f}%, {row['ci95_high_%']:.2f}%]")
    ax.axvline(row["ci95_high_%"], color="#dc2626", ls="--", lw=1.5)
    ax.axvline(row["skill_mean_%"], color="#0f172a", lw=1.8, label=f"Trung bình: {row['skill_mean_%']:.2f}%")
    ax.axvline(0.0, color="#64748b", ls=":", lw=1.2, label="Mốc Persistence (0%)")
    ax.set_title("Kiểm định Block Bootstrap (5.000 lần) — Độ cải thiện Skill của HGB vs Persistence")
    ax.set_xlabel("Skill vs Persistence (%)")
    ax.set_ylabel("Số lần lấy mẫu")
    ax.legend()
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "09_bootstrap_skill")

    # 2. 1-7 day horizon MAE
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.plot(horizon_df["horizon_day"], horizon_df["hgb_mae"], marker="o", lw=2.2, color="#dc2626", label="HGB (Mô hình chính)")
    ax.plot(horizon_df["horizon_day"], horizon_df["persistence_mae"], marker="s", lw=1.6, ls="--", color="#2563eb", label="Persistence (Hôm nay)")
    ax.plot(horizon_df["horizon_day"], horizon_df["climatology_mae"], marker="^", lw=1.5, ls=":", color="#475569", label="Climatology (TB tháng)")
    for _, r in horizon_df.iterrows():
        ax.annotate(f"{r['hgb_mae']:.3f}", (r["horizon_day"], r["hgb_mae"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("Sai số MAE theo tầm dự báo 1–7 ngày trên tập Test (2024–2025)")
    ax.set_xlabel("Tầm dự báo (ngày tới)")
    ax.set_ylabel("MAE (°C)")
    ax.set_xticks(horizon_df["horizon_day"].tolist())
    ax.legend()
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "09_horizon_1_7_mae")

    # 3. Anomaly alerts by year & direction
    if len(alerts_df):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        by_yr = alerts_df.groupby(["year", "huong_di_thuong"]).size().unstack(fill_value=0)
        by_yr.plot(kind="bar", stacked=True, ax=axes[0], color={"Nóng bất thường": "#dc2626", "Lạnh bất thường": "#2563eb"})
        axes[0].set_title(f"Phân bố {len(alerts_df)} cảnh báo dị thường (|ΔT| ≥ {ANOMALY_THRESHOLD_C}°C) theo năm")
        axes[0].set_xlabel("Năm")
        axes[0].set_ylabel("Số trạm-tháng")
        axes[0].tick_params(axis="x", rotation=0)

        by_cty = alerts_df["country"].value_counts().sort_values()
        by_cty.plot(kind="barh", ax=axes[1], color="#f59e0b")
        axes[1].set_title("Số cảnh báo dị thường theo quốc gia")
        axes[1].set_xlabel("Số trạm-tháng")
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "09_canh_bao_di_thuong")


def run_step8(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 8 (B9): Block Bootstrap, 1-7 day horizon benchmark, error breakdown, and anomaly alerts."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    pred_path = paths.ml_dir / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError("Thiếu reports/ml/test_predictions.csv. Hãy chạy Bước 7 trước.")

    log("[Bước 8 / B9] Chạy đánh giá mở rộng: Block Bootstrap (5.000 lần), tầm 1–7 ngày & cảnh báo dị thường ...")
    test_preds = pd.read_csv(pred_path)

    boot_summary, boot_samples = _compute_block_bootstrap(test_preds)
    boot_summary.to_csv(paths.ml_dir / "bootstrap_skill_ci.csv", index=False, encoding="utf-8-sig")
    boot_samples.to_csv(paths.ml_dir / "bootstrap_skill_samples.csv", index=False, encoding="utf-8-sig")
    log(
        "  Block Bootstrap 5.000 lần: "
        + " | ".join(
            f"{int(r['block_size_days'])}d CI95=[{r['ci95_low_%']:.2f}%, {r['ci95_high_%']:.2f}%]"
            for _, r in boot_summary.iterrows()
        )
    )

    horizon_df = _evaluate_horizons_1_to_7(paths, log=log)
    horizon_df.to_csv(paths.ml_dir / "horizon_1_7_results.csv", index=False, encoding="utf-8-sig")

    alerts_df = _export_anomaly_alerts(paths)
    alerts_df.to_csv(paths.ml_dir / "canh_bao_di_thuong.csv", index=False, encoding="utf-8-sig")
    log(f"  Đã xuất {len(alerts_df)} cảnh báo dị thường -> reports/ml/canh_bao_di_thuong.csv")

    overall_err, by_country, by_station = _compute_error_breakdown(paths, test_preds)
    by_country.to_csv(paths.ml_dir / "error_by_country.csv", index=False, encoding="utf-8-sig")
    by_station.to_csv(paths.ml_dir / "error_by_station.csv", index=False, encoding="utf-8-sig")

    summary_payload = {
        "overall_test_error": overall_err,
        "bootstrap_ci": boot_summary.to_dict(orient="records"),
        "horizon_1_7": horizon_df.to_dict(orient="records"),
        "anomaly_alert_count": int(len(alerts_df)),
        "anomaly_threshold_c": ANOMALY_THRESHOLD_C,
    }
    (paths.ml_dir / "step5_analytics_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _plot_extended_figures(paths, boot_summary, boot_samples, horizon_df, alerts_df)

    log(f"[Bước 8 / B9] Hoàn tất trong {time.time() - t_total:.1f}s")
    return {
        "bootstrap_ci_7d": f"[{boot_summary.iloc[-1]['ci95_low_%']:.2f}%, {boot_summary.iloc[-1]['ci95_high_%']:.2f}%]",
        "horizon_day1_mae": float(horizon_df.loc[horizon_df["horizon_day"] == 1, "hgb_mae"].iloc[0]),
        "horizon_day7_mae": float(horizon_df.loc[horizon_df["horizon_day"] == 7, "hgb_mae"].iloc[0]),
        "anomaly_alerts": int(len(alerts_df)),
        "pct_within_1c": overall_err["pct_within_1c"],
    }
