"""Step 6: Feature engineering & temporal train/validation/test split."""

from __future__ import annotations

import json
import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import ProjectPaths, configure_headless_matplotlib, save_figure

LogFn = Callable[[str], None]

FEATURES = [
    "t_lag0", "t_lag1", "t_lag2", "t_lag7", "tmax_lag0", "tmin_lag0",
    "t_roll3", "t_roll7", "t_roll30",
    "dew_lag0", "rh_lag0", "wind_lag0", "slp_lag0", "slp_diff1", "rain_lag1",
    "doy_sin", "doy_cos", "month", "clim_t", "anom_lag0", "lat", "lon", "elevation",
]


def run_step6(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 6 feature engineering and export ml_features.parquet & feature_config.json."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    gold_path = paths.processed_dir / "daily_station.parquet"
    stations_path = paths.processed_dir / "stations.csv"
    if not gold_path.exists() or not stations_path.exists():
        raise FileNotFoundError("Thiếu daily_station.parquet hoặc data/processed/stations.csv cho Bước 6.")

    log("[Bước 6] Tạo 23 đặc trưng chuỗi thời gian & chia train/val/test ...")
    daily = pd.read_parquet(gold_path)
    stations = pd.read_csv(stations_path)
    daily["STATION"] = daily["STATION"].astype(str)

    ml_stations = stations.loc[stations["dung_cho_ml"], "STATION"].tolist()
    vars_needed = [
        "temp_mean", "temp_max", "temp_min", "dew_point_temperature_mean",
        "relative_humidity_mean", "wind_speed_mean", "sea_level_pressure_mean", "rain_24h",
    ]
    d = daily[daily["STATION"].isin(ml_stations)].copy()
    d.loc[~d["full_day"], [
        "temp_mean", "temp_min", "dew_point_temperature_mean",
        "relative_humidity_mean", "wind_speed_mean", "sea_level_pressure_mean",
    ]] = np.nan

    all_days = pd.date_range("2016-01-01", "2025-12-31", freq="D")
    full_index = pd.MultiIndex.from_product([ml_stations, all_days], names=["STATION", "date"])
    d = d.set_index(["STATION", "date"])[vars_needed].reindex(full_index).reset_index()
    d = d.sort_values(["STATION", "date"]).reset_index(drop=True)
    g = d.groupby("STATION")

    feat = pd.DataFrame({"STATION": d["STATION"], "date": d["date"]})
    feat["target_date"] = d["date"] + pd.Timedelta(days=1)
    feat["target"] = g["temp_mean"].shift(-1)

    feat["t_lag0"] = d["temp_mean"]
    feat["t_lag1"] = g["temp_mean"].shift(1)
    feat["t_lag2"] = g["temp_mean"].shift(2)
    feat["t_lag7"] = g["temp_mean"].shift(7)
    feat["tmax_lag0"] = d["temp_max"]
    feat["tmin_lag0"] = d["temp_min"]
    for w in [3, 7, 30]:
        feat[f"t_roll{w}"] = g["temp_mean"].transform(
            lambda s: s.rolling(w, min_periods=max(2, int(w * 2 / 3))).mean()
        )
    feat["dew_lag0"] = d["dew_point_temperature_mean"]
    feat["rh_lag0"] = d["relative_humidity_mean"]
    feat["wind_lag0"] = d["wind_speed_mean"]
    feat["slp_lag0"] = d["sea_level_pressure_mean"]
    feat["slp_diff1"] = d["sea_level_pressure_mean"] - g["sea_level_pressure_mean"].shift(1)
    feat["rain_lag1"] = g["rain_24h"].shift(1)

    doy = feat["target_date"].dt.dayofyear
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feat["month"] = feat["target_date"].dt.month

    st_info = stations.set_index("STATION")
    feat["lat"] = feat["STATION"].map(st_info["LATITUDE"])
    feat["lon"] = feat["STATION"].map(st_info["LONGITUDE"])
    feat["elevation"] = feat["STATION"].map(st_info["ELEVATION"])
    feat["country"] = feat["STATION"].map(st_info["country"])

    feat["split"] = np.select(
        [feat["target_date"] <= "2022-12-31", feat["target_date"] <= "2023-12-31", feat["target_date"] <= "2025-12-31"],
        ["train", "validation", "test"],
        default="ngoai_pham_vi",
    )
    feat = feat[feat["split"] != "ngoai_pham_vi"]

    train_part = d[d["date"] <= "2022-12-31"].assign(month=lambda x: x["date"].dt.month)
    clim_df = train_part.groupby(["STATION", "month"])["temp_mean"].mean().rename("clim_t").reset_index()
    clim_df.to_csv(paths.features_dir / "clim_monthly_train.csv", index=False, encoding="utf-8-sig")

    feat = feat.merge(clim_df, on=["STATION", "month"], how="left")
    feat["today_month"] = feat["date"].dt.month
    feat = feat.merge(
        clim_df.rename(columns={"month": "today_month", "clim_t": "clim_today"}),
        on=["STATION", "today_month"],
        how="left",
    )
    feat["anom_lag0"] = feat["t_lag0"] - feat["clim_today"]
    feat = feat.drop(columns=["clim_today", "today_month"])

    feat = feat.dropna(subset=["target", "t_lag0"]).reset_index(drop=True)

    train = feat[feat["split"] == "train"]
    if len(train):
        sample = train.sample(min(30_000, len(train)), random_state=0)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        axes[0].hexbin(sample["t_lag0"], sample["target"], gridsize=50, bins="log", cmap="viridis")
        axes[0].plot([10, 35], [10, 35], color="red", lw=1)
        axes[0].set_xlabel("Nhiệt độ hôm nay (°C)")
        axes[0].set_ylabel("Nhiệt độ ngày mai (°C)")
        axes[0].set_title("Hôm nay vs ngày mai")

        axes[1].hexbin(sample["clim_t"], sample["target"], gridsize=50, bins="log", cmap="viridis")
        axes[1].plot([10, 35], [10, 35], color="red", lw=1)
        axes[1].set_xlabel("Khí hậu trạm – tháng (°C)")
        axes[1].set_title("Khí hậu vs ngày mai")

        change = train["target"] - train["t_lag0"]
        axes[2].hist(change, bins=80, range=(-6, 6), color="#4C72B0")
        axes[2].set_title(f"Thay đổi ngày → ngày (TB |Δ| = {change.abs().mean():.2f} °C)")
        axes[2].set_xlabel("°C")
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "06_dac_trung")

    out_cols = ["STATION", "country", "date", "target_date", "split", "target"] + FEATURES
    feat[out_cols].to_parquet(paths.features_dir / "ml_features.parquet", index=False)
    (paths.features_dir / "feature_config.json").write_text(
        json.dumps(
            {
                "target": "target",
                "features": FEATURES,
                "split": {"train": "target_date <= 2022-12-31", "validation": "2023", "test": "2024-2025"},
                "stations": len(ml_stations),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    counts = feat["split"].value_counts().to_dict()
    log(f"[Bước 6] Hoàn tất trong {time.time() - t_total:.1f}s | {len(feat):,} dòng | split={counts}")
    return {"feature_rows": len(feat), "ml_stations": len(ml_stations), "split_counts": counts}
