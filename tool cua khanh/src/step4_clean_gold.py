"""Step 4: Cleaning flagged observations and building Gold daily station table."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from .config import ProjectPaths, configure_headless_matplotlib, save_figure

LogFn = Callable[[str], None]

VARS = [
    "temperature", "dew_point_temperature", "relative_humidity", "wind_speed",
    "visibility", "sea_level_pressure", "precipitation_24_hour", "wind_direction",
]
MEAN_VARS = [
    "temperature", "dew_point_temperature", "relative_humidity",
    "wind_speed", "visibility", "sea_level_pressure",
]
MIN_SLOTS = 6

DAILY_DICTIONARY = {
    "STATION": "Mã trạm GHCNh",
    "country": "Quốc gia",
    "date": "Ngày theo giờ địa phương",
    "year": "Năm",
    "month": "Tháng",
    "full_day": "True nếu nhiệt độ có ở ≥ 6/8 khung 3 giờ",
    "has_afternoon": "True nếu có đo nhiệt độ lúc 12–16 giờ",
    "n_slots_temp": "Số khung 3 giờ có nhiệt độ (0–8)",
    "n_obs_temp": "Số lần đo nhiệt độ hợp lệ trong ngày",
    "temp_mean": "Nhiệt độ trung bình ngày (°C), chỉ khi full_day",
    "temp_max": "Nhiệt độ cao nhất ngày (°C)",
    "temp_min": "Nhiệt độ thấp nhất ngày (°C), chỉ khi full_day",
    "dew_point_temperature_mean": "Điểm sương TB ngày (°C)",
    "relative_humidity_mean": "Độ ẩm TB ngày (%)",
    "wind_speed_mean": "Tốc độ gió TB ngày (m/s)",
    "wind_speed_max": "Tốc độ gió lớn nhất ngày (m/s), chỉ khi full_day",
    "visibility_mean": "Tầm nhìn TB ngày (km, METAR giới hạn 10 km)",
    "sea_level_pressure_mean": "Khí áp mực biển TB ngày (hPa)",
    "rain_24h": "Lượng mưa 24 giờ gán cho ngày (mm); NaN = không có bản tin",
}


def _read_and_clean(path: Path, cols: list[str], all_stations: list[str]):
    d = pd.read_parquet(path, columns=cols)
    log_counts = {}
    for v in VARS:
        bad = d[v].notna() & (d[f"flag_{v}"] != "ok")
        log_counts[v] = (int(d[v].notna().sum()), int(bad.sum()))
        d.loc[bad, v] = np.nan
    d = d.drop(columns=[f"flag_{v}" for v in VARS])
    d["STATION"] = d["STATION"].astype(str).astype(pd.CategoricalDtype(all_stations))
    return d, log_counts


def run_step4(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 4 cleaning & transformation to Gold daily_station.parquet."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    qc_files = sorted(paths.qc_dir.glob("ghcnh_qc_*.parquet"))
    stations_qc_path = paths.interim_dir / "stations_qc.csv"
    if not qc_files or not stations_qc_path.exists():
        raise FileNotFoundError("Thiếu ghcnh_qc_*.parquet hoặc stations_qc.csv cho Bước 4.")

    cols = ["STATION", "DATE", "local_time"] + VARS + [f"flag_{v}" for v in VARS]
    missing = [c for c in cols if c not in pq.read_schema(qc_files[0]).names]
    if missing:
        raise ValueError(f"Thiếu cột trong ghcnh_qc: {missing}")

    stations = pd.read_csv(stations_qc_path)
    all_stations = sorted(stations["STATION"])

    log(f"[Bước 4] Làm sạch và tổng hợp {len(qc_files)} năm thành bảng ngày Gold ...")
    parts, logs = [], []
    for p in qc_files:
        d, clean_counts = _read_and_clean(p, cols, all_stations)
        parts.append(d)
        logs.append(clean_counts)
    df = pd.concat(parts, ignore_index=True)
    del parts

    clean_log = pd.DataFrame(
        [
            {
                "bien": v,
                "co_gia_tri_truoc": sum(l[v][0] for l in logs),
                "bi_lam_rong": sum(l[v][1] for l in logs),
            }
            for v in VARS
        ]
    )
    clean_log["con_lai"] = clean_log["co_gia_tri_truoc"] - clean_log["bi_lam_rong"]
    clean_log["ty_le_lam_rong_%"] = (clean_log["bi_lam_rong"] / clean_log["co_gia_tri_truoc"].replace(0, np.nan) * 100).round(3)
    clean_log.to_csv(paths.quality_dir / "cleaning_summary.csv", index=False, encoding="utf-8-sig")

    df["local_date"] = df["local_time"].dt.floor("D")
    df["slot"] = (df["local_time"].dt.hour // 3).astype("int8")
    keys = ["STATION", "local_date"]

    slot_mean = df.groupby(keys + ["slot"], observed=True)[MEAN_VARS].mean()
    g = slot_mean.groupby(level=keys, observed=True)
    daily_mean = g.mean()
    n_slots = g.count()
    daily_mean = daily_mean.where(n_slots >= MIN_SLOTS)
    daily_mean.columns = [f"{c}_mean" for c in MEAN_VARS]

    hour = df["local_time"].dt.hour
    df["afternoon_temp"] = df["temperature"].where(hour.between(12, 15))
    extremes = df.groupby(keys, observed=True).agg(
        temp_max=("temperature", "max"),
        temp_min=("temperature", "min"),
        wind_speed_max=("wind_speed", "max"),
        n_obs_temp=("temperature", "count"),
        n_afternoon=("afternoon_temp", "count"),
    )

    daily = daily_mean.join(n_slots["temperature"].rename("n_slots_temp")).join(extremes).reset_index()
    daily["full_day"] = daily["n_slots_temp"] >= MIN_SLOTS
    daily["has_afternoon"] = daily["n_afternoon"] > 0

    daily.loc[~daily["full_day"], ["temp_min", "wind_speed_max"]] = np.nan
    daily.loc[~daily["full_day"] & ~daily["has_afternoon"], "temp_max"] = np.nan
    daily = daily.drop(columns=["n_afternoon"]).rename(columns={"temperature_mean": "temp_mean"})

    too_high = daily["full_day"] & (daily["temp_max"] - daily["temp_mean"] > 15)
    too_low = daily["full_day"] & (daily["temp_mean"] - daily["temp_min"] > 15)
    daily.loc[too_high, "temp_max"] = np.nan
    daily.loc[too_low, "temp_min"] = np.nan

    med_tmax = daily.groupby(["STATION", daily["local_date"].dt.month], observed=True)["temp_max"].transform("median")
    odd = ~daily["full_day"] & (daily["temp_max"] - med_tmax > 10)
    daily.loc[odd, "temp_max"] = np.nan

    # 24h rain transformation
    rain = df.loc[df["precipitation_24_hour"].notna(), ["STATION", "DATE", "local_time", "precipitation_24_hour"]].copy()
    if len(rain):
        rain["utc_hour"] = rain["DATE"].dt.hour
        main_hour = rain.groupby("STATION", observed=True)["utc_hour"].agg(lambda s: s.value_counts().idxmax())
        rain = rain[rain["utc_hour"] == rain["STATION"].map(main_hour).astype("int64")]
        report_hour_local = rain["local_time"].dt.hour
        rain["local_date"] = rain["local_time"].dt.floor("D") - pd.to_timedelta(
            (report_hour_local < 12).astype(int), unit="D"
        )
        rain = rain.groupby(["STATION", "local_date"], observed=True)["precipitation_24_hour"].first().rename("rain_24h").reset_index()
        daily = daily.merge(rain, on=["STATION", "local_date"], how="outer")
    else:
        daily["rain_24h"] = np.nan

    daily["full_day"] = daily["full_day"].eq(True)
    daily["has_afternoon"] = daily["has_afternoon"].eq(True)
    for c in ["n_slots_temp", "n_obs_temp"]:
        daily[c] = daily[c].fillna(0).astype("int16")

    daily = daily[(daily["local_date"] >= "2016-01-01") & (daily["local_date"] <= "2025-12-31")].copy()
    daily["STATION"] = daily["STATION"].astype(str)
    daily = daily.merge(stations[["STATION", "country"]], on="STATION", how="left")
    daily["year"] = daily["local_date"].dt.year.astype("int16")
    daily["month"] = daily["local_date"].dt.month.astype("int8")
    daily = daily.rename(columns={"local_date": "date"})

    order = list(DAILY_DICTIONARY.keys())
    daily = daily[order].sort_values(["STATION", "date"]).reset_index(drop=True)
    float_cols = daily.select_dtypes("float").columns
    daily[float_cols] = daily[float_cols].astype("float32").round(2)
    daily["STATION"] = daily["STATION"].astype("category")
    daily["country"] = daily["country"].astype("category")

    if daily.duplicated(["STATION", "date"]).any():
        raise ValueError("Phát hiện trùng khóa (STATION, date) trong bảng Gold!")

    daily.to_parquet(paths.processed_dir / "daily_station.parquet", index=False)

    dim_station = stations[
        [
            "STATION", "Station_name", "country", "LATITUDE", "LONGITUDE", "ELEVATION",
            "utc_offset", "so_nam_T_tot", "so_nam_mua_tot", "dung_cho_ml", "dung_cho_dashboard", "dung_cho_mua",
        ]
    ]
    dim_station.to_csv(paths.processed_dir / "stations.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(
        {
            "column": list(DAILY_DICTIONARY),
            "mo_ta": list(DAILY_DICTIONARY.values()),
            "dtype": daily.dtypes.astype(str).values,
            "%_co_gia_tri": (daily.notna().mean() * 100).round(1).values,
        }
    ).to_csv(paths.processed_dir / "data_dictionary_daily.csv", index=False, encoding="utf-8-sig")

    # Example station chart: Ha Dong (VMM00048825)
    st = "VMM00048825"
    one = daily[daily["STATION"].astype(str) == st].set_index("date")
    if len(one):
        fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
        axes[0].fill_between(one.index, one["temp_min"], one["temp_max"], color="#f4a582", alpha=0.6, label="Tmin – Tmax")
        axes[0].plot(one.index, one["temp_mean"], color="#b2182b", lw=0.6, label="Tmean")
        axes[0].set_ylabel("°C")
        axes[0].legend(loc="lower left")
        axes[0].set_title("Hà Đông (VMM00048825) — bảng Gold theo ngày")
        axes[1].vlines(one.index, 0, one["rain_24h"], color="#2166ac", lw=0.8)
        axes[1].set_ylabel("Mưa 24 giờ (mm)")
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "04_ha_dong_theo_ngay")

    log(f"[Bước 4] Hoàn tất Gold trong {time.time() - t_total:.1f}s | {len(daily):,} dòng × {daily.shape[1]} cột.")
    return {"gold_rows": len(daily), "gold_cols": daily.shape[1]}
