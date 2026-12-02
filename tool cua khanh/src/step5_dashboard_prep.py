"""Step 5: Aggregate Gold daily data into Dashboard / Looker Studio CSV tables."""

from __future__ import annotations

import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import COUNTRY_EN, ProjectPaths, configure_headless_matplotlib, save_figure

LogFn = Callable[[str], None]


def run_step5(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 5 aggregation to produce the 5 dashboard CSVs and preview PNG."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    gold_path = paths.processed_dir / "daily_station.parquet"
    stations_path = paths.processed_dir / "stations.csv"
    if not gold_path.exists() or not stations_path.exists():
        raise FileNotFoundError("Thiếu daily_station.parquet hoặc data/processed/stations.csv cho Bước 5.")

    log("[Bước 5] Tổng hợp bảng Dashboard (ls_*.csv) từ lớp Gold ...")
    daily = pd.read_parquet(gold_path)
    stations = pd.read_csv(stations_path)
    daily["STATION"] = daily["STATION"].astype(str)
    daily["country"] = daily["country"].astype(str)

    st = stations.copy()
    st["country_en"] = st["country"].map(lambda c: COUNTRY_EN[c][0])
    st["country_iso2"] = st["country"].map(lambda c: COUNTRY_EN[c][1])
    st["lat_lon"] = st["LATITUDE"].round(4).astype(str) + ", " + st["LONGITUDE"].round(4).astype(str)
    st = st.rename(columns={"Station_name": "station_name", "LATITUDE": "lat", "LONGITUDE": "lon", "ELEVATION": "elevation_m"})
    st_cols = [
        "STATION", "station_name", "country", "country_en", "country_iso2",
        "lat", "lon", "lat_lon", "elevation_m", "dung_cho_dashboard", "dung_cho_ml", "dung_cho_mua",
    ]

    min_days = 20
    rain_share = 0.9

    d = daily.copy()
    d["month_start"] = d["date"].dt.to_period("M").dt.to_timestamp()
    full = d[d["full_day"]]

    m_full = full.groupby(["STATION", "month_start"]).agg(
        n_full_days=("temp_mean", "size"),
        temp_mean=("temp_mean", "mean"),
        temp_min=("temp_min", "mean"),
        rh_mean=("relative_humidity_mean", "mean"),
        dew_point_mean=("dew_point_temperature_mean", "mean"),
        wind_mean=("wind_speed_mean", "mean"),
        visibility_mean=("visibility_mean", "mean"),
        slp_mean=("sea_level_pressure_mean", "mean"),
    )
    m_tmax = d.groupby(["STATION", "month_start"]).agg(
        n_days_tmax=("temp_max", "count"),
        temp_max=("temp_max", "mean"),
        temp_max_abs=("temp_max", "max"),
    )
    m_rain = d.groupby(["STATION", "month_start"]).agg(
        n_days_rain_report=("rain_24h", "count"),
        rain_total=("rain_24h", "sum"),
        rain_days_1mm=("rain_24h", lambda s: (s >= 1).sum()),
        rain_max_day=("rain_24h", "max"),
    )

    monthly = m_tmax.join(m_full, how="left").join(m_rain, how="left").reset_index()
    monthly["n_full_days"] = monthly["n_full_days"].fillna(0).astype(int)
    monthly["days_in_month"] = monthly["month_start"].dt.days_in_month

    full_cols = ["temp_mean", "temp_min", "rh_mean", "dew_point_mean", "wind_mean", "visibility_mean", "slp_mean"]
    monthly.loc[monthly["n_full_days"] < min_days, full_cols] = np.nan
    monthly.loc[monthly["n_days_tmax"] < min_days, ["temp_max", "temp_max_abs"]] = np.nan
    rain_ok = monthly["n_days_rain_report"] >= rain_share * monthly["days_in_month"]
    monthly.loc[~rain_ok, ["rain_total", "rain_days_1mm", "rain_max_day"]] = np.nan

    monthly["month"] = monthly["month_start"].dt.month
    monthly["year"] = monthly["month_start"].dt.year
    for v in ["temp_mean", "temp_max"]:
        monthly[f"{v}_anomaly"] = monthly[v] - monthly.groupby(["STATION", "month"])[v].transform("mean")

    monthly = monthly.merge(st[st_cols], on="STATION", how="left")

    monthly["rain_for_country"] = monthly["rain_total"].where(monthly["dung_cho_mua"])
    country_month = (
        monthly.groupby(["country", "country_en", "country_iso2", "month_start", "year", "month"])
        .agg(
            temp_mean=("temp_mean", "mean"),
            n_st_temp=("temp_mean", "count"),
            temp_max=("temp_max", "mean"),
            n_st_tmax=("temp_max", "count"),
            temp_min=("temp_min", "mean"),
            rh_mean=("rh_mean", "mean"),
            wind_mean=("wind_mean", "mean"),
            temp_mean_anomaly=("temp_mean_anomaly", "mean"),
            temp_max_anomaly=("temp_max_anomaly", "mean"),
            rain_total=("rain_for_country", "mean"),
            n_st_rain=("rain_for_country", "count"),
        )
        .reset_index()
    )
    country_month.loc[country_month["n_st_rain"] < 3, "rain_total"] = np.nan

    climatology = (
        country_month.groupby(["country", "country_en", "month"])
        .agg(
            temp_mean=("temp_mean", "mean"),
            temp_max=("temp_max", "mean"),
            temp_min=("temp_min", "mean"),
            rh_mean=("rh_mean", "mean"),
            rain_total=("rain_total", "mean"),
        )
        .reset_index()
    )

    fixed = monthly[monthly["dung_cho_ml"]]
    st_year = (
        fixed.groupby(["STATION", "country", "country_en", "year"])
        .agg(temp_mean=("temp_mean", "mean"), temp_max=("temp_max", "mean"), n_months=("temp_mean", "count"))
        .reset_index()
    )
    st_year = st_year[st_year["n_months"] >= 10]
    annual = (
        st_year.groupby(["country", "country_en", "year"])
        .agg(temp_mean=("temp_mean", "mean"), temp_max=("temp_max", "mean"), n_stations=("STATION", "nunique"))
        .reset_index()
    )
    region = (
        st_year.groupby("year")
        .agg(temp_mean=("temp_mean", "mean"), temp_max=("temp_max", "mean"), n_stations=("STATION", "nunique"))
        .reset_index()
        .assign(country="Toàn vùng", country_en="Southeast Asia")
    )
    annual = pd.concat([annual, region], ignore_index=True)
    annual["temp_mean_vs_10y"] = annual["temp_mean"] - annual.groupby("country")["temp_mean"].transform("mean")

    summary = (
        monthly.groupby("STATION")
        .agg(
            temp_mean=("temp_mean", "mean"),
            temp_max=("temp_max", "mean"),
            temp_min=("temp_min", "mean"),
            rh_mean=("rh_mean", "mean"),
            wind_mean=("wind_mean", "mean"),
            n_months_temp=("temp_mean", "count"),
            n_months_rain=("rain_total", "count"),
            rain_month_mean=("rain_total", "mean"),
        )
        .reset_index()
    )
    summary["rain_annual_est"] = np.where(summary["n_months_rain"] >= 60, summary["rain_month_mean"] * 12, np.nan)
    summary["record_tmax"] = summary["STATION"].map(d.groupby("STATION")["temp_max"].max())
    summary = st[st_cols].merge(summary.drop(columns="rain_month_mean"), on="STATION", how="left")

    def _to_csv(df: pd.DataFrame, name: str) -> None:
        out = df.copy()
        for c in out.select_dtypes("datetime").columns:
            out[c] = out[c].dt.strftime("%Y-%m-%d")
        for c in out.select_dtypes("bool").columns:
            out[c] = out[c].map({True: "Có", False: "Không"})
        out.round(2).to_csv(paths.dashboard_dir / f"{name}.csv", index=False, encoding="utf-8")

    monthly_cols = [
        "STATION", "station_name", "country", "country_en", "country_iso2", "lat_lon", "elevation_m",
        "month_start", "year", "month", "temp_mean", "temp_max", "temp_min", "temp_max_abs",
        "temp_mean_anomaly", "temp_max_anomaly", "rh_mean", "dew_point_mean", "wind_mean", "visibility_mean",
        "slp_mean", "rain_total", "rain_days_1mm", "rain_max_day", "n_full_days", "n_days_tmax",
        "n_days_rain_report", "dung_cho_dashboard", "dung_cho_ml", "dung_cho_mua",
    ]
    _to_csv(monthly[monthly_cols], "ls_monthly_station")
    _to_csv(country_month, "ls_monthly_country")
    _to_csv(climatology, "ls_climatology_country")
    _to_csv(annual, "ls_annual_country")
    _to_csv(summary, "ls_station_summary")

    # Preview 2x2 dashboard chart
    cm = pd.read_csv(paths.dashboard_dir / "ls_monthly_country.csv", parse_dates=["month_start"])
    cl = pd.read_csv(paths.dashboard_dir / "ls_climatology_country.csv")
    an = pd.read_csv(paths.dashboard_dir / "ls_annual_country.csv")
    ss = pd.read_csv(paths.dashboard_dir / "ls_station_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    sns.lineplot(data=cl, x="month", y="temp_mean", hue="country", marker="o", ax=axes[0, 0], palette="tab10")
    axes[0, 0].set_title("Mùa: nhiệt độ TB theo tháng (TB 10 năm)")
    axes[0, 0].set_xticks(range(1, 13))
    axes[0, 0].legend(fontsize=7, ncol=2)

    reg = an[an["country"] == "Toàn vùng"]
    if len(reg):
        axes[0, 1].bar(reg["year"], reg["temp_mean_vs_10y"], color=np.where(reg["temp_mean_vs_10y"] >= 0, "#d62728", "#1f77b4"))
        axes[0, 1].set_xticks(reg["year"])
    axes[0, 1].set_title("Toàn vùng: nhiệt độ năm so với TB 10 năm (°C)")

    vn = cm[cm["country"] == "Việt Nam"]
    if len(vn):
        axes[1, 0].plot(vn["month_start"], vn["temp_max"], label="Tmax TB", color="#d62728")
        axes[1, 0].plot(vn["month_start"], vn["temp_mean"], label="T TB", color="#ff7f0e")
        axes[1, 0].plot(vn["month_start"], vn["temp_min"], label="Tmin TB", color="#1f77b4")
        axes[1, 0].legend()
    axes[1, 0].set_title("Việt Nam: nhiệt độ theo tháng 2016–2025")

    sc = axes[1, 1].scatter(ss["lon"], ss["lat"], c=ss["temp_max"], cmap="RdYlBu_r", s=25)
    fig.colorbar(sc, ax=axes[1, 1], label="Tmax TB (°C)")
    axes[1, 1].set_title("Bản đồ: Tmax TB 10 năm theo trạm")
    axes[1, 1].set_xlabel("Kinh độ")
    axes[1, 1].set_ylabel("Vĩ độ")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "05_xem_truoc_dashboard")

    log(f"[Bước 5] Hoàn tất trong {time.time() - t_total:.1f}s | Đã xuất 5 CSV vào {paths.dashboard_dir}")
    return {"monthly_station_rows": len(monthly), "station_summary_rows": len(summary)}
