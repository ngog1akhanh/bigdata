"""Step 2: Data Understanding & Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import time
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from .config import (
    ProjectPaths,
    add_utc_offset,
    configure_headless_matplotlib,
    save_figure,
)

LogFn = Callable[[str], None]


def run_step2(paths: ProjectPaths, log: LogFn = print) -> dict:
    """Execute Step 2 EDA on ghcnh_core Parquet files and export tables & 12 PNG figures."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.dpi"] = 100
    t_total = time.time()

    core_files = sorted(paths.core_dir.glob("ghcnh_core_*.parquet"))
    stations_path = paths.interim_dir / "stations.csv"
    if not core_files or not stations_path.exists():
        raise FileNotFoundError("Thiếu ghcnh_core_*.parquet hoặc stations.csv. Hãy chạy Bước 1 hoặc đồng bộ output Bước 1.")

    value_cols = [
        "temperature", "dew_point_temperature", "relative_humidity",
        "wind_speed", "wind_direction", "visibility", "sea_level_pressure",
    ]
    code_cols = ["wind_direction_Measurement_Code", "temperature_Report_Type"]
    cols = ["STATION", "DATE"] + value_cols + code_cols

    available = pq.read_schema(core_files[0]).names
    missing = [c for c in cols if c not in available]
    if missing:
        raise ValueError(f"Parquet thiếu cột: {missing}")

    log(f"[Bước 2] Đang đọc {len(core_files)} file core Parquet ...")
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in core_files], ignore_index=True)

    stations = pd.read_csv(stations_path)
    stations.loc[stations["ELEVATION"] <= -999, "ELEVATION"] = np.nan
    stations = add_utc_offset(stations)

    country_order = sorted(stations["country"].unique())
    palette = dict(zip(country_order, sns.color_palette("tab10", len(country_order))))

    country_of = stations.set_index("STATION")["country"]
    offset_of = stations.set_index("STATION")["utc_offset"]

    df["country"] = df["STATION"].map(country_of).astype("category")
    offset_hours = df["STATION"].map(offset_of).astype("float64")
    df["local_time"] = df["DATE"] + pd.to_timedelta(offset_hours, unit="h")
    df["local_date"] = df["local_time"].dt.floor("D")
    df["year"] = df["local_time"].dt.year.astype("int16")
    df["month"] = df["local_time"].dt.month.astype("int8")
    df["hour"] = df["local_time"].dt.hour.astype("int8")
    del offset_hours

    df["wind_direction"] = df["wind_direction"].where(df["wind_direction"] != 999)

    # 1. Outliers table
    plausible = {
        "temperature": (0, 50),
        "dew_point_temperature": (-10, 35),
        "relative_humidity": (1, 100),
        "wind_speed": (0, 50),
        "sea_level_pressure": (950, 1050),
    }
    outlier_rows = []
    for col, (lo, hi) in plausible.items():
        out = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        top = df.loc[out, "STATION"].astype(str).value_counts().head(3)
        outlier_rows.append(
            {
                "bien": col,
                "khoang_hop_ly": f"{lo} – {hi}",
                "so_gia_tri_ngoai_khoang": int(out.sum()),
                "ty_le_%": round(out.sum() / max(df[col].notna().sum(), 1) * 100, 4),
                "min": df[col].min(),
                "max": df[col].max(),
                "tram_nhieu_nhat": ", ".join(f"{k} ({v})" for k, v in top.items()),
            }
        )
    pd.DataFrame(outlier_rows).to_csv(paths.eda_dir / "eda_outliers.csv", index=False, encoding="utf-8-sig")

    # 2. Observation hours heatmap
    hour_share = pd.crosstab(
        df.loc[df["temperature"].notna(), "country"],
        df.loc[df["temperature"].notna(), "hour"],
        normalize="index",
    ) * 100
    fig, ax = plt.subplots(figsize=(13, 4.5))
    sns.heatmap(hour_share, cmap="Blues", ax=ax, cbar_kws={"label": "% số lần đo"})
    ax.set_title("Các giờ có quan trắc nhiệt độ (giờ địa phương) theo quốc gia")
    ax.set_xlabel("Giờ địa phương")
    ax.set_ylabel("")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_gio_quan_trac")

    # 3. Daily 3-hour slot summary
    df["slot"] = (df["hour"] // 3).astype("int8")
    slot_means = df.groupby(["STATION", "local_date", "slot"], observed=True)[
        ["temperature", "relative_humidity", "wind_speed"]
    ].mean()
    g = slot_means.groupby(level=["STATION", "local_date"], observed=True)
    daily = pd.DataFrame(
        {
            "temp_mean": g["temperature"].mean(),
            "rh_mean": g["relative_humidity"].mean(),
            "wind_mean": g["wind_speed"].mean(),
            "n_slots": g["temperature"].count(),
        }
    )
    extremes = df.groupby(["STATION", "local_date"], observed=True)["temperature"].agg(
        temp_max="max", temp_min="min", n_obs="count"
    )
    daily = daily.join(extremes).reset_index()
    daily["STATION"] = daily["STATION"].astype(str)
    daily["country"] = daily["STATION"].map(country_of)
    daily["year"] = daily["local_date"].dt.year
    daily["month"] = daily["local_date"].dt.month
    daily["full_day"] = daily["n_slots"] >= 6
    del slot_means, g, extremes

    # 4. Histograms
    hist_cols = {
        "temperature": "Nhiệt độ (°C)",
        "dew_point_temperature": "Điểm sương (°C)",
        "relative_humidity": "Độ ẩm tương đối (%)",
        "wind_speed": "Tốc độ gió (m/s)",
        "visibility": "Tầm nhìn (km)",
        "sea_level_pressure": "Khí áp mực biển (hPa)",
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (col, label) in zip(axes.ravel(), hist_cols.items()):
        s = df[col].dropna()
        if len(s):
            lo, hi = s.quantile([0.001, 0.999])
            ax.hist(s[(s >= lo) & (s <= hi)], bins=60, color="#4C72B0")
            ax.axvline(s.median(), color="crimson", ls="--", lw=1.2, label=f"trung vị = {s.median():.1f}")
            ax.legend(fontsize=8)
        ax.set_title(label)
    fig.suptitle("Phân phối các biến chính (dữ liệu theo giờ, 2016–2025)")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_histogram")

    # 5. Diurnal cycle
    diurnal = df.groupby(["country", "hour"], observed=True)[["temperature", "relative_humidity"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    sns.lineplot(data=diurnal, x="hour", y="temperature", hue="country", ax=axes[0], palette=palette, hue_order=country_order)
    sns.lineplot(data=diurnal, x="hour", y="relative_humidity", hue="country", ax=axes[1], palette=palette, hue_order=country_order, legend=False)
    axes[0].set_title("Nhiệt độ trung bình theo giờ trong ngày")
    axes[0].set_ylabel("°C")
    axes[1].set_title("Độ ẩm trung bình theo giờ trong ngày")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("Giờ địa phương")
        ax.set_xticks(range(0, 24, 3))
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_chu_ky_ngay")

    # 6. Seasonal cycle
    daily_ok = daily[daily["full_day"]].copy()
    monthly_clim = (
        daily_ok.groupby(["country", "month"])[["temp_mean", "temp_max", "temp_min", "rh_mean"]]
        .mean()
        .reset_index()
    )
    monthly_clim.to_csv(paths.eda_dir / "eda_monthly_climatology.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    sns.lineplot(data=monthly_clim, x="month", y="temp_mean", hue="country", marker="o", ax=axes[0], palette=palette, hue_order=country_order)
    sns.lineplot(data=monthly_clim, x="month", y="rh_mean", hue="country", marker="o", ax=axes[1], palette=palette, hue_order=country_order, legend=False)
    axes[0].set_title("Nhiệt độ trung bình ngày theo tháng")
    axes[0].set_ylabel("°C")
    axes[1].set_title("Độ ẩm trung bình ngày theo tháng")
    axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("Tháng")
        ax.set_xticks(range(1, 13))
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_chu_ky_mua")

    # 7. Annual trend
    years = sorted(int(y) for y in daily_ok["year"].unique() if 2016 <= y <= 2025)
    station_year = (
        daily_ok[daily_ok["year"].isin(years)]
        .groupby(["country", "STATION", "year"])
        .agg(temp_mean=("temp_mean", "mean"), n_days=("temp_mean", "size"))
        .reset_index()
    )
    good = station_year[station_year["n_days"] >= 300]
    n_good_years = good.groupby("STATION")["year"].nunique()
    fixed_stations = n_good_years[n_good_years == len(years)].index
    panel = good[good["STATION"].isin(fixed_stations)]

    if len(panel) > 0 and len(years) >= 2:
        region_year = panel.groupby("year")["temp_mean"].mean()
        slope, intercept = np.polyfit(region_year.index, region_year.values, 1)
        trend_rows = []
        for country, sub in panel.groupby("country"):
            yearly = sub.groupby("year")["temp_mean"].mean()
            if len(yearly) >= 2:
                trend_rows.append(
                    {
                        "country": country,
                        "so_tram": sub["STATION"].nunique(),
                        "T_dau": yearly.iloc[0],
                        "T_cuoi": yearly.iloc[-1],
                        "xu_huong_C_per_10_nam": np.polyfit(yearly.index, yearly.values, 1)[0] * 10,
                    }
                )
        trend = pd.DataFrame(trend_rows).sort_values("xu_huong_C_per_10_nam", ascending=False).round(2)
        trend.to_csv(paths.eda_dir / "eda_annual_trend.csv", index=False, encoding="utf-8-sig")

        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(region_year.index, region_year.values, marker="o", label="Trung bình bộ trạm cố định")
        ax.plot(
            region_year.index, intercept + slope * region_year.index,
            ls="--", color="crimson", label=f"Đường xu hướng ({slope * 10:+.2f} °C/10 năm)",
        )
        ax.set_title("Nhiệt độ trung bình năm — Đông Nam Á (các trạm đủ 10 năm)")
        ax.set_xlabel("Năm")
        ax.set_ylabel("°C")
        ax.set_xticks(years)
        ax.legend()
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "02_xu_huong_nam")

        # 8. Monthly anomaly
        sm = (
            daily_ok[daily_ok["STATION"].isin(fixed_stations) & daily_ok["year"].isin(years)]
            .groupby(["STATION", "year", "month"])
            .agg(temp=("temp_mean", "mean"), n_days=("temp_mean", "size"))
            .reset_index()
        )
        sm = sm[sm["n_days"] >= 20]
        sm["clim"] = sm.groupby(["STATION", "month"])["temp"].transform("mean")
        sm["anomaly"] = sm["temp"] - sm["clim"]
        anom = sm.groupby(["year", "month"])["anomaly"].mean()
        anom.index = pd.to_datetime(
            pd.DataFrame({"year": anom.index.get_level_values(0), "month": anom.index.get_level_values(1), "day": 1})
        )
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.bar(anom.index, anom.values, width=25, color=np.where(anom.values >= 0, "#d62728", "#1f77b4"))
        ax.plot(anom.rolling(12, center=True).mean(), color="black", lw=1.5, label="Trung bình trượt 12 tháng")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title("Anomaly nhiệt độ hằng tháng — bộ trạm cố định (so với TB 2016–2025 cùng tháng)")
        ax.set_ylabel("°C")
        ax.legend()
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "02_anomaly_thang")

    # 9. Country boxplot & summary
    order = daily_ok.groupby("country")["temp_mean"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.boxplot(data=daily_ok, x="country", y="temp_mean", order=order, ax=ax, fliersize=1, color="#8fb3d9")
    ax.set_title("Nhiệt độ trung bình ngày theo quốc gia (ngày đủ dữ liệu)")
    ax.set_xlabel("")
    ax.set_ylabel("°C")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_boxplot_quoc_gia")

    vis = df.groupby("country", observed=True)["visibility"].mean()
    country_summary = (
        daily_ok.groupby("country")
        .agg(
            so_tram=("STATION", "nunique"),
            so_ngay=("temp_mean", "size"),
            T_tb=("temp_mean", "mean"),
            Tmax_tb=("temp_max", "mean"),
            Tmin_tb=("temp_min", "mean"),
            RH_tb=("rh_mean", "mean"),
            gio_tb=("wind_mean", "mean"),
        )
        .join(vis.rename("tam_nhin_tb_km"))
        .sort_values("T_tb")
    )
    country_summary.round(2).to_csv(paths.eda_dir / "eda_country_summary.csv", encoding="utf-8-sig")

    # 10. Station summary & elevation/latitude scatter
    station_summary = (
        daily_ok.groupby("STATION")
        .agg(
            so_ngay=("temp_mean", "size"),
            T_tb=("temp_mean", "mean"),
            Tmax_tb=("temp_max", "mean"),
            Tmin_tb=("temp_min", "mean"),
            RH_tb=("rh_mean", "mean"),
        )
        .reset_index()
        .merge(stations[["STATION", "Station_name", "country", "LATITUDE", "LONGITUDE", "ELEVATION"]], on="STATION")
    )
    station_summary = station_summary[station_summary["so_ngay"] >= 365]
    station_summary.round(2).to_csv(paths.eda_dir / "eda_station_summary.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(data=station_summary, x="ELEVATION", y="T_tb", hue="country", palette=palette, hue_order=country_order, ax=axes[0])
    sns.scatterplot(data=station_summary, x="LATITUDE", y="T_tb", hue="country", palette=palette, hue_order=country_order, ax=axes[1], legend=False)
    axes[0].set_title("Nhiệt độ trung bình theo độ cao trạm")
    axes[0].set_xlabel("Độ cao (m)")
    axes[0].set_ylabel("°C")
    axes[1].set_title("Nhiệt độ trung bình theo vĩ độ")
    axes[1].set_xlabel("Vĩ độ (°)")
    axes[1].set_ylabel("°C")
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_do_cao_vi_do")

    # 11. Correlation & hexbin
    corr_cols = ["temperature", "dew_point_temperature", "relative_humidity", "wind_speed", "visibility", "sea_level_pressure"]
    sample = df[corr_cols].sample(n=min(500_000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(sample.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Ma trận tương quan (mẫu đến 500.000 quan trắc theo giờ)")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_tuong_quan")

    fig, ax = plt.subplots(figsize=(7, 5))
    hb = ax.hexbin(sample["temperature"], sample["relative_humidity"], gridsize=60, bins="log", cmap="viridis", extent=(15, 40, 20, 100))
    fig.colorbar(hb, ax=ax, label="số quan trắc (log)")
    ax.set_xlabel("Nhiệt độ (°C)")
    ax.set_ylabel("Độ ẩm (%)")
    ax.set_title("Nhiệt độ và độ ẩm")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_nhiet_do_do_am")

    # 12. Wind rose (monsoon Jan vs Jul)
    mainland = ["Việt Nam", "Thái Lan", "Lào", "Campuchia", "Myanmar"]
    dir_names = ["B", "BĐB", "ĐB", "ĐĐB", "Đ", "ĐĐN", "ĐN", "NĐN", "N", "NTN", "TN", "TTN", "T", "TTB", "TB", "BTB"]
    wind = df.loc[df["country"].isin(mainland) & df["month"].isin([1, 7]) & (df["wind_speed"] > 0), ["month", "wind_direction"]].dropna()
    wind["sector"] = (((wind["wind_direction"] % 360) + 11.25) // 22.5).astype(int) % 16

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), subplot_kw={"projection": "polar"})
    for ax, m in zip(axes, [1, 7]):
        freq = wind.loc[wind["month"] == m, "sector"].value_counts(normalize=True).reindex(range(16), fill_value=0) * 100
        angles = np.deg2rad(np.arange(16) * 22.5)
        ax.bar(angles, freq.values, width=np.deg2rad(22.5), color="#4C72B0", edgecolor="white")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(angles)
        ax.set_xticklabels(dir_names, fontsize=8)
        ax.set_title(f"Tháng {m} — {len(wind[wind['month'] == m]):,} quan trắc", pad=15)
    fig.suptitle("Tần suất hướng gió thổi tới — trạm lục địa Đông Nam Á")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_hoa_gio")

    # 13. Rainfall monthly
    rain_cols = ["STATION", "DATE", "precipitation_24_hour", "precipitation_24_hour_Measurement_Code"]
    rain = pd.concat([pd.read_parquet(p, columns=rain_cols) for p in core_files], ignore_index=True).dropna(subset=["precipitation_24_hour"])
    rain["STATION"] = rain["STATION"].astype(str)
    rain["country"] = rain["STATION"].map(country_of)
    rain["utc_hour"] = rain["DATE"].dt.hour
    main_hour = rain.groupby("STATION")["utc_hour"].agg(lambda s: s.value_counts().idxmax())
    r1 = rain[(rain["utc_hour"] == rain["STATION"].map(main_hour)) & (rain["precipitation_24_hour"] <= 500)].copy()
    r1["month"] = r1["DATE"].dt.month
    rain_month = r1.groupby(["country", "month"]).agg(mua_tb=("precipitation_24_hour", "mean"), so_ban_tin=("precipitation_24_hour", "size")).reset_index()
    rain_month = rain_month[rain_month["so_ban_tin"] >= 50]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.lineplot(data=rain_month, x="month", y="mua_tb", hue="country", marker="o", palette=palette, hue_order=country_order, ax=ax)
    ax.set_title("Lượng mưa 24 giờ trung bình theo tháng")
    ax.set_xlabel("Tháng")
    ax.set_ylabel("mm / ngày")
    ax.set_xticks(range(1, 13))
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "02_mua_theo_thang")

    log(f"[Bước 2] Hoàn tất EDA trong {time.time() - t_total:.1f}s | Xuất 5 CSV và 12 biểu đồ PNG.")
    return {"eda_rows": len(df), "station_summary_count": len(station_summary)}
