"""Step 3: Data Quality Check (8 quality flags) and station completeness selection."""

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

VALUE_VARS = [
    "temperature", "dew_point_temperature", "relative_humidity", "wind_speed",
    "wind_direction", "visibility", "sea_level_pressure", "precipitation_24_hour",
]
PLAUSIBLE = {
    "temperature": (0, 50),
    "dew_point_temperature": (-10, 35),
    "relative_humidity": (1, 100),
    "wind_speed": (0, 50),
    "wind_direction": (1, 360),
    "visibility": (0, 100),
    "sea_level_pressure": (950, 1050),
    "precipitation_24_hour": (0, 500),
}
BAD_QC = {"2", "3", "5"}
BAD_RH_LETTERS = {"f", "o"}
SPIKE_C, SPIKE_GAP_H = 8, 3
STUCK_N, STUCK_HOURS = 12, 48
TD_TOLERANCE = 1.0
QC_PARAMS = dict(
    SPIKE_C=SPIKE_C,
    SPIKE_GAP_H=SPIKE_GAP_H,
    STUCK_N=STUCK_N,
    STUCK_HOURS=STUCK_HOURS,
    TD_TOLERANCE=TD_TOLERANCE,
    PLAUSIBLE=PLAUSIBLE,
)


def _set_flag(flags: pd.DataFrame, var: str, mask, name: str) -> None:
    flags.loc[np.asarray(mask, dtype=bool), var] = name


def _qc_code_mask(df: pd.DataFrame, var: str) -> pd.Series:
    code = df[f"{var}_Quality_Code"].astype("object").astype(str)
    bad = BAD_RH_LETTERS | BAD_QC if var == "relative_humidity" else BAD_QC
    return code.isin(bad)


def _spike_mask(df: pd.DataFrame, var: str, ok: pd.Series):
    s = df.loc[ok, ["STATION", "DATE", var]].sort_values(["STATION", "DATE"])
    g = s.groupby("STATION", observed=True)
    d_prev = s[var] - g[var].shift(1)
    d_next = s[var] - g[var].shift(-1)
    gap_prev = s["DATE"] - g["DATE"].shift(1)
    gap_next = g["DATE"].shift(-1) - s["DATE"]
    max_gap = pd.Timedelta(hours=SPIKE_GAP_H)
    is_spike = (
        (d_prev.abs() >= SPIKE_C)
        & (d_next.abs() >= SPIKE_C)
        & (np.sign(d_prev) == np.sign(d_next))
        & (gap_prev <= max_gap)
        & (gap_next <= max_gap)
    )
    return df.index.isin(s.index[is_spike])


def _stuck_mask(df: pd.DataFrame, var: str, ok: pd.Series):
    s = df.loc[ok, ["STATION", "DATE", var]].sort_values(["STATION", "DATE"])
    g = s.groupby("STATION", observed=True)
    new_run = (s[var] != g[var].shift(1)) | (s["STATION"] != s["STATION"].shift(1))
    run_id = new_run.cumsum()
    runs = s.groupby(run_id)["DATE"].agg(["size", "min", "max"])
    bad_runs = runs[
        (runs["size"] >= STUCK_N) & (runs["max"] - runs["min"] >= pd.Timedelta(hours=STUCK_HOURS))
    ].index
    return df.index.isin(s.index[run_id.isin(bad_runs)])


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the 8 quality rules and return flag_<var> categorical columns."""
    flags = pd.DataFrame(index=df.index)
    for var in VALUE_VARS:
        flags[var] = pd.Series("ok", index=df.index, dtype="object")

    lo, hi = PLAUSIBLE["temperature"]
    t_ok = df["temperature"].notna() & df["temperature"].between(lo, hi) & ~_qc_code_mask(df, "temperature")
    _set_flag(flags, "temperature", _stuck_mask(df, "temperature", t_ok), "lap_gia_tri")
    _set_flag(flags, "temperature", _spike_mask(df, "temperature", t_ok), "dot_bien")

    _set_flag(
        flags,
        "dew_point_temperature",
        df["dew_point_temperature"] > df["temperature"] + TD_TOLERANCE,
        "td_lon_hon_t",
    )

    for var in VALUE_VARS:
        v_lo, v_hi = PLAUSIBLE[var]
        _set_flag(flags, var, df[var].notna() & ~df[var].between(v_lo, v_hi), "ngoai_khoang")
        _set_flag(flags, var, _qc_code_mask(df, var), "ma_qc")

    parent_bad = ((flags["temperature"] != "ok") & df["temperature"].notna()) | (
        (flags["dew_point_temperature"] != "ok") & df["dew_point_temperature"].notna()
    )
    _set_flag(flags, "relative_humidity", parent_bad & (flags["relative_humidity"] == "ok"), "phu_thuoc")
    _set_flag(flags, "wind_direction", df["wind_direction"] == 999, "khong_xac_dinh")

    for var in VALUE_VARS:
        _set_flag(flags, var, df[var].isna(), "thieu")

    return flags.add_prefix("flag_").astype("category")


def _summarize_year(df: pd.DataFrame, flags: pd.DataFrame, year: int) -> dict:
    flag_counts = {v: flags[f"flag_{v}"].value_counts() for v in VALUE_VARS}

    good_t = df.loc[flags["flag_temperature"] == "ok", ["STATION", "local_time"]]
    slots = (
        good_t.assign(local_date=good_t["local_time"].dt.floor("D"), slot=good_t["local_time"].dt.hour // 3)
        .drop_duplicates(["STATION", "local_date", "slot"])
        .groupby(["STATION", "local_date"], observed=True)
        .size()
    )
    full_days = (slots >= 6).groupby(level="STATION", observed=True).sum()

    r = df.loc[flags["flag_precipitation_24_hour"] == "ok", ["STATION", "DATE", "precipitation_24_hour"]].copy()
    r["hour"] = r["DATE"].dt.hour
    if len(r):
        main_hour = r.groupby("STATION", observed=True)["hour"].agg(lambda s: s.value_counts().idxmax())
        r = r[r["hour"] == r["STATION"].map(main_hour).astype(float)]
        rain = r.groupby("STATION", observed=True)["precipitation_24_hour"].agg(
            n_rain_reports="size", zero_share=lambda s: (s == 0).mean()
        )
    else:
        rain = pd.DataFrame(columns=["n_rain_reports", "zero_share"])

    return {
        "year": year,
        "n_rows": len(df),
        "flag_counts": flag_counts,
        "full_days": full_days.rename("full_days"),
        "rain": rain,
        "n_duplicates": int(df.duplicated(["STATION", "DATE"]).sum()),
    }


def _add_up(series_list: list[pd.Series]) -> pd.Series:
    return pd.concat(series_list).groupby(level=0, observed=True).sum()


def run_step3(paths: ProjectPaths, force: bool = False, log: LogFn = print) -> dict:
    """Execute Step 3 QC flagging and export ghcnh_qc Parquet files, tables, and 3 PNGs."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()

    core_files = sorted(paths.core_dir.glob("ghcnh_core_*.parquet"))
    stations_path = paths.interim_dir / "stations.csv"
    if not core_files or not stations_path.exists():
        raise FileNotFoundError("Thiếu ghcnh_core_*.parquet hoặc stations.csv cho Bước 3.")

    read_cols = (
        ["STATION", "DATE"]
        + VALUE_VARS
        + [f"{v}_Quality_Code" for v in VALUE_VARS]
        + [f"{v}_Source_Code" for v in ["temperature", "dew_point_temperature", "wind_speed", "sea_level_pressure"]]
        + ["precipitation_24_hour_Measurement_Code", "wind_direction_Measurement_Code"]
    )
    available = pq.read_schema(core_files[0]).names
    missing = [c for c in read_cols if c not in available]
    if missing:
        raise ValueError(f"Thiếu cột trong core Parquet: {missing}")

    stations = add_utc_offset(pd.read_csv(stations_path))
    offset_of = stations.set_index("STATION")["utc_offset"]
    country_of = stations.set_index("STATION")["country"]

    keep_cols = ["STATION", "DATE"] + VALUE_VARS + [
        "precipitation_24_hour_Measurement_Code",
        "wind_direction_Measurement_Code",
    ]
    cache_dir = paths.qc_dir / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    log(f"[Bước 3] Đang kiểm tra chất lượng {len(core_files)} năm dữ liệu ...")
    results = []
    for path in core_files:
        year = int(path.stem.split("_")[-1])
        out_file = paths.qc_dir / f"ghcnh_qc_{year}.parquet"
        cache_file = cache_dir / f"qc_{year}.pkl"
        cached = None
        if out_file.exists() and cache_file.exists() and not force:
            try:
                cached = pd.read_pickle(cache_file)
            except Exception:
                cached = None

        if cached is not None and cached.get("params") == QC_PARAMS:
            results.append(cached)
            log(f"  Năm {year}: đọc từ checkpoint")
            continue

        t0 = time.time()
        df = pd.read_parquet(path, columns=read_cols)
        df["local_time"] = df["DATE"] + pd.to_timedelta(df["STATION"].map(offset_of).astype("float64"), unit="h")
        flags = add_flags(df)
        res = _summarize_year(df, flags, year)
        res["params"] = QC_PARAMS

        out = pd.concat([df[keep_cols + ["local_time"]], flags], axis=1)
        out.to_parquet(out_file, index=False)
        pd.to_pickle(res, cache_file)
        results.append(res)
        log(f"  Năm {year}: {len(df):,} dòng | {time.time() - t0:.1f}s")
        del df, flags, out

    total_rows = sum(r["n_rows"] for r in results)
    flag_table = (
        pd.DataFrame({v: _add_up([r["flag_counts"][v].astype("int64") for r in results]) for v in VALUE_VARS})
        .fillna(0)
        .astype(int)
        .T
    )
    flag_order = [
        "ok", "lap_gia_tri", "dot_bien", "td_lon_hon_t",
        "phu_thuoc", "ngoai_khoang", "ma_qc", "khong_xac_dinh", "thieu",
    ]
    flag_table = flag_table.reindex(columns=[c for c in flag_order if c in flag_table.columns], fill_value=0)
    flag_table["co_gia_tri"] = total_rows - flag_table["thieu"]
    flag_table["bi_gan_co"] = flag_table["co_gia_tri"] - flag_table["ok"]
    flag_table["ty_le_gan_co_%"] = (flag_table["bi_gan_co"] / flag_table["co_gia_tri"] * 100).round(3)
    flag_table.to_csv(paths.quality_dir / "qc_flag_summary.csv", encoding="utf-8-sig")

    # Flag ratio chart
    plot_tab = flag_table.drop(columns=["ok", "thieu", "co_gia_tri", "bi_gan_co", "ty_le_gan_co_%"], errors="ignore")
    plot_tab = plot_tab.loc[:, plot_tab.sum() > 0]
    if not plot_tab.empty:
        pct = plot_tab.div(flag_table["co_gia_tri"], axis=0) * 100
        fig, ax = plt.subplots(figsize=(11, 4.5))
        pct.plot.barh(stacked=True, ax=ax, colormap="tab10")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("% giá trị bị gắn cờ (thang log)")
        ax.set_title("Tỉ lệ giá trị bị gắn cờ theo biến và lý do")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "03_ty_le_gan_co")

    # Siem Reap 2025 example chart
    qc_files = sorted(paths.qc_dir.glob("ghcnh_qc_*.parquet"))
    vdsr_parts = []
    for p in qc_files:
        if "2025" in p.stem or len(qc_files) <= 2:
            sub = pd.read_parquet(p, columns=["STATION", "DATE", "local_time", "temperature", "flag_temperature"])
            sub = sub[(sub["STATION"].astype(str) == "CBI0000VDSR") & (sub["DATE"] >= "2025-01-01")]
            if len(sub):
                vdsr_parts.append(sub)
    if vdsr_parts:
        vdsr = pd.concat(vdsr_parts, ignore_index=True)
        fig, ax = plt.subplots(figsize=(13, 4))
        for flag, sub in vdsr.groupby("flag_temperature", observed=True):
            if len(sub):
                ax.scatter(sub["local_time"], sub["temperature"], s=4, label=f"{flag} ({len(sub):,})")
        ax.set_title("Trạm Siem Reap (CBI0000VDSR) năm 2025 — nhiệt độ theo cờ chất lượng")
        ax.set_ylabel("°C")
        ax.legend(markerscale=4)
        fig.tight_layout()
        save_figure(fig, paths.fig_dir, "03_vi_du_siem_reap")

    # Station-year completeness & stations_qc.csv
    full = pd.concat([r["full_days"].rename(r["year"]) for r in results], axis=1).fillna(0).astype(int)
    full.index = full.index.astype(str)
    full = full.reindex(stations["STATION"]).fillna(0).astype(int)
    good_temp = full >= 300

    rain_n = pd.concat([r["rain"]["n_rain_reports"].rename(r["year"]) for r in results], axis=1)
    rain_n.index = rain_n.index.astype(str)
    rain_n = rain_n.reindex(stations["STATION"]).fillna(0).astype(int)
    good_rain = rain_n >= 330

    full.to_csv(paths.quality_dir / "station_year_full_days.csv", encoding="utf-8-sig")
    rain_n.to_csv(paths.quality_dir / "station_year_rain_reports.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    sns.heatmap(good_temp.groupby(country_of).sum(), annot=True, fmt="d", cmap="Greens", ax=axes[0], cbar=False)
    sns.heatmap(good_rain.groupby(country_of).sum(), annot=True, fmt="d", cmap="Blues", ax=axes[1], cbar=False)
    axes[0].set_title("Số trạm có năm NHIỆT ĐỘ tốt (≥ 300 ngày đủ)")
    axes[1].set_title("Số trạm có năm MƯA tốt (≥ 330 bản tin)")
    for ax in axes:
        ax.set_xlabel("Năm")
        ax.set_ylabel("")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "03_tram_nam_tot")

    st_qc = stations.copy()
    st_qc.loc[st_qc["ELEVATION"] <= -999, "ELEVATION"] = np.nan
    st_qc["so_nam_T_tot"] = good_temp.sum(axis=1).values
    st_qc["so_nam_mua_tot"] = good_rain.sum(axis=1).values
    st_qc["ngay_du_tb_moi_nam"] = full.mean(axis=1).round(0).values
    n_years = len(results)
    st_qc["dung_cho_ml"] = st_qc["so_nam_T_tot"] == n_years
    st_qc["dung_cho_dashboard"] = st_qc["so_nam_T_tot"] >= min(5, n_years)
    st_qc["dung_cho_mua"] = st_qc["so_nam_mua_tot"] >= min(5, n_years)
    st_qc.to_csv(paths.interim_dir / "stations_qc.csv", index=False, encoding="utf-8-sig")

    log(
        f"[Bước 3] Hoàn tất QC trong {time.time() - t_total:.1f}s | "
        f"Trạm ML: {int(st_qc['dung_cho_ml'].sum())} | Dashboard: {int(st_qc['dung_cho_dashboard'].sum())} | Mưa: {int(st_qc['dung_cho_mua'].sum())}"
    )
    return {
        "total_rows": total_rows,
        "ml_stations": int(st_qc["dung_cho_ml"].sum()),
        "dashboard_stations": int(st_qc["dung_cho_dashboard"].sum()),
        "rain_stations": int(st_qc["dung_cho_mua"].sum()),
    }
