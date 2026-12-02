"""Step 1: Load raw GHCNh PSV files, validate schema, and build Bronze/Core Parquet layer."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from .config import (
    FIPS_TO_COUNTRY,
    ProjectPaths,
    configure_headless_matplotlib,
    save_figure,
)

LogFn = Callable[[str], None]

CORE_VALUE_COLS = [
    "temperature", "dew_point_temperature", "relative_humidity",
    "station_level_pressure", "sea_level_pressure", "altimeter",
    "wind_direction", "wind_speed", "wind_gust", "visibility",
    "precipitation", "precipitation_3_hour", "precipitation_6_hour",
    "precipitation_12_hour", "precipitation_24_hour",
]

CORE_CODE_COLS = (
    [f"{v}_Quality_Code" for v in CORE_VALUE_COLS]
    + ["wind_direction_Measurement_Code", "wind_speed_Measurement_Code", "relative_humidity_Measurement_Code"]
    + [f"{v}_Measurement_Code" for v in CORE_VALUE_COLS if v.startswith("precipitation")]
    + ["temperature_Report_Type", "precipitation_Report_Type"]
    + [f"{v}_Source_Code" for v in CORE_VALUE_COLS]
)

STATION_META_COLS = ["STATION", "Station_name", "LATITUDE", "LONGITUDE", "ELEVATION"]

DATA_DICTIONARY_ROWS = [
    ("temperature", "Nhiệt độ không khí (~2 m)", "°C", "chính xác tới 0,1"),
    ("dew_point_temperature", "Nhiệt độ điểm sương", "°C", "chính xác tới 0,1"),
    ("relative_humidity", "Độ ẩm tương đối", "%", "đo trực tiếp hoặc tính từ nhiệt độ + điểm sương (mã D = derived)"),
    ("wet_bulb_temperature", "Nhiệt độ bầu ướt", "°C", "đo hoặc tính toán"),
    ("station_level_pressure", "Khí áp tại trạm", "hPa", ""),
    ("sea_level_pressure", "Khí áp quy về mực nước biển", "hPa", ""),
    ("altimeter", "Khí áp altimeter (hàng không)", "hPa", "quy về mực biển theo khí quyển chuẩn"),
    ("wind_direction", "Hướng gió", "độ", "360 = Bắc, 180 = Nam; tài liệu: '000' = lặng gió (thực tế có 999)"),
    ("wind_speed", "Tốc độ gió", "m/s", ""),
    ("wind_gust", "Gió giật", "m/s", "đỉnh gió ngắn (<20 giây)"),
    ("visibility", "Tầm nhìn xa ngang", "km", ""),
    ("precipitation", "Lượng mưa (≈ trong 1 giờ)", "mm", "tổng mưa của giờ; có thể là tổng chạy trong giờ"),
    ("precipitation_3_hour", "Lượng mưa tích lũy 3 giờ", "mm", "từ bản tin SYNOP (FM12)"),
    ("precipitation_6_hour", "Lượng mưa tích lũy 6 giờ", "mm", "từ bản tin SYNOP (FM12)"),
    ("precipitation_12_hour", "Lượng mưa tích lũy 12 giờ", "mm", "từ bản tin SYNOP (FM12)"),
    ("precipitation_24_hour", "Lượng mưa tích lũy 24 giờ", "mm", "từ bản tin SYNOP (FM12)"),
    ("pressure_3hr_change", "Biến thiên khí áp 3 giờ", "hPa", "kèm mã xu hướng 0–8"),
    ("snow_depth", "Độ dày tuyết", "mm", "hầu như không có ở ĐNÁ"),
    ("REM", "Bản tin gốc (METAR/SYNOP)", "text", "chuỗi mã hóa gốc, không dùng để tính toán"),
]


def _scan_one_file(path: str, usecols: list[str], variables: list[str]):
    raw = pd.read_csv(path, sep="|", usecols=usecols, dtype=str)
    notnull_counts = raw[variables].notna().sum()

    core = pd.DataFrame({"STATION": raw["STATION"]})
    core["DATE"] = pd.to_datetime(raw["DATE"], format="%Y-%m-%dT%H:%M:%S")
    bad_numeric = {}
    for col in CORE_VALUE_COLS:
        num = pd.to_numeric(raw[col], errors="coerce")
        bad_numeric[col] = int((raw[col].notna() & num.isna()).sum())
        core[col] = num.astype("float32")
    for col in CORE_CODE_COLS:
        core[col] = raw[col]

    station_info = raw[STATION_META_COLS].value_counts(dropna=False).rename("n_rows").reset_index()
    return core, notnull_counts, pd.Series(bad_numeric), station_info


def _scan_one_year(
    year: int,
    files_of_year: pd.DataFrame,
    usecols: list[str],
    variables: list[str],
    core_dir: Path,
):
    cores, file_rows_y, station_infos_y = [], [], []
    notnull_year, bad_year = None, None
    for _, f in files_of_year.iterrows():
        core, notnull, bad, st_info = _scan_one_file(f["path"], usecols, variables)
        cores.append(core)
        notnull_year = notnull if notnull_year is None else notnull_year + notnull
        bad_year = bad if bad_year is None else bad_year + bad
        st_info["year"] = year
        station_infos_y.append(st_info)
        file_rows_y.append(
            {
                "station": f["station"],
                "year": year,
                "n_rows": len(core),
                "date_min": core["DATE"].min(),
                "date_max": core["DATE"].max(),
            }
        )

    core_year = pd.concat(cores, ignore_index=True)
    for col in CORE_CODE_COLS + ["STATION"]:
        core_year[col] = core_year[col].astype("category")
    core_year.to_parquet(core_dir / f"ghcnh_core_{year}.parquet", index=False)

    return {
        "year": year,
        "n_rows": len(core_year),
        "file_rows": file_rows_y,
        "notnull": notnull_year,
        "bad_numeric": bad_year,
        "station_info": pd.concat(station_infos_y, ignore_index=True),
        "ram_mb": core_year.memory_usage(deep=True).sum() / 1024**2,
    }


def run_step1(
    paths: ProjectPaths,
    raw_dir: Path,
    force: bool = False,
    log: LogFn = print,
) -> dict:
    """Execute Step 1 ingestion from raw .psv files into ghcnh_core Parquet files."""
    configure_headless_matplotlib()
    sns.set_theme(style="whitegrid")
    t_total = time.time()
    log(f"[Bước 1] Đang quét thư mục dữ liệu gốc: {raw_dir}")

    all_files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".psv")
    if not all_files:
        raise FileNotFoundError(f"Không tìm thấy file .psv nào trong {raw_dir}")

    inventory = pd.DataFrame(
        {
            "path": [str(p) for p in all_files],
            "folder": [p.parent.name for p in all_files],
            "file_name": [p.name for p in all_files],
            "extension": [p.suffix.lower() for p in all_files],
            "size_mb": [p.stat().st_size / 1024**2 for p in all_files],
        }
    )

    pattern = r"^GHCNh_(?P<station>.+)_(?P<year>\d{4})\.psv$"
    parsed = inventory["file_name"].str.extract(pattern)
    inventory["station"] = parsed["station"]
    inventory["year"] = pd.to_numeric(parsed["year"])
    inventory["country_code"] = inventory["station"].str[:2]
    inventory["country"] = inventory["country_code"].map(FIPS_TO_COUNTRY)
    inventory["network_code"] = inventory["station"].str[2]

    with open(all_files[0], "r", encoding="utf-8") as f:
        header_line = f.readline().rstrip("\r\n")
    all_columns = header_line.split("|")

    headers_match = all(
        open(p, "r", encoding="utf-8").readline().rstrip("\r\n") == header_line
        for p in all_files
    )
    if not headers_match:
        raise ValueError("Phát hiện file có header khác với file mẫu!")

    attr_suffixes = ("_Measurement_Code", "_Quality_Code", "_Report_Type", "_Source_Code", "_Source_Station_ID")
    attr_cols = [c for c in all_columns if c.endswith(attr_suffixes)]
    value_like = [c for c in all_columns if c not in attr_cols]
    variables = [c for c in value_like if f"{c}_Quality_Code" in all_columns]
    meta_cols = [c for c in value_like if c not in variables]

    data_dictionary = pd.DataFrame(DATA_DICTIONARY_ROWS, columns=["column", "ten_tieng_viet", "don_vi", "ghi_chu"])
    data_dictionary.to_csv(paths.reports_dir / "data_dictionary.csv", index=False, encoding="utf-8-sig")

    usecols = list(dict.fromkeys(STATION_META_COLS + ["DATE"] + variables + CORE_CODE_COLS))
    cache_dir = paths.interim_dir / "_scan_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    year_results = []
    for year, files_of_year in inventory.groupby("year"):
        year_int = int(year)
        cache_file = cache_dir / f"scan_{year_int}.pkl"
        core_file = paths.core_dir / f"ghcnh_core_{year_int}.parquet"
        res = None
        if cache_file.exists() and core_file.exists() and not force:
            try:
                res = pd.read_pickle(cache_file)
            except Exception:
                res = None

        if res is not None and res.get("usecols") == usecols:
            status = "từ checkpoint"
        else:
            t0 = time.time()
            res = _scan_one_year(year_int, files_of_year, usecols, variables, paths.core_dir)
            res["usecols"] = usecols
            tmp_file = cache_file.with_suffix(".tmp")
            pd.to_pickle(res, tmp_file)
            tmp_file.replace(cache_file)
            status = f"{time.time() - t0:.1f}s"

        year_results.append(res)
        log(f"  Năm {year_int}: {len(files_of_year)} file | {res['n_rows']:,} dòng | {status}")

    file_rows = [r for res in year_results for r in res["file_rows"]]
    station_infos = [res["station_info"] for res in year_results]
    completeness_rows = [(res["notnull"] / res["n_rows"] * 100).rename(res["year"]) for res in year_results]

    file_summary = pd.DataFrame(file_rows).merge(
        inventory[["station", "year", "country", "size_mb"]], on=["station", "year"]
    )
    file_summary.to_csv(paths.reports_dir / "file_inventory.csv", index=False, encoding="utf-8-sig")

    total_rows = int(file_summary["n_rows"].sum())
    rows_per_year = file_summary.groupby("year")["n_rows"].sum()
    rows_per_station = file_summary.groupby("station")["n_rows"].sum()
    files_per_station = inventory.groupby("station")["year"].nunique()

    # Build stations.csv
    station_meta_all = pd.concat(station_infos, ignore_index=True)
    stations = (
        station_meta_all.groupby(STATION_META_COLS, dropna=False)["n_rows"]
        .sum()
        .reset_index()
        .sort_values("n_rows", ascending=False)
        .drop_duplicates("STATION")
        .drop(columns="n_rows")
    )
    for c in ["LATITUDE", "LONGITUDE", "ELEVATION"]:
        stations[c] = pd.to_numeric(stations[c], errors="coerce")
    stations["country_code"] = stations["STATION"].str[:2]
    stations["country"] = stations["country_code"].map(FIPS_TO_COUNTRY)
    stations = stations.merge(rows_per_station.rename("n_rows_total"), left_on="STATION", right_index=True)
    stations = stations.sort_values(["country", "STATION"]).reset_index(drop=True)
    stations.to_csv(paths.interim_dir / "stations.csv", index=False, encoding="utf-8-sig")

    # Completeness
    completeness = pd.concat(completeness_rows, axis=1)
    completeness["tat_ca_nam"] = (
        completeness[rows_per_year.index].mul(rows_per_year, axis=1).sum(axis=1) / rows_per_year.sum()
    )
    completeness = completeness.sort_values("tat_ca_nam", ascending=False).round(2)
    completeness.to_csv(paths.reports_dir / "column_completeness.csv", encoding="utf-8-sig")

    # Wind direction = 999 check
    core_files = sorted(paths.core_dir.glob("ghcnh_core_*.parquet"))
    wind_all = pd.concat(
        [pd.read_parquet(p, columns=["DATE", "wind_direction"]) for p in core_files],
        ignore_index=True,
    )
    pct_wd_999 = float((wind_all["wind_direction"] == 999).mean() * 100)
    del wind_all

    # Save Step 1 figures
    fig, ax = plt.subplots(figsize=(9, 3.5))
    (rows_per_year / 1e6).plot.bar(ax=ax, color="#4C72B0")
    ax.set_title("Số lần quan trắc theo năm (triệu dòng)")
    ax.set_xlabel("Năm")
    ax.set_ylabel("Triệu dòng")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "01_so_quan_trac_theo_nam")

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.scatterplot(
        data=stations, x="LONGITUDE", y="LATITUDE", hue="country",
        size="n_rows_total", sizes=(15, 200), ax=ax,
    )
    ax.set_title(f"Vị trí {len(stations)} trạm quan trắc (kích thước điểm = số dòng)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "01_ban_do_tram")

    core_completeness = completeness.loc[CORE_VALUE_COLS, rows_per_year.index]
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(
        core_completeness, annot=True, fmt=".0f", cmap="YlGnBu",
        vmin=0, vmax=100, cbar_kws={"label": "% dòng có dữ liệu"}, ax=ax,
    )
    ax.set_title("Tỉ lệ có dữ liệu (%) của các biến core theo năm")
    ax.set_xlabel("Năm")
    ax.set_ylabel("")
    fig.tight_layout()
    save_figure(fig, paths.fig_dir, "01_completeness_heatmap")

    top_vars = completeness["tat_ca_nam"]
    overview_md = f"""# Báo cáo mô tả ban đầu — GHCNh Đông Nam Á 2016–2025

## Nguồn và định dạng
- Môi trường chạy: Tool Local (Visual Studio / Python).
- Nguồn dữ liệu gốc: `{raw_dir}` (từ Kaggle `lmt1616/bigdata-projectt6`).
- Số file: {len(inventory):,} | tổng dung lượng: {inventory['size_mb'].sum() / 1024:.2f} GB.
- Header đồng nhất: {headers_match} ({len(all_columns)} cột = {len(meta_cols)} cột định danh/thời gian + {len(variables)} biến × 6).

## Phạm vi
- Số trạm: {inventory['station'].nunique()} thuộc {stations['country'].nunique()} quốc gia ({int(files_per_station.min())}–{int(files_per_station.max())} năm/trạm).
- Thời gian (UTC): {file_summary['date_min'].min()} → {file_summary['date_max'].max()}.
- Tổng số dòng (quan trắc): {total_rows:,}.

## Mức độ có dữ liệu (10 năm)
- Nhiệt độ: {top_vars['temperature']:.1f}% | Điểm sương: {top_vars['dew_point_temperature']:.1f}% | Độ ẩm: {top_vars['relative_humidity']:.1f}%
- Tốc độ gió: {top_vars['wind_speed']:.1f}% | Hướng gió: {top_vars['wind_direction']:.1f}% | Khí áp mực biển: {top_vars['sea_level_pressure']:.1f}%
- Hướng gió = 999: {pct_wd_999:.1f}% số dòng.
"""
    (paths.reports_dir / "01_data_overview.md").write_text(overview_md, encoding="utf-8")

    saved_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in core_files)
    log(f"[Bước 1] Hoàn tất trong {time.time() - t_total:.1f}s | {saved_rows:,} dòng | {len(core_files)} file Parquet.")
    return {"total_rows": saved_rows, "stations": len(stations), "core_files": len(core_files)}
