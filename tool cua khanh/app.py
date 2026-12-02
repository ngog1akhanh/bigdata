"""Interactive Streamlit Dashboard for GHCNh Southeast Asia Weather Pipeline & Forecasting."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import DEFAULT_DATASET_SLUG, DEFAULT_NOTEBOOK_SLUGS, ProjectPaths
from src.kaggle_sync import inspect_workspace_status
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="GHCNh Đông Nam Á — Weather Tool",
    page_icon="🌤️",
    layout="wide",
)

PATHS = ProjectPaths.from_work_dir(Path(__file__).resolve().parent)


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_csv(path_str)


@st.cache_data(show_spinner=False)
def load_parquet_cached(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_parquet(path_str)


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return load_csv_cached(str(path), path.stat().st_mtime)
    return None


def _read_parquet_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return load_parquet_cached(str(path), path.stat().st_mtime)
    return None


def render_sync_and_pipeline_tab() -> None:
    st.subheader("1. Trạng thái dữ liệu hiện có trên máy")
    status = inspect_workspace_status(PATHS)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dữ liệu gốc (.psv)", "Sẵn sàng" if status["raw_available"] else "Chưa có")
    c2.metric("Tầng Core / QC (năm)", f"{status['core_count']} / {status['qc_count']}")
    c3.metric("Gold & Dashboard CSV", f"{'Có' if status['gold_available'] else 'Chưa'} / {status['dashboard_csv_count']} file")
    c4.metric(
        "Mô hình ML & B9",
        f"{'Có' if status['model_available'] else 'Chưa'} / {'Có B9' if status.get('extended_eval_available') else 'Chưa B9'}",
    )

    if status["raw_dir"]:
        st.caption(f"Thư mục dữ liệu gốc đang trỏ tới: `{status['raw_dir']}` • Tổng số biểu đồ PNG: {status['figures_count']}")

    st.divider()
    st.subheader("2. Đồng bộ từ Kaggle & Chạy Pipeline tự động")

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        source_label = st.radio(
            "Chọn nguồn dữ liệu muốn trỏ tới",
            options=[
                "Kaggle Dataset gốc (lmt1616/bigdata-projectt6 — đầy đủ B1→B8)",
                "Kaggle Notebook Outputs (lmt1616/bdataproject* — kéo output tổng hợp sẵn)",
                "Thư mục / file có sẵn trên máy (Local)",
                "Chỉ chạy lại trên dữ liệu đã đồng bộ (Không tải lại)",
            ],
        )
        if source_label.startswith("Kaggle Dataset"):
            source_mode = "dataset"
        elif source_label.startswith("Kaggle Notebook"):
            source_mode = "notebooks"
        elif source_label.startswith("Thư mục"):
            source_mode = "local"
        else:
            source_mode = "none"

        dataset_slug = DEFAULT_DATASET_SLUG
        notebook_slugs = list(DEFAULT_NOTEBOOK_SLUGS.values())
        custom_raw_dir = None

        if source_mode == "dataset":
            dataset_slug = st.text_input("Kaggle Dataset slug hoặc URL", value=DEFAULT_DATASET_SLUG)
        elif source_mode == "notebooks":
            nb_text = st.text_area(
                "Danh sách Kaggle Notebook slugs hoặc URL (mỗi dòng 1 notebook)",
                value="\n".join(DEFAULT_NOTEBOOK_SLUGS.values()),
                height=145,
            )
            notebook_slugs = [line.strip() for line in nb_text.splitlines() if line.strip()]
        elif source_mode == "local":
            custom_raw_dir = st.text_input(
                "Đường dẫn thư mục GHCNh_SEA_2016_2025 (để trống nếu đặt ở data/raw/ hoặc archive/)",
                value="",
            )

    with col_right:
        step_range = st.slider("Dải bước cần chạy", min_value=1, max_value=8, value=(1, 8))
        force_rerun = st.checkbox("Chạy lại bỏ qua checkpoint (--force)", value=False)
        with st.expander("Thông tin xác thực Kaggle (chỉ cần nếu dataset/notebook ở chế độ Private hoặc chưa có kaggle.json)"):
            kaggle_user = st.text_input("KAGGLE_USERNAME", value="")
            kaggle_key = st.text_input("KAGGLE_KEY", value="", type="password")

    if st.button("🚀 Đồng bộ dữ liệu & Chạy Pipeline + Xuất Biểu Đồ", type="primary"):
        progress_bar = st.progress(0.0, text="Đang khởi tạo...")
        log_box = st.empty()
        logs: list[str] = []

        def _log(msg: str) -> None:
            logs.append(msg)
            log_box.code("\n".join(logs[-25:]), language="text")

        def _prog(pct: float, msg: str) -> None:
            progress_bar.progress(min(max(pct, 0.0), 1.0), text=msg)

        try:
            res = run_pipeline(
                work_dir=PATHS.work_dir,
                source_mode=source_mode,
                dataset_slug=dataset_slug,
                notebook_slugs=notebook_slugs,
                custom_raw_dir=custom_raw_dir or None,
                kaggle_username=kaggle_user or None,
                kaggle_key=kaggle_key or None,
                from_step=step_range[0],
                to_step=step_range[1],
                force=force_rerun,
                log=_log,
                progress=_prog,
            )
            st.cache_data.clear()
            st.success(f"Hoàn tất trong {res.get('elapsed_sec')} giây! Đã xuất báo cáo HTML tại `{res.get('html_report')}`.")
            st.json(res)
        except Exception as exc:
            st.error(f"Lỗi khi chạy pipeline: {exc}")


def render_climate_dashboard_tab() -> None:
    st.subheader("Dashboard Khí hậu Đông Nam Á (2016–2025)")

    cm = _read_csv_if_exists(PATHS.dashboard_dir / "ls_monthly_country.csv")
    cl = _read_csv_if_exists(PATHS.dashboard_dir / "ls_climatology_country.csv")
    an = _read_csv_if_exists(PATHS.dashboard_dir / "ls_annual_country.csv")
    ss = _read_csv_if_exists(PATHS.dashboard_dir / "ls_station_summary.csv")
    ms = _read_csv_if_exists(PATHS.dashboard_dir / "ls_monthly_station.csv")

    if cm is None or ss is None or cl is None or an is None:
        st.info("Chưa có bộ CSV Dashboard (`data/dashboard/ls_*.csv`). Hãy chạy Bước 5 hoặc kéo output từ Kaggle ở Tab 1.")
        return

    cm["month_start"] = pd.to_datetime(cm["month_start"])

    # Filters
    f1, f2, f3 = st.columns([1.2, 1.2, 1])
    countries = sorted(ss["country"].dropna().unique().tolist())
    selected_countries = f1.multiselect("Lọc theo quốc gia", options=countries, default=countries)
    year_min, year_max = int(cm["year"].min()), int(cm["year"].max())
    selected_years = f2.slider("Khoảng năm", min_value=year_min, max_value=year_max, value=(year_min, year_max))
    only_good = f3.checkbox("Chỉ trạm đủ chuẩn Dashboard (≥5 năm tốt)", value=True)

    ss_f = ss[ss["country"].isin(selected_countries)].copy()
    if only_good and "dung_cho_dashboard" in ss_f.columns:
        ss_f = ss_f[ss_f["dung_cho_dashboard"] == "Có"]

    cm_f = cm[cm["country"].isin(selected_countries) & cm["year"].between(selected_years[0], selected_years[1])].copy()
    an_f = an[(an["country"].isin(selected_countries + ["Toàn vùng"])) & an["year"].between(selected_years[0], selected_years[1])].copy()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Số trạm hiển thị", f"{len(ss_f)}")
    k2.metric("Nhiệt độ TB", f"{ss_f['temp_mean'].mean():.2f} °C" if ss_f["temp_mean"].notna().any() else "N/A")
    k3.metric("Tmax kỷ lục", f"{ss_f['record_tmax'].max():.1f} °C" if ss_f["record_tmax"].notna().any() else "N/A")
    reg_an = an_f[an_f["country"] == "Toàn vùng"]
    if len(reg_an) and reg_an["temp_mean"].notna().any():
        hottest_row = reg_an.loc[reg_an["temp_mean"].idxmax()]
        k4.metric("Năm nóng nhất toàn vùng", f"{int(hottest_row['year'])} ({hottest_row['temp_mean']:.2f} °C)")
    else:
        k4.metric("Năm nóng nhất toàn vùng", "N/A")

    # Map + Annual Anomaly
    col_map, col_an = st.columns([1.15, 1])
    with col_map:
        map_df = ss_f.dropna(subset=["lat", "lon"]).copy()
        if len(map_df):
            fig_map = px.scatter_geo(
                map_df,
                lat="lat",
                lon="lon",
                color="temp_mean",
                color_continuous_scale="RdYlBu_r",
                hover_name="station_name",
                hover_data=["STATION", "country", "elevation_m", "temp_mean", "temp_max", "rain_annual_est"],
                title="Bản đồ nhiệt độ trung bình các trạm (°C)",
            )
            fig_map.update_geos(fitbounds="locations", showcountries=True)
            fig_map.update_layout(height=440, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_map, width="stretch")

    with col_an:
        if len(reg_an):
            fig_an = px.bar(
                reg_an,
                x="year",
                y="temp_mean_vs_10y",
                color="temp_mean_vs_10y",
                color_continuous_scale="RdBu_r",
                color_continuous_midpoint=0,
                title="Chênh lệch nhiệt độ năm toàn vùng so với TB 10 năm (°C)",
                labels={"year": "Năm", "temp_mean_vs_10y": "Anomaly (°C)"},
            )
            fig_an.update_layout(height=440, coloraxis_showscale=False)
            st.plotly_chart(fig_an, width="stretch")

    # Monthly trend & Seasonal cycle
    col_ts, col_sea = st.columns(2)
    with col_ts:
        fig_ts = px.line(
            cm_f,
            x="month_start",
            y="temp_mean",
            color="country",
            title="Diễn biến nhiệt độ trung bình theo tháng",
            labels={"month_start": "Tháng", "temp_mean": "Nhiệt độ TB (°C)", "country": "Quốc gia"},
        )
        fig_ts.update_layout(height=400)
        st.plotly_chart(fig_ts, width="stretch")

    with col_sea:
        cl_f = cl[cl["country"].isin(selected_countries)]
        fig_sea = px.line(
            cl_f,
            x="month",
            y="temp_mean",
            color="country",
            markers=True,
            title="Chu kỳ mùa 12 tháng (Trung bình 10 năm)",
            labels={"month": "Tháng", "temp_mean": "Nhiệt độ TB (°C)", "country": "Quốc gia"},
        )
        fig_sea.update_xaxes(dtick=1)
        fig_sea.update_layout(height=400)
        st.plotly_chart(fig_sea, width="stretch")

    # Rainfall & station detail
    col_rain, col_tbl = st.columns([1, 1.1])
    with col_rain:
        cl_rain = cl_f.dropna(subset=["rain_total"])
        if len(cl_rain):
            fig_rain = px.line(
                cl_rain,
                x="month",
                y="rain_total",
                color="country",
                markers=True,
                title="Lượng mưa trung bình tháng theo quốc gia (mm)",
                labels={"month": "Tháng", "rain_total": "Lượng mưa (mm)", "country": "Quốc gia"},
            )
            fig_rain.update_xaxes(dtick=1)
            fig_rain.update_layout(height=380)
            st.plotly_chart(fig_rain, width="stretch")
        else:
            st.info("Không có quốc gia nào đủ dữ liệu mưa trong bộ lọc hiện tại.")

    with col_tbl:
        st.markdown("**Bảng tổng hợp trạm**")
        show_cols = ["STATION", "station_name", "country", "elevation_m", "temp_mean", "temp_max", "temp_min", "rain_annual_est", "record_tmax"]
        st.dataframe(ss_f[[c for c in show_cols if c in ss_f.columns]], width="stretch", height=345)

    if ms is not None:
        with st.expander("Xem chi tiết chuỗi tháng của 1 trạm cụ thể"):
            st_opts = ss_f["STATION"].tolist()
            if st_opts:
                chosen_st = st.selectbox(
                    "Chọn trạm",
                    options=st_opts,
                    format_func=lambda s: f"{s} — {ss_f.loc[ss_f['STATION'] == s, 'station_name'].iloc[0]}",
                )
                sub_ms = ms[ms["STATION"] == chosen_st].copy()
                sub_ms["month_start"] = pd.to_datetime(sub_ms["month_start"])
                fig_st = px.line(sub_ms, x="month_start", y=["temp_max", "temp_mean", "temp_min"], title=f"Nhiệt độ theo tháng — {chosen_st}")
                st.plotly_chart(fig_st, width="stretch")


def render_qc_and_gallery_tab() -> None:
    st.subheader("Chất lượng dữ liệu (QC) & Thư viện Biểu đồ đã xuất")

    c1, c2 = st.columns(2)
    qc_summary = _read_csv_if_exists(PATHS.quality_dir / "qc_flag_summary.csv")
    clean_summary = _read_csv_if_exists(PATHS.quality_dir / "cleaning_summary.csv")
    with c1:
        st.markdown("**Tổng hợp 8 cờ kiểm tra chất lượng (Bước 3)**")
        if qc_summary is not None:
            st.dataframe(qc_summary, width="stretch")
        else:
            st.info("Chưa có `qc_flag_summary.csv`.")
    with c2:
        st.markdown("**Tổng hợp làm sạch dữ liệu (Bước 4)**")
        if clean_summary is not None:
            st.dataframe(clean_summary, width="stretch")
        else:
            eda_country = _read_csv_if_exists(PATHS.eda_dir / "eda_country_summary.csv")
            if eda_country is not None:
                st.dataframe(eda_country, width="stretch")
            else:
                st.info("Chưa có bảng tổng hợp Bước 2/4.")

    html_report = PATHS.reports_dir / "bao_cao_truc_quan.html"
    if html_report.exists():
        st.success(f"Báo cáo HTML tổng hợp đã sẵn sàng tại: `{html_report}` (có thể mở bằng bất kỳ trình duyệt nào).")

    st.divider()
    st.subheader("Thư viện biểu đồ PNG đã xuất (`reports/figures/`)")
    figs = sorted(PATHS.fig_dir.glob("*.png"))
    if not figs:
        st.info("Chưa có file ảnh `.png` nào trong `reports/figures/`. Hãy chạy pipeline ở Tab 1.")
        return

    group = st.selectbox(
        "Lọc theo nhóm bước",
        options=[
            "Tất cả",
            "01_ (Bước 1)",
            "02_ (Bước 2 EDA)",
            "03_ (Bước 3 QC)",
            "04_ (Bước 4 Gold)",
            "05_ (Bước 5)",
            "06_ (Bước 6)",
            "07_ (Bước 7 ML)",
            "09_ (Bước 8 / B9 Mở rộng)",
        ],
    )
    if group != "Tất cả":
        prefix = group.split("_")[0] + "_"
        figs = [p for p in figs if p.name.startswith(prefix)]

    cols = st.columns(2)
    for idx, fig_path in enumerate(figs):
        with cols[idx % 2]:
            st.markdown(f"**{fig_path.name}**")
            st.image(str(fig_path), width="stretch")
            with open(fig_path, "rb") as f:
                st.download_button(
                    label=f"Tải {fig_path.name}",
                    data=f.read(),
                    file_name=fig_path.name,
                    mime="image/png",
                    key=f"dl_{fig_path.name}",
                )


def render_ml_and_forecast_tab() -> None:
    st.subheader("Mô hình Học máy & Dự báo nhiệt độ trung bình ngày mai")

    test_res = _read_csv_if_exists(PATHS.ml_dir / "test_results.csv")
    imp_df = _read_csv_if_exists(PATHS.ml_dir / "permutation_importance.csv")
    preds_df = _read_csv_if_exists(PATHS.ml_dir / "test_predictions.csv")
    boot_df = _read_csv_if_exists(PATHS.ml_dir / "bootstrap_skill_ci.csv")
    boot_samples = _read_csv_if_exists(PATHS.ml_dir / "bootstrap_skill_samples.csv")
    horizon_df = _read_csv_if_exists(PATHS.ml_dir / "horizon_1_7_results.csv")
    err_country_df = _read_csv_if_exists(PATHS.ml_dir / "error_by_country.csv")
    err_station_df = _read_csv_if_exists(PATHS.ml_dir / "error_by_station.csv")
    alerts_df = _read_csv_if_exists(PATHS.ml_dir / "canh_bao_di_thuong.csv")
    summary_path = PATHS.ml_dir / "step5_analytics_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None

    if summary_data:
        ov = summary_data.get("overall_test_error", {})
        boots = summary_data.get("bootstrap_ci", [])
        boot_7d = boots[-1] if boots else {}
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "MAE HGB (Test 2024–2025)",
            f"{ov.get('mae_hgb', 0):.3f} °C",
            delta=f"+{ov.get('skill_vs_persistence_%', 0):.1f}% vs Persistence",
        )
        m2.metric(
            "Độ chính xác ngưỡng",
            f"{ov.get('pct_within_1c', 0):.1f}% (≤ 1°C)",
            delta=f"{ov.get('pct_within_2c', 0):.1f}% (≤ 2°C)",
        )
        ci_txt = (
            f"[{boot_7d['ci95_low_%']:.2f}%, {boot_7d['ci95_high_%']:.2f}%]"
            if boot_7d
            else "Chưa có"
        )
        m3.metric("Block Bootstrap CI 95% (5.000 lần)", ci_txt)
        m4.metric("Cảnh báo dị thường (|ΔT| ≥ 2°C)", f"{summary_data.get('anomaly_alert_count', 0)} trạm-tháng")

    if test_res is not None:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.markdown("**Hiệu năng đối chuẩn trên tập Test độc lập (2024–2025)**")
            st.dataframe(test_res, width="stretch")
        with c2:
            if imp_df is not None:
                st.markdown("**Top 10 đặc trưng quan trọng nhất (HGB)**")
                imp_col = imp_df.columns[0]
                fig_imp = px.bar(
                    imp_df.head(10).iloc[::-1],
                    x="tang_MAE_°C",
                    y=imp_col,
                    orientation="h",
                    labels={imp_col: "Đặc trưng", "tang_MAE_°C": "Mức tăng MAE (°C)"},
                )
                fig_imp.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig_imp, width="stretch")

    if preds_df is not None:
        st.divider()
        st.markdown("**So sánh Thực tế vs Dự báo trên tập Test (2024–2025)**")
        preds_df["target_date"] = pd.to_datetime(preds_df["target_date"])
        p1, p2 = st.columns(2)
        test_stations = sorted(preds_df["STATION"].unique().tolist())
        default_idx = test_stations.index("VMM00048825") if "VMM00048825" in test_stations else 0
        sel_st = p1.selectbox("Chọn trạm kiểm thử", options=test_stations, index=default_idx)
        sel_year = p2.selectbox("Năm kiểm thử", options=sorted(preds_df["target_date"].dt.year.unique().tolist()))

        sub = preds_df[(preds_df["STATION"] == sel_st) & (preds_df["target_date"].dt.year == sel_year)].sort_values("target_date")
        if len(sub):
            mae_st = (sub["pred_hgb"] - sub["target"]).abs().mean()
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(x=sub["target_date"], y=sub["target"], name="Thực tế", line=dict(color="#111827", width=1.6)))
            fig_pred.add_trace(go.Scatter(x=sub["target_date"], y=sub["pred_hgb"], name="Dự báo HGB", line=dict(color="#dc2626", width=1.4)))
            fig_pred.add_trace(go.Scatter(x=sub["target_date"], y=sub["pred_ridge"], name="Dự báo Ridge", line=dict(color="#2563eb", width=1, dash="dot")))
            fig_pred.update_layout(
                title=f"Trạm {sel_st} ({sel_year}) — MAE HGB = {mae_st:.2f} °C",
                xaxis_title="Ngày",
                yaxis_title="Nhiệt độ TB (°C)",
                height=380,
            )
            st.plotly_chart(fig_pred, width="stretch")

    st.divider()
    st.subheader("Đánh giá mở rộng (B9): Bootstrap, Tầm 1–7 ngày & 200 Cảnh báo dị thường")

    if boot_df is None or horizon_df is None or alerts_df is None:
        st.info("Chưa có dữ liệu B9 (`bootstrap_skill_ci.csv`, `horizon_1_7_results.csv`, `canh_bao_di_thuong.csv`). Hãy chạy Bước 8 ở Tab 1.")
    else:
        b_col1, b_col2 = st.columns([1.05, 1])
        with b_col1:
            st.markdown("**1. Kiểm định Block Bootstrap (5.000 lần lặp)**")
            st.dataframe(boot_df, width="stretch")
            if boot_samples is not None and "skill_block_7d" in boot_samples.columns:
                row7 = boot_df.iloc[-1]
                fig_boot = px.histogram(
                    boot_samples,
                    x="skill_block_7d",
                    nbins=45,
                    title="Phân phối Skill (%) — Block Bootstrap 7 ngày",
                    labels={"skill_block_7d": "Skill vs Persistence (%)"},
                )
                fig_boot.add_vline(x=float(row7["ci95_low_%"]), line_dash="dash", line_color="#dc2626")
                fig_boot.add_vline(x=float(row7["ci95_high_%"]), line_dash="dash", line_color="#dc2626")
                fig_boot.update_layout(height=320, margin=dict(l=0, r=0, t=38, b=0))
                st.plotly_chart(fig_boot, width="stretch")

        with b_col2:
            st.markdown("**2. Thử nghiệm tầm dự báo 1–7 ngày (Test 2024–2025)**")
            st.dataframe(horizon_df, width="stretch")
            fig_hz = go.Figure()
            fig_hz.add_trace(go.Scatter(x=horizon_df["horizon_day"], y=horizon_df["hgb_mae"], mode="lines+markers", name="HGB", line=dict(color="#dc2626", width=2.5)))
            fig_hz.add_trace(go.Scatter(x=horizon_df["horizon_day"], y=horizon_df["persistence_mae"], mode="lines+markers", name="Persistence", line=dict(color="#2563eb", dash="dash")))
            fig_hz.add_trace(go.Scatter(x=horizon_df["horizon_day"], y=horizon_df["climatology_mae"], mode="lines+markers", name="Climatology", line=dict(color="#475569", dash="dot")))
            fig_hz.update_layout(
                title="MAE theo tầm dự báo 1–7 ngày",
                xaxis_title="Tầm dự báo (ngày)",
                yaxis_title="MAE (°C)",
                height=320,
                margin=dict(l=0, r=0, t=38, b=0),
            )
            fig_hz.update_xaxes(dtick=1)
            st.plotly_chart(fig_hz, width="stretch")

        if err_country_df is not None and err_station_df is not None:
            e_col1, e_col2 = st.columns(2)
            with e_col1:
                st.markdown("**3. Sai số HGB theo quốc gia (Test 2024–2025)**")
                st.dataframe(err_country_df, width="stretch", height=320)
            with e_col2:
                st.markdown("**Top trạm có MAE cao nhất (thường ở miền Bắc VN mùa lạnh)**")
                st.dataframe(err_station_df.head(15), width="stretch", height=320)

        st.markdown(f"**4. Danh sách {len(alerts_df)} cảnh báo dị thường nhiệt độ (|ΔT| ≥ 2°C) — chuẩn nạp API**")
        af1, af2, af3 = st.columns([1.2, 1, 1])
        alert_countries = ["Tất cả"] + sorted(alerts_df["country"].dropna().unique().tolist())
        sel_ac = af1.selectbox("Lọc quốc gia cảnh báo", options=alert_countries, key="alert_country")
        sel_dir = af2.selectbox("Hướng dị thường", options=["Tất cả", "Nóng bất thường", "Lạnh bất thường"], key="alert_dir")
        alerts_f = alerts_df.copy()
        if sel_ac != "Tất cả":
            alerts_f = alerts_f[alerts_f["country"] == sel_ac]
        if sel_dir != "Tất cả":
            alerts_f = alerts_f[alerts_f["huong_di_thuong"] == sel_dir]
        with af3:
            st.download_button(
                label="Tải canh_bao_di_thuong.csv",
                data=alerts_f.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name="canh_bao_di_thuong.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(alerts_f, width="stretch", height=320)

    st.divider()
    st.subheader("Công cụ Dự báo thử nghiệm (Inference)")

    hgb_path = PATHS.model_dir / "hgb_temp_next_day.joblib"
    ridge_path = PATHS.model_dir / "ridge_temp_next_day.joblib"
    card_path = PATHS.model_dir / "model_card.json"

    if not hgb_path.exists() or not card_path.exists():
        st.info("Chưa có mô hình `.joblib` trong `models/`. Hãy chạy Bước 7 hoặc đồng bộ từ Kaggle ở Tab 1.")
        return

    try:
        model_hgb = joblib.load(hgb_path)
        model_ridge = joblib.load(ridge_path) if ridge_path.exists() else None
        card = json.loads(card_path.read_text(encoding="utf-8"))
        features = card["features"]
    except Exception as exc:
        st.warning(
            f"Không nạp được file `.joblib` (thường do khác phiên bản scikit-learn: {exc}). "
            "Hãy chạy lại Bước 7 ở Tab 1 (~14 giây) để train lại tương thích với máy bạn."
        )
        return

    feat_df = _read_parquet_if_exists(PATHS.features_dir / "ml_features.parquet")
    stations_df = _read_csv_if_exists(PATHS.processed_dir / "stations.csv")
    clim_df = _read_csv_if_exists(PATHS.features_dir / "clim_monthly_train.csv")

    mode = st.segmented_control(
        "Chọn cách nhập dữ liệu dự báo",
        options=["Lấy từ ngày thực tế trong tập dữ liệu", "Nhập thông số quan trắc hôm nay (thủ công)"],
        default="Lấy từ ngày thực tế trong tập dữ liệu",
    )

    if (mode or "").startswith("Lấy từ ngày thực tế") and feat_df is not None:
        st_list = sorted(feat_df["STATION"].astype(str).unique().tolist())
        idx_def = st_list.index("VMM00048825") if "VMM00048825" in st_list else 0
        c_st, c_dt = st.columns(2)
        chosen_st = c_st.selectbox("Chọn trạm ML", options=st_list, index=idx_def, key="inf_st")
        st_rows = feat_df[feat_df["STATION"].astype(str) == chosen_st].sort_values("date")
        date_opts = st_rows["date"].dt.strftime("%Y-%m-%d").tolist()
        chosen_dt = c_dt.selectbox("Chọn ngày t (dự báo cho ngày t+1)", options=date_opts, index=len(date_opts) - 1)

        row = st_rows[st_rows["date"].dt.strftime("%Y-%m-%d") == chosen_dt].iloc[[0]]
        pred_hgb = float(model_hgb.predict(row[features])[0])
        pred_ridge = float(model_ridge.predict(row[features])[0]) if model_ridge else np.nan
        actual = float(row["target"].iloc[0])

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Nhiệt độ hôm nay (t_lag0)", f"{float(row['t_lag0'].iloc[0]):.2f} °C")
        r2.metric("Dự báo ngày mai (HGB)", f"{pred_hgb:.2f} °C", delta=f"{pred_hgb - float(row['t_lag0'].iloc[0]):+.2f} °C")
        r3.metric("Dự báo ngày mai (Ridge)", f"{pred_ridge:.2f} °C" if not np.isnan(pred_ridge) else "N/A")
        r4.metric("Thực tế ngày mai", f"{actual:.2f} °C", delta=f"Sai số HGB: {pred_hgb - actual:+.2f} °C")

    else:
        if stations_df is None:
            st.warning("Thiếu `data/processed/stations.csv` để lấy tọa độ trạm.")
            return
        ml_st = stations_df[stations_df["dung_cho_ml"]] if "dung_cho_ml" in stations_df.columns else stations_df
        st_opts = ml_st["STATION"].tolist()
        chosen_st = st.selectbox(
            "Chọn trạm quan trắc",
            options=st_opts,
            format_func=lambda s: f"{s} — {ml_st.loc[ml_st['STATION'] == s, 'Station_name'].iloc[0]} ({ml_st.loc[ml_st['STATION'] == s, 'country'].iloc[0]})",
        )
        st_row = ml_st[ml_st["STATION"] == chosen_st].iloc[0]

        col1, col2, col3, col4 = st.columns(4)
        obs_date = col1.date_input("Ngày quan trắc (hôm nay)", value=date(2025, 12, 1))
        t0 = col2.number_input("T_mean hôm nay (°C)", value=24.0, step=0.1)
        tmax0 = col3.number_input("T_max hôm nay (°C)", value=27.5, step=0.1)
        tmin0 = col4.number_input("T_min hôm nay (°C)", value=20.5, step=0.1)

        col5, col6, col7, col8 = st.columns(4)
        t1 = col5.number_input("T_mean hôm qua (°C)", value=24.2, step=0.1)
        t2 = col6.number_input("T_mean 2 ngày trước (°C)", value=24.5, step=0.1)
        t7 = col7.number_input("T_mean 7 ngày trước (°C)", value=25.0, step=0.1)
        t_roll30 = col8.number_input("T_mean TB 30 ngày (°C)", value=25.2, step=0.1)

        col9, col10, col11, col12 = st.columns(4)
        dew0 = col9.number_input("Điểm sương (°C)", value=19.0, step=0.1)
        rh0 = col10.number_input("Độ ẩm (%)", value=75.0, step=1.0)
        wind0 = col11.number_input("Tốc độ gió (m/s)", value=2.5, step=0.1)
        slp0 = col12.number_input("Khí áp mực biển (hPa)", value=1014.0, step=0.5)

        col13, col14 = st.columns(2)
        slp_diff1 = col13.number_input("Biến thiên khí áp 24h (hPa)", value=0.0, step=0.2)
        rain1 = col14.number_input("Lượng mưa hôm qua (mm)", value=0.0, min_value=0.0, step=0.5)

        target_dt = pd.Timestamp(obs_date) + pd.Timedelta(days=1)
        today_m = pd.Timestamp(obs_date).month
        target_m = target_dt.month
        doy = target_dt.dayofyear

        clim_t = t_roll30
        clim_today = t_roll30
        if clim_df is not None:
            m_next = clim_df[(clim_df["STATION"] == chosen_st) & (clim_df["month"] == target_m)]
            m_today = clim_df[(clim_df["STATION"] == chosen_st) & (clim_df["month"] == today_m)]
            if len(m_next):
                clim_t = float(m_next["clim_t"].iloc[0])
            if len(m_today):
                clim_today = float(m_today["clim_t"].iloc[0])

        x_dict = {
            "t_lag0": t0,
            "t_lag1": t1,
            "t_lag2": t2,
            "t_lag7": t7,
            "tmax_lag0": tmax0,
            "tmin_lag0": tmin0,
            "t_roll3": float(np.mean([t0, t1, t2])),
            "t_roll7": float(np.mean([t0, t1, t2, t7])),
            "t_roll30": t_roll30,
            "dew_lag0": dew0,
            "rh_lag0": rh0,
            "wind_lag0": wind0,
            "slp_lag0": slp0,
            "slp_diff1": slp_diff1,
            "rain_lag1": rain1,
            "doy_sin": math.sin(2 * math.pi * doy / 365.25),
            "doy_cos": math.cos(2 * math.pi * doy / 365.25),
            "month": target_m,
            "clim_t": clim_t,
            "anom_lag0": t0 - clim_today,
            "lat": float(st_row["LATITUDE"]),
            "lon": float(st_row["LONGITUDE"]),
            "elevation": float(st_row["ELEVATION"]) if pd.notna(st_row["ELEVATION"]) else np.nan,
        }
        x_in = pd.DataFrame([x_dict])[features]
        pred_hgb = float(model_hgb.predict(x_in)[0])
        pred_ridge = float(model_ridge.predict(x_in)[0]) if model_ridge else np.nan

        o1, o2, o3 = st.columns(3)
        o1.metric(f"Dự báo ngày {target_dt.strftime('%Y-%m-%d')} (HGB)", f"{pred_hgb:.2f} °C", delta=f"{pred_hgb - t0:+.2f} °C so với hôm nay")
        o2.metric("Dự báo (Ridge)", f"{pred_ridge:.2f} °C" if not np.isnan(pred_ridge) else "N/A")
        o3.metric("Khí hậu TB tháng của trạm", f"{clim_t:.2f} °C")


def main() -> None:
    st.title("🌤️ Hệ thống Phân tích & Dự báo Khí tượng Đông Nam Á (GHCNh 2016–2025)")
    st.caption("Đồng bộ trực tiếp từ Kaggle (`lmt1616/bigdata-projectt6` hoặc output notebook) • Chạy local trên Visual Studio / Python")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "⚙️ Đồng bộ & Chạy Pipeline",
            "🗺️ Dashboard Khí hậu ĐNÁ",
            "🛡️ Chất lượng (QC) & Thư viện Biểu đồ",
            "🤖 Mô hình ML & Dự báo",
        ]
    )
    with tab1:
        render_sync_and_pipeline_tab()
    with tab2:
        render_climate_dashboard_tab()
    with tab3:
        render_qc_and_gallery_tab()
    with tab4:
        render_ml_and_forecast_tab()


if __name__ == "__main__":
    main()
