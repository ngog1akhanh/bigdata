"""Lightweight ASGI API (Starlette / uvicorn) serving Step 5 analytics, ML predictions, and anomaly alerts."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from src.config import ProjectPaths

PATHS = ProjectPaths.from_work_dir(Path(__file__).resolve().parent)


@lru_cache(maxsize=1)
def _load_models() -> tuple[Any, Any | None, list[str]]:
    hgb_path = PATHS.model_dir / "hgb_temp_next_day.joblib"
    ridge_path = PATHS.model_dir / "ridge_temp_next_day.joblib"
    card_path = PATHS.model_dir / "model_card.json"
    if not hgb_path.exists() or not card_path.exists():
        raise FileNotFoundError("Chưa có mô hình trong models/. Hãy chạy pipeline Bước 7 trước.")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    hgb = joblib.load(hgb_path)
    ridge = joblib.load(ridge_path) if ridge_path.exists() else None
    return hgb, ridge, list(card["features"])


def _read_csv_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records", force_ascii=False))


async def health(_request: Request) -> JSONResponse:
    """Return service readiness and available Step 5 / B9 artifacts."""
    alerts_path = PATHS.ml_dir / "canh_bao_di_thuong.csv"
    summary_path = PATHS.ml_dir / "step5_analytics_summary.json"
    return JSONResponse(
        {
            "status": "ok",
            "model_ready": (PATHS.model_dir / "hgb_temp_next_day.joblib").exists(),
            "alerts_ready": alerts_path.exists(),
            "analytics_summary_ready": summary_path.exists(),
        }
    )


async def get_analytics_summary(_request: Request) -> JSONResponse:
    """Return consolidated Step 5 (B2, B6, B7, B9) metrics and evaluation tables."""
    summary_path = PATHS.ml_dir / "step5_analytics_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    return JSONResponse(
        {
            "summary": summary,
            "test_results": _read_csv_records(PATHS.ml_dir / "test_results.csv"),
            "bootstrap_ci": _read_csv_records(PATHS.ml_dir / "bootstrap_skill_ci.csv"),
            "horizon_1_7": _read_csv_records(PATHS.ml_dir / "horizon_1_7_results.csv"),
            "error_by_country": _read_csv_records(PATHS.ml_dir / "error_by_country.csv"),
        }
    )


async def get_anomalies(request: Request) -> JSONResponse:
    """Return filtered monthly temperature anomaly alerts (|ΔT| >= 2 C) from B9."""
    alerts_path = PATHS.ml_dir / "canh_bao_di_thuong.csv"
    if not alerts_path.exists():
        return JSONResponse(
            {"error": "Chưa có canh_bao_di_thuong.csv. Hãy chạy Bước 8 (B9) trước."},
            status_code=404,
        )

    df = pd.read_csv(alerts_path)
    country = request.query_params.get("country")
    year = request.query_params.get("year")
    direction = request.query_params.get("direction")
    limit_raw = request.query_params.get("limit", "200")

    if country:
        df = df[df["country"].str.lower() == country.strip().lower()]
    if year:
        df = df[df["year"] == int(year)]
    if direction:
        df = df[df["huong_di_thuong"].str.contains(direction.strip(), case=False, na=False)]

    limit = max(1, min(int(limit_raw), 1000))
    records = json.loads(df.head(limit).to_json(orient="records", force_ascii=False))
    return JSONResponse({"total_matching": int(len(df)), "returned": len(records), "alerts": records})


async def predict_next_day(request: Request) -> JSONResponse:
    """Predict next-day mean temperature (°C) from JSON observation payload."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "JSON body không hợp lệ."}, status_code=400)

    try:
        hgb, ridge, features = _load_models()
    except FileNotFoundError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)

    station_id = str(payload.get("station", "")).strip()
    stations_path = PATHS.processed_dir / "stations.csv"
    clim_path = PATHS.features_dir / "clim_monthly_train.csv"
    if not stations_path.exists():
        return JSONResponse({"error": "Thiếu data/processed/stations.csv."}, status_code=503)

    st_df = pd.read_csv(stations_path)
    st_match = st_df[st_df["STATION"].astype(str) == station_id]
    if st_match.empty:
        return JSONResponse({"error": f"Không tìm thấy trạm '{station_id}'."}, status_code=404)
    st_row = st_match.iloc[0]

    try:
        obs_date = pd.Timestamp(payload.get("date", "2025-12-01"))
        target_date = obs_date + pd.Timedelta(days=1)
        t0 = float(payload["t_lag0"])
        t1 = float(payload.get("t_lag1", t0))
        t2 = float(payload.get("t_lag2", t1))
        t7 = float(payload.get("t_lag7", t0))
        t_roll30 = float(payload.get("t_roll30", t0))
    except (KeyError, TypeError, ValueError) as exc:
        return JSONResponse({"error": f"Thiếu hoặc sai định dạng tham số đầu vào (cần t_lag0, date): {exc}"}, status_code=400)

    clim_t = t_roll30
    clim_today = t_roll30
    if clim_path.exists():
        clim_df = pd.read_csv(clim_path)
        m_next = clim_df[(clim_df["STATION"].astype(str) == station_id) & (clim_df["month"] == target_date.month)]
        m_today = clim_df[(clim_df["STATION"].astype(str) == station_id) & (clim_df["month"] == obs_date.month)]
        if len(m_next):
            clim_t = float(m_next["clim_t"].iloc[0])
        if len(m_today):
            clim_today = float(m_today["clim_t"].iloc[0])

    doy = target_date.day_of_year
    row = {
        "t_lag0": t0,
        "t_lag1": t1,
        "t_lag2": t2,
        "t_lag7": t7,
        "tmax_lag0": float(payload.get("tmax_lag0", t0 + 3.0)),
        "tmin_lag0": float(payload.get("tmin_lag0", t0 - 3.0)),
        "t_roll3": float(np.mean([t0, t1, t2])),
        "t_roll7": float(np.mean([t0, t1, t2, t7])),
        "t_roll30": t_roll30,
        "dew_lag0": float(payload.get("dew_lag0", np.nan)),
        "rh_lag0": float(payload.get("rh_lag0", np.nan)),
        "wind_lag0": float(payload.get("wind_lag0", np.nan)),
        "slp_lag0": float(payload.get("slp_lag0", np.nan)),
        "slp_diff1": float(payload.get("slp_diff1", np.nan)),
        "rain_lag1": float(payload.get("rain_lag1", np.nan)),
        "doy_sin": math.sin(2.0 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2.0 * math.pi * doy / 365.25),
        "month": int(target_date.month),
        "clim_t": clim_t,
        "anom_lag0": t0 - clim_today,
        "lat": float(st_row["LATITUDE"]),
        "lon": float(st_row["LONGITUDE"]),
        "elevation": float(st_row["ELEVATION"]) if pd.notna(st_row["ELEVATION"]) else np.nan,
    }
    x_in = pd.DataFrame([row])[features]
    pred_hgb = float(hgb.predict(x_in)[0])
    pred_ridge = float(ridge.predict(x_in)[0]) if ridge is not None else None

    return JSONResponse(
        {
            "station": station_id,
            "station_name": str(st_row["Station_name"]),
            "country": str(st_row["country"]),
            "obs_date": obs_date.strftime("%Y-%m-%d"),
            "target_date": target_date.strftime("%Y-%m-%d"),
            "pred_hgb_c": round(pred_hgb, 3),
            "pred_ridge_c": round(pred_ridge, 3) if pred_ridge is not None else None,
            "climatology_c": round(clim_t, 3),
        }
    )


routes = [
    Route("/health", health, methods=["GET"]),
    Route("/analytics/summary", get_analytics_summary, methods=["GET"]),
    Route("/anomalies", get_anomalies, methods=["GET"]),
    Route("/predict/next-day", predict_next_day, methods=["POST"]),
]

app = Starlette(routes=routes)
