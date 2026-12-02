"""API dự báo và cảnh báo nhiệt độ – bước Decision/Action của pipeline GHCNh Đông Nam Á.

Chạy (từ thư mục gốc BData):
    pip install fastapi uvicorn
    uvicorn api.app:app --reload
Mở tài liệu tương tác: http://127.0.0.1:8000/docs
"""
import json
import os
from datetime import date as Date
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(os.environ.get("BDATA_DIR", Path(__file__).resolve().parent.parent))

# ---- nạp dữ liệu và mô hình một lần khi khởi động ----
MODEL = joblib.load(ROOT / "models" / "hgb_temp_next_day.joblib")
CARD = json.load(open(ROOT / "models" / "model_card.json", encoding="utf-8"))
FEATURES = CARD["features"]
FEAT = pd.read_parquet(ROOT / "data" / "features" / "ml_features.parquet")
FEAT["STATION"] = FEAT["STATION"].astype(str)
FEAT["date"] = pd.to_datetime(FEAT["date"]).dt.date
STATIONS = pd.read_csv(ROOT / "data" / "processed" / "stations.csv")
MONTHLY = pd.read_csv(ROOT / "data" / "dashboard" / "ls_monthly_station.csv")
NAMES = dict(zip(STATIONS["STATION"], STATIONS["Station_name"]))

app = FastAPI(title="GHCNh Đông Nam Á – API dự báo và cảnh báo nhiệt độ",
              description="Dự báo nhiệt độ trung bình ngày hôm sau (mô hình HGB) và cảnh báo dị thường nhiệt độ tháng.",
              version="1.0")


def _row(station: str, day: Optional[Date]):
    d = FEAT[FEAT["STATION"] == station]
    if d.empty:
        raise HTTPException(404, f"Trạm {station} không thuộc 103 trạm dùng cho mô hình (xem /stations).")
    if day is None:
        return d.loc[d["date"].idxmax()]
    r = d[d["date"] == day]
    if r.empty:
        raise HTTPException(404, f"Không có đủ dữ liệu ngày {day} cho trạm {station} (ngày không đủ dữ liệu hoặc ngoài 2016–2025).")
    return r.iloc[0]


@app.get("/")
def info():
    return {"mo_hinh": "HistGradientBoostingRegressor", "muc_tieu": CARD["target"],
            "sai_so_test_MAE": CARD["test_metrics"]["HistGradientBoosting"]["MAE"],
            "du_lieu": "2016-01-01 → 2025-12-31", "so_tram": int(FEAT["STATION"].nunique()),
            "endpoints": ["/stations", "/stations/reliable", "/forecast/{station}", "/alerts/anomaly"]}


@app.get("/stations")
def stations(country: Optional[str] = None):
    """Danh sách 103 trạm có mô hình dự báo."""
    s = STATIONS[STATIONS["dung_cho_ml"]]
    if country:
        s = s[s["country"] == country]
    return s[["STATION", "Station_name", "country", "LATITUDE", "LONGITUDE", "ELEVATION"]].to_dict("records")


@app.get("/stations/reliable")
def reliable():
    """Số trạm tin cậy theo mục đích sử dụng (kết quả Bước 3)."""
    return {k: int(STATIONS[k].sum()) for k in ["dung_cho_ml", "dung_cho_dashboard", "dung_cho_mua"]} | {
        "khong_dung_duoc": STATIONS.loc[~STATIONS["dung_cho_dashboard"], "STATION"].tolist()}


@app.get("/forecast/{station}")
def forecast(station: str, date: Optional[Date] = Query(None, description="Ngày quan trắc t (YYYY-MM-DD); mặc định ngày mới nhất"),
             nguong: float = Query(3.0, description="Ngưỡng lệch so với khí hậu tháng để cảnh báo (°C)")):
    """Dự báo nhiệt độ trung bình ngày t+1 từ dữ liệu đến hết ngày t."""
    r = _row(station, date)
    pred = float(MODEL.predict(pd.DataFrame([r[FEATURES].astype(float)]))[0])
    clim = float(r["clim_t"])
    out = {"tram": station, "ten_tram": NAMES.get(station), "quoc_gia": r["country"],
           "ngay_quan_trac": str(r["date"]), "ngay_du_bao": str(r["target_date"])[:10],
           "nhiet_do_hom_nay": round(float(r["t_lag0"]), 2), "du_bao_ngay_mai": round(pred, 2),
           "khi_hau_thang": round(clim, 2), "lech_so_voi_khi_hau": round(pred - clim, 2),
           "canh_bao": "nóng bất thường" if pred - clim >= nguong else ("lạnh bất thường" if pred - clim <= -nguong else "bình thường")}
    if pd.notna(r["target"]):
        out["thuc_te"] = round(float(r["target"]), 2)
        out["sai_so"] = round(pred - float(r["target"]), 2)
    return out


@app.get("/alerts/anomaly")
def anomaly(threshold: float = 2.0, year: Optional[int] = None, country: Optional[str] = None, limit: int = 50):
    """Các tháng có nhiệt độ trung bình lệch khỏi trung bình 2016–2025 vượt ngưỡng (°C)."""
    m = MONTHLY[MONTHLY["dung_cho_dashboard"] == "Có"].dropna(subset=["temp_mean_anomaly"])
    if year:
        m = m[m["year"] == year]
    if country:
        m = m[m["country"] == country]
    m = m[m["temp_mean_anomaly"].abs() >= threshold].sort_values("temp_mean_anomaly", key=abs, ascending=False)
    cols = ["STATION", "station_name", "country", "year", "month", "temp_mean", "temp_mean_anomaly"]
    return {"nguong": threshold, "so_canh_bao": int(len(m)), "canh_bao": m[cols].head(limit).to_dict("records")}
