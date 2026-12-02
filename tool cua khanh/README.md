# GHCNh Đông Nam Á — Tool Phân tích & Dự báo Thời tiết (Local / Visual Studio)

Tool chuyển thể toàn bộ pipeline 7 bước từ 7 notebook (`bdataproject.ipynb` → `bdataprojectb7.ipynb`) và báo cáo đồ án thành ứng dụng chạy trực tiếp trên máy tính Windows bằng **Visual Studio 2022/2026** (hoặc terminal).

## 1. Chạy trực tiếp bằng file `.exe` (không cần mở Visual Studio)
- Nhấp đúp file **`BigDataWeatherTool.exe`** ngay tại thư mục gốc để mở thẳng **Dashboard tương tác (Streamlit + Plotly)** trên trình duyệt.
- Các tùy chọn dòng lệnh bổ sung (nếu cần):
  - `BigDataWeatherTool.exe --api`: khởi động API tại `http://127.0.0.1:8000` (`/health`, `/analytics/summary`, `/anomalies`, `/predict/next-day`).
  - `BigDataWeatherTool.exe --pipeline --source none --from-step 8 --to-step 8`: chạy pipeline CLI.

## 2. Mở và chạy bằng Visual Studio 2022/2026
1. Mở **Visual Studio** → chọn **Open a project or solution** → mở file `BigDataWeatherTool.sln` (cần có workload *Python development* trong Visual Studio Installer).
   - Hoặc dùng **Open a local folder** trỏ vào thư mục này và chọn Python interpreter là `.venv\Scripts\python.exe`.
2. Mặc định nút **Start (`F5`)** đang trỏ vào `launch_dashboard.py` để mở **Dashboard tương tác (Streamlit + Plotly)** trên trình duyệt.
   - Nếu muốn bấm `F5` chạy thẳng chế độ dòng lệnh (không mở web), nhấp chuột phải vào `run_pipeline.py` trong *Solution Explorer* → chọn **Set as Startup File**.

## 2. Hai chế độ đồng bộ trực tiếp từ trang đồ án trên Kaggle
- **Chế độ 1 — Dataset gốc (`lmt1616/bigdata-projectt6`):** tải 1.620 file `.psv` (~8.03 GB, lưu cache dùng lại cho các lần sau) và chạy đầy đủ **Bước 1 → Bước 7**.
- **Chế độ 2 — Output các Kaggle Notebook (`lmt1616/bdataproject*`):** kéo thẳng các file đã tổng hợp từ Kaggle (`ghcnh_core`, `daily_station.parquet`, `ml_features.parquet`, `ls_*.csv`, `models/`, ...) về máy và tự động chạy các bước còn lại + xuất biểu đồ.
  - *Lưu ý:* Nếu dataset/notebook để **Private** hoặc dùng tính năng kéo `kernels output` qua Kaggle API, hãy đặt file `kaggle.json` tại `C:\Users\<TenBan>\.kaggle\kaggle.json` hoặc nhập `KAGGLE_USERNAME` / `KAGGLE_KEY` ngay trên giao diện Tab 1 của Dashboard.

## 3. Chạy nhanh qua Terminal (trong Visual Studio: `View → Terminal`)
```powershell
# Khởi động Dashboard giao diện Web Local (khuyến nghị)
.\.venv\Scripts\python.exe launch_dashboard.py

# Hoặc chạy Pipeline CLI (trỏ tới Dataset gốc Kaggle B1 -> B7 và mở báo cáo HTML)
.\.venv\Scripts\python.exe run_pipeline.py --source dataset --open-report

# Hoặc kéo Output các Kaggle Notebooks rồi chạy tiếp và mở báo cáo HTML
.\.venv\Scripts\python.exe run_pipeline.py --source notebooks --open-report
```

## 4. Đầu ra được sinh tự động
- **Dữ liệu các tầng:** `data/interim/`, `data/processed/daily_station.parquet`, `data/dashboard/ls_*.csv`, `data/features/ml_features.parquet`
- **Mô hình ML:** `models/hgb_temp_next_day.joblib`, `models/ridge_temp_next_day.joblib`, `models/model_card.json`
- **Biểu đồ trực quan:** `reports/figures/*.png` + báo cáo tổng hợp offline `reports/bao_cao_truc_quan.html`
