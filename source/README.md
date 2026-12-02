# Phân tích dữ liệu khí tượng khu vực Đông Nam Á (GHCNh 2016–2025)

Đồ án học phần **Nhập môn dữ liệu lớn (841065)** – Nhóm 1 – Trường Đại học Sài Gòn.
GV hướng dẫn: Lê Nhị Lãm Thúy.

Pipeline 7 bước của quy trình xử lý dữ liệu lớn (Sources → Ingestion → Storage → Processing → Analytics → Presentation → Decision/Action) trên dữ liệu khí tượng theo giờ GHCNh của NOAA: 162 trạm, 10 nước Đông Nam Á, 1.620 tệp, 8,03 GB, 10.806.817 dòng.

---

## 1. Repo này có gì

```
(thư mục repo)/
├── notebooks/        01 → 09: các bước của pipeline (xem bảng mục 5)
├── scripts/          bench_spark_pandas.py, run_bench_may_ca_nhan.py (đo pandas và Spark)
├── api/              app.py – API dự báo và cảnh báo (FastAPI)
├── models/           mô hình HGB, Ridge đã huấn luyện + model_card.json
├── data/
│   ├── processed/    bảng Gold daily_station.parquet, stations.csv
│   ├── features/     bảng đặc trưng cho học máy
│   └── dashboard/    5 tệp ls_*.csv cho Looker Studio
├── reports/          bảng kết quả (eda, quality, ml, benchmark) và hình (figures)
├── docs/             ghcnh_DOCUMENTATION.pdf – tài liệu chính thức của GHCNh
├── bao_cao/          báo cáo (.docx), bộ câu hỏi vấn đáp, readme.txt
├── requirements.txt  danh sách thư viện
└── README.md         tệp này
```

**Không có trong repo** (quá lớn, tự tải hoặc tự tạo lại khi chạy):

| Thư mục / tệp | Cách có lại |
|---|---|
| `archive.zip` (dữ liệu gốc, 484 MB) | Tải từ Kaggle (mục 3) |
| `data/raw/` (dữ liệu gốc giải nén, 8 GB) | Notebook 01 tự giải nén từ `archive.zip` |
| `data/interim/` (Parquet trung gian, 200 MB) | Chạy notebook 01 và 03 |
| `.venv/` | Tạo ở mục 2 |

Nhờ đã có sẵn `data/processed`, `data/features`, `data/dashboard`, `models` và `reports`, **có thể chạy ngay notebook 05, 06, 07, 09 và API mà không cần tải dữ liệu gốc**. Muốn chạy 01–04 và 08 thì cần dữ liệu gốc.

---

## 2. Cài đặt môi trường

### Yêu cầu
- Windows 10/11 (đã kiểm tra trên Windows 11), Linux hoặc macOS
- Python 3.10 trở lên (đã kiểm tra với **Python 3.11.9**)
- Khoảng 10 GB ổ cứng trống nếu chạy từ dữ liệu gốc; RAM khuyến nghị từ 8 GB
- Chỉ notebook 08 (Spark) mới cần thêm Java 17 – xem mục 6

### 2.1. Tải code
```
git clone <link-repo-github>
cd <tên-thư-mục-repo>
```
(hoặc bấm **Code → Download ZIP** trên GitHub rồi giải nén)

### 2.2. Tạo môi trường ảo và cài thư viện

**PowerShell (Windows):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python -m pip install -r requirements.txt
```

**Command Prompt (Windows):**
```bat
python -m venv .venv
.venv\Scripts\activate
set PYTHONUTF8=1
python -m pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ghi chú:
- Kích hoạt thành công thì đầu dòng lệnh có chữ `(.venv)`.
- `PYTHONUTF8=1` là **bắt buộc trên Windows**: `requirements.txt` có ghi chú tiếng Việt, thiếu dòng này pip báo lỗi `UnicodeDecodeError ... cp1252`.
- Dòng `Set-ExecutionPolicy ... -Scope Process` chỉ có tác dụng trong cửa sổ PowerShell đang mở, không thay đổi cài đặt máy.
- Nếu máy có nhiều bản Python hoặc lệnh `python` không chạy, gọi thẳng đường dẫn `python.exe`, ví dụ `D:\Python311\python.exe -m venv .venv`.
- Ổ C đầy: đặt thư mục tạm và cache của pip sang ổ khác trước khi cài
  (PowerShell: `$env:TEMP="D:\tmp"; $env:TMP="D:\tmp"; $env:PIP_CACHE_DIR="D:\tmp\pip"`).

Kiểm tra phiên bản sau khi cài:
```
python -c "import sys,pandas,numpy,pyarrow,sklearn;print(sys.version,pandas.__version__,numpy.__version__,pyarrow.__version__,sklearn.__version__)"
```
Kết quả đúng: pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2 (pyarrow từ 21 trở lên). **Giữ đúng scikit-learn 1.7.2** để nạp được các mô hình trong `models/`.

**Mỗi lần mở cửa sổ dòng lệnh mới** cần vào lại thư mục repo, kích hoạt `.venv` và đặt lại `PYTHONUTF8=1`.

---

## 3. Tải dữ liệu gốc (chỉ cần khi chạy notebook 01–04, 08)

Dataset trên Kaggle: **lmt1616/bigdata-projectt6** – https://www.kaggle.com/datasets/lmt1616/bigdata-projectt6

1. Đăng nhập Kaggle, mở trang dataset, bấm **Download** → được tệp `archive.zip` (khoảng 484 MB).
2. Đặt `archive.zip` vào **thư mục gốc của repo** (cùng cấp với `notebooks/`), **không cần giải nén**.

Notebook 01 tự tìm dữ liệu theo thứ tự `data/raw/GHCNh_SEA_2016_2025` → `archive/GHCNh_SEA_2016_2025` → `archive.zip` (tự giải nén vào `data/raw/`).

---

## 4. Chạy notebook

```
jupyter notebook
```
Trình duyệt mở trang Jupyter (nếu không, chép link `http://localhost:8888/tree?token=...` trong cửa sổ dòng lệnh). **Không đóng cửa sổ dòng lệnh** khi đang dùng Jupyter.

Với từng notebook:
1. Vào thư mục `notebooks/`, mở notebook.
2. Chọn **Kernel → Restart Kernel and Run All Cells** (chỉ bấm **một lần**; bấm thêm khi đang chạy sẽ chạy lại toàn bộ lần nữa).
3. Ô đang chạy hiện `[*]`, chạy xong hiện số. Notebook xong khi ô cuối có số và không ô nào có khung lỗi đỏ.
4. **Ctrl+S** để lưu, rồi **File → Close and Shut Down Notebook** để giải phóng RAM trước khi mở notebook tiếp theo.

Chạy đúng thứ tự **01 → 02 → … → 07**, sau đó 08 và 09. Dùng `01_load_data.ipynb` (bản `01_load_data_kaggle.ipynb` dành cho Kaggle).

---

## 5. Các notebook và kết quả cần đạt

| Notebook | Bước | Đầu vào | Đầu ra | Thời gian* | Kết quả kiểm tra |
|---|---|---|---|---|---|
| 01_load_data | Ingestion, Storage | archive.zip | data/interim/ghcnh_core, stations.csv, reports/ | ~12 phút | 1.620 tệp; 10.806.817 dòng |
| 02_eda | Analytics (khám phá) | ghcnh_core | reports/eda, 12 hình 02_*.png | ~1–2 phút | 103 trạm đủ 10 năm; xu hướng +0,05 °C/10 năm |
| 03_data_quality | Processing (chất lượng) | ghcnh_core | data/interim/ghcnh_qc, stations_qc.csv | ~1–2 phút | 1.209 trạm-năm tốt; 103 / 124 / 35 trạm |
| 04_cleaning_transform | Processing (làm sạch) | ghcnh_qc | data/processed (Gold) | ~25 giây | Gold 580.877 dòng × 19 cột |
| 05_aggregation_looker | Presentation | Gold | data/dashboard/ls_*.csv | ~12 giây | 5 tệp CSV (19.301 / 1.200 / 120 / 100 / 162 dòng) |
| 06_feature_engineering | Analytics (học máy) | Gold | data/features | ~10 giây | train 259.452 / val 37.086 / test 74.293 |
| 07_model_training | Analytics (học máy) | data/features | models/, reports/ml | ~1–2 phút | HGB: MAE 0,671, RMSE 0,882, R² 0,885, skill +9,9% |
| 08_spark_benchmark | Processing (Spark) | ghcnh_qc, Gold | reports/benchmark | vài phút | Spark = pandas: 580.893 trạm-ngày, lệch ≤ 3,5×10⁻⁶ °C |
| 09_danh_gia_mo_rong | Analytics (mở rộng) | reports/ml, features, Gold, dashboard | bootstrap_mae.csv, horizon_results.csv, canh_bao_di_thuong.csv | vài phút | MAE HGB 0,671 [0,662–0,679]; 200 cảnh báo dị thường |

\* Đo trên máy Intel Core i5-12500H, 16 GB RAM, Windows 11.

Notebook 01 và 03 lưu **checkpoint** theo năm. Chạy lại lần hai sẽ đọc checkpoint nên rất nhanh; muốn đo lại thời gian thật của notebook 01 thì xóa `data/interim/_scan_cache/` trước khi chạy.

---

## 6. Notebook 08 – so sánh pandas và Spark (cần Java)

1. Cài **JDK 17** (ví dụ Eclipse Temurin 17, bản .zip hoặc .msi).
2. **Chỉ trên Windows**: tải `winutils.exe` và `hadoop.dll` bản Hadoop 3.3.x (ví dụ từ kho GitHub `cdarlint/winutils`), đặt vào một thư mục `...\hadoop\bin`.
3. Trước khi mở Jupyter, khai báo đường dẫn (PowerShell, thay bằng đường dẫn trên máy bạn):
   ```powershell
   $env:JAVA_HOME = "D:\java\jdk-17..."
   $env:HADOOP_HOME = "D:\hadoop"
   $env:PATH = "$env:JAVA_HOME\bin;$env:HADOOP_HOME\bin;$env:PATH"
   java -version
   jupyter notebook
   ```
   `java -version` phải in ra phiên bản 17.
4. Mở `08_spark_benchmark.ipynb` → Restart Kernel and Run All Cells. Windows có thể hỏi tường lửa cho Java: Allow hay Cancel đều được.

Tái lập đầy đủ Bảng 5.10 của báo cáo (1, 5, 10 năm và dữ liệu nhân bản ×2, ×4, mỗi mức 3 lần, khoảng 15–25 phút; cần khoảng 2 GB trống cho dữ liệu nhân bản tạm):
```
python scripts/run_bench_may_ca_nhan.py
```
Kết quả: `reports/benchmark/may_ca_nhan_*.csv`.

Không cài được Java/Spark: chạy notebook 08 trên Kaggle (Add Input là BDataProjectB3 và BDataProjectB4) hoặc Databricks Free Edition.

---

## 7. Chạy API dự báo và cảnh báo

API dùng `models/`, `data/features/`, `data/processed/stations.csv`, `data/dashboard/ls_monthly_station.csv` (đã có sẵn trong repo).

```
uvicorn api.app:app --reload
```
Mở **http://127.0.0.1:8000/docs** → chọn endpoint → **Try it out** → **Execute**.

| Endpoint | Chức năng |
|---|---|
| `GET /` | Thông tin mô hình |
| `GET /stations?country=` | 103 trạm có mô hình, lọc theo nước |
| `GET /stations/reliable` | Số trạm tin cậy cho ML, dashboard, mưa |
| `GET /forecast/{station}?date=&nguong=` | Dự báo nhiệt độ TB ngày hôm sau, gắn cảnh báo nóng/lạnh bất thường |
| `GET /alerts/anomaly?threshold=&year=&country=` | Các trạm-tháng có dị thường vượt ngưỡng |

Ví dụ kiểm tra: `GET /forecast/VMM00048825?date=2024-01-20` (Hà Đông) phải trả `"du_bao_ngay_mai": 21.17`, `"thuc_te": 16.9`, `"canh_bao": "nóng bất thường"`.
Tắt API: **Ctrl+C** trong cửa sổ dòng lệnh.

---

## 8. Chạy trên Kaggle

Chuỗi notebook trên Kaggle: **BDataProject (B1) → BDataProjectB2 … BDataProjectB7**. Notebook sau dùng **Add Input → Notebooks → Your Work** để lấy đầu ra đã **Save Version** của notebook trước:

| Notebook | Add Input |
|---|---|
| BDataProject (B1) | Dataset lmt1616/bigdata-projectt6 |
| BDataProjectB2, B3 | BDataProject (B1) |
| BDataProjectB4 | BDataProjectB3 |
| BDataProjectB5, B6 | BDataProjectB4 |
| BDataProjectB7 | BDataProjectB6 |

Mỗi notebook: Run All → **Save Version → Save & Run All (Commit)**. Kết quả tải ở tab **Output**.

---

## 9. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `Set-Location: A positional parameter cannot be found` khi gõ `cd /d` | Đang ở PowerShell: dùng `cd D:\...` (bỏ `/d`) hoặc dùng lệnh PowerShell ở mục 2.2 |
| `.venv\Scripts\activate` không chạy trong PowerShell | Dùng `.\.venv\Scripts\Activate.ps1` sau lệnh `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `Python was not found` | Chưa kích hoạt `.venv`, hoặc gọi thẳng đường dẫn `python.exe` |
| pip báo `UnicodeDecodeError ... cp1252` | Đặt `PYTHONUTF8=1` rồi cài lại |
| Notebook 02 báo không tìm thấy ghcnh_core | Chưa chạy notebook 01 (hoặc thiếu `archive.zip`) |
| Lỗi hoặc cảnh báo khi nạp `.joblib` | Cài đúng `scikit-learn==1.7.2` |
| Spark báo `Illegal Parquet type: TIMESTAMP(NANOS)` | Notebook 08 đã bật `spark.sql.legacy.parquet.nanosAsLong`; đừng xóa dòng cấu hình này |
| Spark lỗi trên Windows khi ghi tệp | Thiếu `winutils.exe`/`hadoop.dll` hoặc chưa đặt `HADOOP_HOME`; nếu vẫn lỗi chép `hadoop.dll` vào `C:\Windows\System32` |
| API báo 404 cho một trạm | Trạm không thuộc 103 trạm có mô hình – xem `/stations` |
| Thiếu RAM | Tắt game, trình duyệt nhiều tab; đóng (Shut Down) notebook trước khi mở notebook sau |

Chi tiết phương pháp và kết quả: xem báo cáo, Chương 4–6.

---

## 10. Thành viên

| Họ tên | MSSV |
|---|---|
| Ngô Gia Khánh | 3123411148 |
| Lê Minh Thịnh | 3123411283 |
| Khương Thanh Bình | 3123411034 |
| Nguyễn Hữu Phước | 3123411234 |
| Ngũ Vĩnh Thịnh | 3123411285 |

Dữ liệu: NOAA National Centers for Environmental Information, Global Historical Climatology Network hourly (GHCNh), Version 1, doi:10.25921/jp3d-3v19.
