# Báo cáo mô tả ban đầu — GHCNh Đông Nam Á 2016–2025

## Nguồn và định dạng
- Nguồn: Kaggle `lmt1616/bigdata-projectt6` (bản sao dữ liệu GHCNh — Global Historical Climatology Network hourly — của NOAA/NCEI).
- Định dạng: {'.psv': 1620} — văn bản, phân cách bằng dấu `|` (PSV), mã hóa UTF-8/ASCII.
- Tổ chức: 1 thư mục/năm, 1 file/trạm/năm, tên file `GHCNh_<STATION>_<YEAR>.psv`.
- Số file: 1,620 | tổng dung lượng: 8.03 GB.
- Header giống nhau ở tất cả file: True (329 cột = 11 cột định danh/thời gian + 53 biến × 6).

## Phạm vi
- Số trạm: 162 thuộc 10 quốc gia; mỗi trạm có file cho đủ 10–10 năm.
- Thời gian (UTC): 2016-01-01 00:00:00 → 2025-12-31 23:30:00.
- Tổng số dòng (lần quan trắc): 10,806,817.
- Số trạm theo quốc gia: {'Malaysia': 23, 'Indonesia': 23, 'Thái Lan': 23, 'Philippines': 23, 'Myanmar': 23, 'Việt Nam': 22, 'Lào': 17, 'Campuchia': 4, 'Singapore': 3, 'Brunei': 1}.

## Mức độ có dữ liệu (toàn bộ 10 năm)
- Nhiệt độ: 99.9% | Điểm sương: 99.7% | Độ ẩm: 99.7%
- Tốc độ gió: 99.7% | Hướng gió: 99.9% | Gió giật: 0.5%
- Khí áp mực biển: 32.4% | Altimeter: 80.9% | Tầm nhìn: 98.4%
- Mưa 1 giờ: 0.73% | Mưa 3h: 2.51% | 6h: 3.59% | 12h: 1.53% | 24h: 3.51%
- Số biến gần như rỗng (≤ 1%): 25 / 53.

## Lưu ý ban đầu cho bước Data Quality
- `wind_direction = 999` xuất hiện ở 24.6% số dòng (đi kèm mã C = lặng gió / V = hướng thay đổi) → không được tính trung bình trực tiếp.
- Trạm thiếu độ cao (ELEVATION = -999.9): ['LAM00048926'].
- Thời gian theo UTC; tần suất quan trắc khác nhau giữa các trạm (SYNOP 3 giờ/lần, METAR 30–60 phút/lần).

## Đầu ra của Bước 1
- `data/interim/ghcnh_core/ghcnh_core_<YEAR>.parquet`: 15 biến giá trị + 40 cột mã, thời gian `DATE` theo UTC.
- `data/interim/stations.csv`: danh sách trạm, tọa độ, độ cao, quốc gia.
- `reports/file_inventory.csv`, `reports/column_completeness.csv`, `reports/data_dictionary.csv`.
