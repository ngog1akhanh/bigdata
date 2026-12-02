"""Chạy lại so sánh pandas vs PySpark trên máy cá nhân (Windows/Linux).
Cách chạy (đứng ở thư mục BData):   python scripts/run_bench_may_ca_nhan.py
Kết quả: reports/benchmark/may_ca_nhan_tat_ca_lan_chay.csv  (mọi lần chạy)
         reports/benchmark/may_ca_nhan_tong_hop.csv         (trung vị 3 lần)
         reports/benchmark/may_ca_nhan_cau_hinh.txt         (cấu hình máy)
"""
import sys, json, shutil, subprocess, platform, statistics
from pathlib import Path
import psutil, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "scripts" / "bench_spark_pandas.py"
QC = ROOT / "data" / "interim" / "ghcnh_qc"
OUT = ROOT / "reports" / "benchmark"; OUT.mkdir(parents=True, exist_ok=True)
TMP = ROOT / "data" / "bench_tmp"
REPEAT = 3

files = sorted(QC.glob("ghcnh_qc_*.parquet"))
assert len(files) == 10, f"Cần 10 tệp ghcnh_qc trong {QC}, đang có {len(files)}"

def make_copies(k):                       # nhân bản dữ liệu k lần, đổi mã trạm cho mỗi bản sao
    d = TMP / f"x{k}_doi_ma"; d.mkdir(parents=True, exist_ok=True)
    for f in files:
        for c in range(k):
            dst = d / f"ghcnh_qc_{f.stem.split('_')[-1]}_c{c}.parquet"
            if dst.exists(): continue
            t = pd.read_parquet(f)
            t["STATION"] = t["STATION"].astype(str) + f"_c{c}"   # bản sao = trạm mới
            t.to_parquet(dst, index=False)
    return d

CHI_NHAN_BAN = "--chi-nhan-ban" in sys.argv     # chỉ chạy lại mức x2, x4
cases = [] if CHI_NHAN_BAN else [("1 năm", QC, 1), ("5 năm", QC, 5), ("10 năm", QC, 10)]
cases += [("x2", make_copies(2), 20), ("x4", make_copies(4), 40)]
SUFFIX = "_nhan_ban" if CHI_NHAN_BAN else ""

info = (f"Hệ điều hành: {platform.platform()}\nCPU: {platform.processor()} | "
        f"{psutil.cpu_count(logical=False)} nhân vật lý, {psutil.cpu_count()} luồng\n"
        f"RAM: {psutil.virtual_memory().total/2**30:.1f} GB\nPython {platform.python_version()}, pandas {pd.__version__}\n")
try:
    import pyspark; info += f"PySpark {pyspark.__version__}\n"
except ImportError:
    sys.exit("Chưa cài pyspark: pip install pyspark==3.5.3")
jv = subprocess.run(["java", "-version"], capture_output=True, text=True)
info += "Java: " + (jv.stderr or jv.stdout).splitlines()[0] + "\n"
if not CHI_NHAN_BAN: (OUT / "may_ca_nhan_cau_hinh.txt").write_text(info, encoding="utf-8"); print(info)

rows = []
for label, qc_dir, n in cases:
    for mode in ["pandas", "spark"]:
        for r in range(1, REPEAT + 1):
            p = subprocess.run([sys.executable, str(BENCH), mode, str(n), str(qc_dir), str(TMP / "out")],
                               capture_output=True, text=True)
            lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
            if p.returncode != 0 or not lines:
                print(p.stdout[-2000:], p.stderr[-3000:]); sys.exit(f"Lỗi ở {label} / {mode}")
            d = json.loads(lines[-1]); d.update(quy_mo=label, lan=r)
            d["seconds_xu_ly"] = round(d["seconds_total"] - d["seconds_spark_startup"], 2)
            rows.append(d); print(label, mode, r, d["seconds_total"], "s", d["peak_ram_mb"], "MB")
            pd.DataFrame(rows).to_csv(OUT / f"may_ca_nhan_tat_ca_lan_chay{SUFFIX}.csv", index=False, encoding="utf-8-sig")

df = pd.DataFrame(rows)
summ = (df.groupby(["quy_mo", "mode"], sort=False)
          .agg(so_dong_vao=("rows_in", "first"), so_dong_ra=("rows_out", "first"),
               giay_tong=("seconds_total", "median"), giay_khoi_dong=("seconds_spark_startup", "median"),
               giay_xu_ly=("seconds_xu_ly", "median"), ram_mb=("peak_ram_mb", "median")).reset_index())
summ.to_csv(OUT / f"may_ca_nhan_tong_hop{SUFFIX}.csv", index=False, encoding="utf-8-sig")
print("\n", summ.to_string(index=False))
print("\nXong. Có thể xóa thư mục data/bench_tmp để giải phóng ~600 MB.")
