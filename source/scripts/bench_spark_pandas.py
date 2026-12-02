"""So sánh pandas và PySpark cho bước tổng hợp ngày (lõi của Bước 4).
Cách chạy: python bench.py <pandas|spark> <số_năm> <thư_mục_ghcnh_qc> <thư_mục_ra>
"""
import sys, time, json, threading, os
from pathlib import Path
import psutil

mode, n_years, qc_dir, out_dir = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
files = sorted(qc_dir.glob("ghcnh_qc_*.parquet"))[-n_years:]          # n năm gần nhất
VARS = ["temperature", "dew_point_temperature", "relative_humidity", "wind_speed", "visibility", "sea_level_pressure"]
MIN_SLOTS = 6

# đo RAM đỉnh của cả cây tiến trình (gồm JVM của Spark)
peak = {"rss": 0}
stop = threading.Event()
def watch():
    me = psutil.Process()
    while not stop.is_set():
        try:
            procs = [me] + me.children(recursive=True)
            peak["rss"] = max(peak["rss"], sum(p.memory_info().rss for p in procs))
        except psutil.Error:
            pass
        time.sleep(0.05)
threading.Thread(target=watch, daemon=True).start()

t_start = time.time()
if mode == "pandas":
    import numpy as np, pandas as pd
    cols = ["STATION", "local_time"] + VARS + [f"flag_{v}" for v in VARS]
    parts = []
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        for v in VARS:
            d.loc[d[f"flag_{v}"] != "ok", v] = np.nan
        parts.append(d.drop(columns=[f"flag_{v}" for v in VARS]))
    df = pd.concat(parts, ignore_index=True); del parts
    df["STATION"] = df["STATION"].astype(str)
    t_ready = time.time()
    df["local_date"] = df["local_time"].dt.floor("D")
    df["slot"] = (df["local_time"].dt.hour // 3).astype("int8")
    keys = ["STATION", "local_date"]
    slot_mean = df.groupby(keys + ["slot"])[VARS].mean()
    g = slot_mean.groupby(level=keys)
    daily = g.mean().where(g.count() >= MIN_SLOTS)
    daily.columns = [f"{c}_mean" for c in VARS]
    daily["n_slots_temp"] = g["temperature"].count()
    ext = df.groupby(keys).agg(temp_max=("temperature", "max"), temp_min=("temperature", "min"),
                               wind_speed_max=("wind_speed", "max"), n_obs_temp=("temperature", "count"))
    daily = daily.join(ext).reset_index()
    out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out_dir / f"pandas_{n_years}.parquet", index=False)
    n_rows, n_in = len(daily), len(df)
    t_spark_start = 0.0
else:
    from pyspark.sql import SparkSession, functions as F
    t0 = time.time()
    spark = (SparkSession.builder.master("local[*]").appName("ghcnh_daily")
             .config("spark.driver.memory", "4g").config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "8").config("spark.sql.legacy.parquet.nanosAsLong", "true").config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t_spark_start = time.time() - t0
    df = spark.read.parquet(*[str(f) for f in files])
    for v in VARS:                                   # giá trị bị gắn cờ -> null
        df = df.withColumn(v, F.when(F.col(f"flag_{v}") == "ok", F.col(v)))
    # local_time lưu ở độ chính xác nano giây (pandas) -> đọc dạng số nguyên rồi đổi sang timestamp (phiên UTC)
    df = df.withColumn("local_time", F.timestamp_micros((F.col("local_time") / 1000).cast("long")))
    df = (df.select("STATION", "local_time", *VARS)
            .withColumn("local_date", F.to_date("local_time"))
            .withColumn("slot", (F.hour("local_time") / 3).cast("int")))
    t_ready = time.time()
    keys = ["STATION", "local_date"]
    slot = df.groupBy(*keys, "slot").agg(*[F.avg(v).alias(v) for v in VARS])
    day = slot.groupBy(*keys).agg(*[F.avg(v).alias(f"{v}_m") for v in VARS], *[F.count(v).alias(f"{v}_n") for v in VARS])
    for v in VARS:
        day = day.withColumn(f"{v}_mean", F.when(F.col(f"{v}_n") >= MIN_SLOTS, F.col(f"{v}_m")))
    day = day.withColumnRenamed("temperature_n", "n_slots_temp").select(*keys, *[f"{v}_mean" for v in VARS], "n_slots_temp")
    ext = df.groupBy(*keys).agg(F.max("temperature").alias("temp_max"), F.min("temperature").alias("temp_min"),
                                F.max("wind_speed").alias("wind_speed_max"), F.count("temperature").alias("n_obs_temp"))
    daily = day.join(ext, keys)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily.write.mode("overwrite").parquet(str(out_dir / f"spark_{n_years}"))
    n_rows = spark.read.parquet(str(out_dir / f"spark_{n_years}")).count()
    n_in = df.count()
    spark.stop()

elapsed = time.time() - t_start
stop.set(); time.sleep(0.1)
print(json.dumps({"mode": mode, "years": n_years, "rows_in": n_in, "rows_out": n_rows,
                  "seconds_total": round(elapsed, 2), "seconds_spark_startup": round(t_spark_start, 2),
                  "peak_ram_mb": round(peak["rss"] / 2**20), "cpu": os.cpu_count()}))
