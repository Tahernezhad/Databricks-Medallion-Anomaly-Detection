# Databricks notebook source
# silver/clean_telemetry_silver.py
"""
Silver job - conform, repair and deduplicate Bronze telemetry.

METHOD (in order)
-----------------
1. parse_and_type        - sentinel strings -> clean doubles, timestamps parsed.
2. standardise device_id - trim, upper-case, "_"->"-" so " dev-001 ", "DEV_001"
                           and "DEV-001" collapse to one canonical id.
3. de-duplicate          - drop the ~1% exact duplicate rows on the natural key
                           (device_id, ride_id, seq, event_time).
4. quarantine            - route impossible rows aside (validate_data rules).
5. fix the UNIT bug      - rides whose recorded speed is ~1/3.6 of the speed
                           implied by consecutive GPS fixes are in m/s; multiply
                           those rides' speed_kmh by 3.6. A physical cross-check,
                           not a magic constant per ride.
6. impute gaps           - time-ordered forward+backward fill WITHIN a ride for
                           the continuous channels (gps, battery_temp, lean,
                           motor_current). Per-ride so we never bleed across rides.
7. write silver.telemetry, ordered logically by (device_id, ride_id, seq),
   Z-ORDERed for the windowed reads Gold will do. No labels here.
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

# --- ensure micromobility/ is importable so `from silver...` resolves --------
# Works both locally (python file -> __file__) and as a Databricks notebook
# task (no __file__ -> derive from the notebook's workspace path).
import os, sys
try:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    _nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    _ROOT = os.path.dirname(os.path.dirname("/Workspace" + _nb))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from silver.validate_data import dq_summary, parse_and_type, split_quarantine

CATALOG = "micromobility"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.silver")

raw = spark.table(f"{CATALOG}.bronze.telemetry")

# 1. type + parse
df = parse_and_type(raw)

# 2. canonical device_id
df = df.withColumn(
    "device_id",
    F.regexp_replace(F.upper(F.trim(F.col("device_id"))), "_", "-"))

# 3. exact-duplicate removal on natural key
df = df.dropDuplicates(["device_id", "ride_id", "seq", "event_time"])

# 4. quarantine impossible rows (kept in a side table, not dropped)
df, quarantine = split_quarantine(df)
(quarantine.write.mode("overwrite")
    .saveAsTable(f"{CATALOG}.silver.telemetry_quarantine"))

# -------- 5. unit-bug repair via GPS cross-check ----------------------------
ride_w = Window.partitionBy("device_id", "ride_id").orderBy("seq")

geo = (df
       .withColumn("plat", F.lag("gps_lat").over(ride_w))
       .withColumn("plon", F.lag("gps_lon").over(ride_w)))
# haversine -> metres; 1 Hz so dt = 1s, gps speed km/h = metres * 3.6
R = F.lit(6371000.0)
dlat = F.radians(F.col("gps_lat") - F.col("plat"))
dlon = F.radians(F.col("gps_lon") - F.col("plon"))
a = (F.sin(dlat / 2) ** 2
     + F.cos(F.radians(F.col("plat"))) * F.cos(F.radians(F.col("gps_lat")))
     * F.sin(dlon / 2) ** 2)
geo = geo.withColumn("gps_speed_kmh",
                     2 * R * F.asin(F.sqrt(a)) * F.lit(3.6))

ride_ratio = (geo
    .filter(F.col("gps_speed_kmh") > 1.0)          # ignore standing still
    .groupBy("device_id", "ride_id")
    .agg((F.expr("percentile_approx(speed_kmh, 0.5)")
          / F.expr("percentile_approx(gps_speed_kmh, 0.5)")).alias("ratio")))

# ratio near 1/3.6 (=0.278) => speed stored in m/s for that ride
unit_bug = (ride_ratio.filter(F.col("ratio") < 0.45)
            .select("device_id", "ride_id")
            .withColumn("is_unit_bug", F.lit(True)))

df = (df.join(unit_bug, ["device_id", "ride_id"], "left")
        .withColumn("speed_kmh",
                    F.when(F.col("is_unit_bug"), F.col("speed_kmh") * 3.6)
                     .otherwise(F.col("speed_kmh")))
        .withColumn("speed_unit_corrected", F.coalesce(F.col("is_unit_bug"), F.lit(False)))
        .drop("is_unit_bug"))

# -------- 6. impute missing values: per-ride ordered ffill then bfill -------
IMPUTE_COLS = ["gps_lat", "gps_lon", "battery_temp_c",
               "lean_angle_deg", "motor_current_a"]
fwd = ride_w.rowsBetween(Window.unboundedPreceding, 0)
bwd = ride_w.rowsBetween(0, Window.unboundedFollowing)
for c in IMPUTE_COLS:
    df = df.withColumn(c, F.coalesce(
        F.col(c),
        F.last(c, ignorenulls=True).over(fwd),
        F.first(c, ignorenulls=True).over(bwd)))
    df = df.withColumn(f"{c}_imputed", F.col(c).isNotNull() & F.lit(True))

# 7. write
(df.orderBy("device_id", "ride_id", "seq")
   .write.mode("overwrite").option("overwriteSchema", "true")
   .saveAsTable(f"{CATALOG}.silver.telemetry"))
try:
    spark.sql(f"OPTIMIZE {CATALOG}.silver.telemetry "
              f"ZORDER BY (device_id, ride_id, seq)")
except Exception as e:
    print("optimize skipped:", e)

dq_summary(df).write.mode("overwrite").saveAsTable(f"{CATALOG}.silver.dq_summary")
print("silver.telemetry rows:", spark.table(f"{CATALOG}.silver.telemetry").count())
print("unit-bug rides corrected:", unit_bug.count())
