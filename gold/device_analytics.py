# Databricks notebook source
# gold/device_analytics.py
"""
Gold job - fleet/device analytics + the labelled ML train/eval split.

METHOD
------
This is the ONLY place labels touch the data, and only at the row level for
EVALUATION - never as a model input. Three products:

  gold.device_analytics      per-device fleet health: usage, energy, battery
                             degradation trend, and observed anomaly rate.

  gold.train_telemetry_normal  rows from rides with ZERO labelled anomalies,
                             z-scored per channel. This is the autoencoder's
                             training manifold of "normal". Scaling stats are
                             learned here (gold.feature_scaler) and reused at eval.

  gold.eval_telemetry_labeled  ALL rows, z-scored with the SAME stats, tagged
                             is_anomaly / anomaly_type by joining the labels on
                             (device_id, ride_id, start_seq<=seq<=end_seq). Used
                             to score precision/recall of reconstruction error.

Sequence-tensor construction for the LSTM lives downstream of these tables.
"""
from functools import reduce
from pyspark.sql import functions as F

CATALOG = "micromobility"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.gold")

s = spark.table(f"{CATALOG}.silver.telemetry")
ride_stats = spark.table(f"{CATALOG}.gold.ride_stats")
labels = spark.table(f"{CATALOG}.bronze.anomaly_labels").withColumn(
    "device_id", F.regexp_replace(F.upper(F.trim("device_id")), "_", "-"))

# ---- label each telemetry row (range join on seq window) -------------------
lab = labels.select("device_id", "ride_id", "start_seq", "end_seq", "anomaly_type")
labeled = (s.join(lab,
                  (s.device_id == lab.device_id) & (s.ride_id == lab.ride_id) &
                  (s.seq >= lab.start_seq) & (s.seq <= lab.end_seq), "left")
            .drop(lab.device_id).drop(lab.ride_id)
            .withColumn("is_anomaly", F.col("anomaly_type").isNotNull()))

# ---- z-score scaler fit ONLY on normal rows (no leakage) -------------------
FEATS = ["speed_kmh", "accel_x_ms2", "accel_y_ms2", "accel_z_ms2",
         "lean_angle_deg", "throttle_pct", "brake_pct",
         "motor_current_a", "battery_voltage_v", "battery_temp_c"]

normal = labeled.filter(~F.col("is_anomaly"))
stats_row = normal.select(
    *[F.avg(c).alias(f"{c}__m") for c in FEATS],
    *[F.stddev_samp(c).alias(f"{c}__s") for c in FEATS]).first()
scaler = {c: (stats_row[f"{c}__m"], stats_row[f"{c}__s"] or 1.0) for c in FEATS}

spark.createDataFrame(
    [(c, float(m), float(sd)) for c, (m, sd) in scaler.items()],
    "feature string, mean double, std double") \
    .write.mode("overwrite").saveAsTable(f"{CATALOG}.gold.feature_scaler")

def zscore(df):
    return reduce(lambda d, c: d.withColumn(
        f"{c}_z", F.round((F.col(c) - F.lit(scaler[c][0])) / F.lit(scaler[c][1]), 4)),
        FEATS, df)

# train = normal only; eval = everything, same scaling
(zscore(normal).orderBy("device_id", "ride_id", "seq")
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.gold.train_telemetry_normal"))

(zscore(labeled).orderBy("device_id", "ride_id", "seq")
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.gold.eval_telemetry_labeled"))

# ---- device-level fleet analytics ------------------------------------------
ride_anom = (labeled.groupBy("device_id", "ride_id")
             .agg(F.max(F.col("is_anomaly").cast("int")).alias("ride_has_anomaly")))

device = (ride_stats.join(ride_anom, ["device_id", "ride_id"], "left")
    .groupBy("device_id").agg(
        F.count(F.lit(1)).alias("n_rides"),
        F.round(F.sum("distance_m") / 1000, 2).alias("total_km"),
        F.round(F.avg("avg_speed_kmh"), 2).alias("avg_speed_kmh"),
        F.round(F.avg("batt_drop_v"), 3).alias("avg_batt_drop_v"),
        F.round(F.max("max_batt_temp_c"), 1).alias("peak_batt_temp_c"),
        F.round(F.avg("max_brake_ms2"), 2).alias("avg_harshest_brake_ms2"),
        F.sum(F.coalesce("ride_has_anomaly", F.lit(0))).alias("anomalous_rides"),
        F.round(F.avg(F.coalesce("ride_has_anomaly", F.lit(0))), 3).alias("anomaly_rate"),
    ))
device.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.device_analytics")

print("train(normal) rows:", spark.table(f"{CATALOG}.gold.train_telemetry_normal").count())
print("eval(labeled) rows:", spark.table(f"{CATALOG}.gold.eval_telemetry_labeled").count())
print("anomaly rows in eval:",
      spark.table(f"{CATALOG}.gold.eval_telemetry_labeled").filter("is_anomaly").count())
