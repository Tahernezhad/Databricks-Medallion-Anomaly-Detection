# Databricks notebook source
# gold/aggregate_ride_stats.py
"""
Gold job - ride-level KPIs + windowed ML features from Silver.

METHOD
------
Two consumers, two products, both label-free:

  gold.ride_stats          one row per ride: physical summary used for BI and
                           classical ride-level models (distance, speed, energy,
                           battery drop, behaviour extremes).

  gold.ride_window_features fixed 10-sample (~10s) tumbling windows per ride with
                           aggregated channel stats - the tabular feature matrix
                           that feeds scaling + the sequence builder for the LSTM
                           autoencoder. No labels: the model learns "normal".
"""
from pyspark.sql import Window
from pyspark.sql import functions as F

CATALOG = "micromobility"
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.gold")
s = spark.table(f"{CATALOG}.silver.telemetry")

# ---- per-step distance (haversine, metres) for distance/energy KPIs --------
w = Window.partitionBy("device_id", "ride_id").orderBy("seq")
R = F.lit(6371000.0)
dlat = F.radians(F.col("gps_lat") - F.lag("gps_lat").over(w))
dlon = F.radians(F.col("gps_lon") - F.lag("gps_lon").over(w))
a = (F.sin(dlat / 2) ** 2
     + F.cos(F.radians(F.lag("gps_lat").over(w))) * F.cos(F.radians(F.col("gps_lat")))
     * F.sin(dlon / 2) ** 2)
step = s.withColumn("step_m", F.coalesce(2 * R * F.asin(F.sqrt(a)), F.lit(0.0)))

# ---- gold.ride_stats -------------------------------------------------------
ride_stats = (step.groupBy("device_id", "ride_id").agg(
    F.min("event_time").alias("ride_start"),
    F.max("event_time").alias("ride_end"),
    F.count(F.lit(1)).alias("n_samples"),
    (F.unix_timestamp(F.max("event_time")) -
     F.unix_timestamp(F.min("event_time"))).alias("duration_s"),
    F.round(F.sum("step_m"), 1).alias("distance_m"),
    F.round(F.avg("speed_kmh"), 2).alias("avg_speed_kmh"),
    F.round(F.max("speed_kmh"), 2).alias("max_speed_kmh"),
    F.round(F.max("accel_x_ms2"), 2).alias("max_accel_ms2"),
    F.round(F.min("accel_x_ms2"), 2).alias("max_brake_ms2"),     # most negative
    F.round(F.max(F.abs(F.col("accel_y_ms2"))), 2).alias("max_lateral_ms2"),
    F.round(F.max(F.abs(F.col("lean_angle_deg"))), 2).alias("max_lean_deg"),
    F.round(F.max("accel_z_ms2"), 2).alias("max_vertical_ms2"),  # impact proxy
    F.round(F.avg("throttle_pct"), 1).alias("avg_throttle_pct"),
    F.round(F.avg("motor_current_a"), 2).alias("avg_motor_current_a"),
    F.round(F.first("battery_voltage_v"), 2).alias("batt_start_v"),
    F.round(F.last("battery_voltage_v"), 2).alias("batt_end_v"),
    F.round(F.max("battery_temp_c"), 2).alias("max_batt_temp_c"),
).withColumn("batt_drop_v", F.round(F.col("batt_start_v") - F.col("batt_end_v"), 2)))

ride_stats.write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{CATALOG}.gold.ride_stats")

# ---- gold.ride_window_features (model-ready tabular windows) ----------------
WIN = 10
FEATS = ["speed_kmh", "accel_x_ms2", "accel_y_ms2", "accel_z_ms2",
         "lean_angle_deg", "throttle_pct", "brake_pct",
         "motor_current_a", "battery_voltage_v"]
windowed = s.withColumn("win_id", (F.col("seq") / F.lit(WIN)).cast("int"))
aggs = []
for c in FEATS:
    aggs += [F.round(F.avg(c), 4).alias(f"{c}_mean"),
             F.round(F.stddev_samp(c), 4).alias(f"{c}_std"),
             F.round(F.min(c), 4).alias(f"{c}_min"),
             F.round(F.max(c), 4).alias(f"{c}_max")]
(windowed.groupBy("device_id", "ride_id", "win_id")
    .agg(F.min("event_time").alias("win_start"), F.count(F.lit(1)).alias("n"), *aggs)
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.gold.ride_window_features"))

print("gold.ride_stats rides:", ride_stats.count())
