# Databricks module: bronze/load_raw_data.py
"""
Bronze reader helpers (importable module, no notebook magic).

METHOD
------
Bronze's only jobs are (1) ingest raw files exactly as they arrive and (2) attach
provenance. We do NOT clean, type-cast risky columns, dedupe, or reorder here -
that is Silver's contract. Concretely:

  * The three columns that the generator corrupts with string sentinels
    ("ERR" / "-999" / "NaN") - speed_kmh, battery_voltage_v, throttle_pct -
    are read as STRING so ingestion never fails and no value is silently lost.
  * Timestamps are kept as STRING too; parsing/validation is a Silver concern.
  * Auto Loader (cloudFiles) is used so the same code handles both the single
    bulk CSV and the incremental per-window batch files produced by
    `generate_telemetry.py --minutes-per-file N`. `rescuedDataColumn` captures
    anything that doesn't fit the schema instead of dropping it.

Import from a job notebook (Databricks Repos) with:
    from bronze.load_raw_data import telemetry_schema, read_telemetry, read_labels
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType)

# --- raw telemetry schema: dirty columns stay STRING, clean numerics typed ---
telemetry_schema = StructType([
    StructField("event_time",        StringType(),  True),   # parse in silver
    StructField("ingest_time",       StringType(),  True),
    StructField("device_id",         StringType(),  True),   # dirty casing/ws
    StructField("ride_id",           StringType(),  True),
    StructField("seq",               IntegerType(), True),
    StructField("speed_kmh",         StringType(),  True),   # sentinel-corrupt
    StructField("accel_x_ms2",       DoubleType(),  True),
    StructField("accel_y_ms2",       DoubleType(),  True),
    StructField("accel_z_ms2",       DoubleType(),  True),
    StructField("lean_angle_deg",    DoubleType(),  True),
    StructField("throttle_pct",      StringType(),  True),   # sentinel-corrupt
    StructField("brake_pct",         DoubleType(),  True),
    StructField("motor_current_a",   DoubleType(),  True),
    StructField("battery_voltage_v", StringType(),  True),   # sentinel-corrupt
    StructField("battery_temp_c",    DoubleType(),  True),
    StructField("gps_lat",           DoubleType(),  True),
    StructField("gps_lon",           DoubleType(),  True),
])

labels_schema = StructType([
    StructField("device_id",    StringType(),  True),
    StructField("ride_id",      StringType(),  True),
    StructField("start_seq",    IntegerType(), True),
    StructField("end_seq",      IntegerType(), True),
    StructField("start_time",   StringType(),  True),
    StructField("end_time",     StringType(),  True),
    StructField("anomaly_type", StringType(),  True),
])


def read_telemetry(spark: SparkSession, landing_path: str, schema_location: str,
                   streaming: bool = True) -> DataFrame:
    """Auto Loader read of raw telemetry CSV(s) from a landing volume."""
    common = {
        "header": "true",
        "rescuedDataColumn": "_rescued_data",
    }
    if streaming:
        return (spark.readStream.format("cloudFiles")
                .option("cloudFiles.format", "csv")
                .option("cloudFiles.schemaLocation", schema_location)
                .options(**common)
                .schema(telemetry_schema)
                .load(landing_path))
    # batch fallback (e.g. one-off backfill of the single bulk CSV)
    return (spark.read.format("csv").options(**common)
            .schema(telemetry_schema).load(landing_path))


def read_labels(spark: SparkSession, labels_path: str) -> DataFrame:
    """Anomaly labels are reference/ground-truth - small, read as a batch."""
    return (spark.read.format("csv").option("header", "true")
            .schema(labels_schema).load(labels_path))
