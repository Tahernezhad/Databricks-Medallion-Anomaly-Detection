# Databricks notebook source
# bronze/process_telemetry_bronze.py
"""
Bronze job - land raw telemetry + labels into Delta with full fidelity.

METHOD
------
Append-only. Add provenance (_source_file, _ingest_ts, _bronze_id) and nothing
else. Duplicates, out-of-order rows and sentinel strings are preserved on
purpose so the raw layer is a faithful, replayable record of what arrived.
"""
# --- ensure micromobility/ is importable so `from bronze...` resolves --------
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

from bronze.load_raw_data import read_labels, read_telemetry
from pyspark.sql import functions as F

# ---- config (use job widgets / Unity Catalog in production) ----------------
CATALOG = "micromobility"
LANDING_TELEMETRY = "/Volumes/micromobility/landing/raw/telemetry/"
LANDING_LABELS    = "/Volumes/micromobility/landing/raw/labels/anomaly_labels.csv"
CHECKPOINT        = "/Volumes/micromobility/landing/checkpoints/bronze_telemetry"
SCHEMA_LOC        = "/Volumes/micromobility/landing/schemas/bronze_telemetry"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA  IF NOT EXISTS {CATALOG}.bronze")


def add_provenance(df):
    return (df
            .withColumn("_source_file", F.col("_metadata.file_path"))
            .withColumn("_ingest_ts", F.current_timestamp())
            .withColumn("_bronze_id",
                        F.sha2(F.concat_ws("|",
                            F.col("_metadata.file_path"),
                            F.col("device_id"), F.col("ride_id"),
                            F.col("seq").cast("string"),
                            F.col("event_time")), 256)))


# ---- telemetry: streaming ingest, append-only ------------------------------
bronze = add_provenance(read_telemetry(spark, LANDING_TELEMETRY, SCHEMA_LOC,
                                       streaming=True))

(bronze.writeStream
    .option("checkpointLocation", CHECKPOINT)
    .option("mergeSchema", "true")
    .trigger(availableNow=True)          # batch-style drain; swap for real-time
    .toTable(f"{CATALOG}.bronze.telemetry"))

# ---- labels: small ground-truth table, overwrite -------------------------
(read_labels(spark, LANDING_LABELS)
    .withColumn("_ingest_ts", F.current_timestamp())
    .write.mode("overwrite").saveAsTable(f"{CATALOG}.bronze.anomaly_labels"))

print("bronze.telemetry rows:",
      spark.table(f"{CATALOG}.bronze.telemetry").count())
