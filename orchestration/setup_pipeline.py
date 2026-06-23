# Databricks notebook source
# orchestration/setup_pipeline.py
"""
One-time bootstrap for the continuous micromobility pipeline (serverless-safe).

WHAT THIS DOES
--------------
Creates the Unity Catalog objects the jobs expect:
  * catalog `micromobility`
  * schemas: landing, bronze, silver, gold  (just 4 - clean)
  * Volumes, all under the single `landing` schema:
        landing.raw         (telemetry + labels being processed)
        landing.queue       (batch files waiting their turn)
        landing.checkpoints (Auto Loader's bookmark - plumbing)
        landing.schemas     (Auto Loader's column-type record - plumbing)
  * the landing sub-directories Auto Loader / the feeder read & write.

DATA IS LOADED SEPARATELY (not here). Because serverless compute restricts
local-disk + subprocess, we DON'T run the generator on the cluster. Instead the
dataset is generated locally and pushed straight into the Volumes with the
Databricks CLI:

    python generate_telemetry.py --out-dir /tmp/mm_gen --minutes-per-file 30
    databricks fs cp --recursive /tmp/mm_gen/batches \
        dbfs:/Volumes/micromobility/landing/queue --profile <p>
    databricks fs cp /tmp/mm_gen/anomaly_labels.csv \
        dbfs:/Volumes/micromobility/landing/raw/labels/anomaly_labels.csv --profile <p>

Run this notebook ONCE (e.g. via `databricks jobs submit`) before the data push.
"""
CATALOG = "micromobility"

LANDING_TELE   = "/Volumes/micromobility/landing/raw/telemetry"
LANDING_LABELS = "/Volumes/micromobility/landing/raw/labels"
QUEUE_DIR      = "/Volumes/micromobility/landing/queue"
CHECKPOINT_VOL = "/Volumes/micromobility/landing/checkpoints/bronze_telemetry"
SCHEMA_VOL     = "/Volumes/micromobility/landing/schemas/bronze_telemetry"

# ---- catalog / schemas (only 4: landing + the three medallion tiers) -------
spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
for schema in ["landing", "bronze", "silver", "gold"]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.`{schema}`")

# ---- volumes: all the "files" live under the single `landing` schema -------
# raw = incoming, queue = waiting, checkpoints + schemas = Auto Loader plumbing
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.landing.raw")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.landing.queue")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.landing.checkpoints")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.landing.schemas")

# ---- landing sub-directories -----------------------------------------------
for p in [LANDING_TELE, LANDING_LABELS, QUEUE_DIR, CHECKPOINT_VOL, SCHEMA_VOL]:
    dbutils.fs.mkdirs(p)

print("Unity Catalog objects ready.")
print("Next: push the generated data into landing.queue / landing.raw via the CLI,")
print("then enable Job A (feeder) and Job B (file-arrival pipeline).")
