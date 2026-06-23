# Databricks notebook source
# orchestration/feed_next_batch.py
"""
Job A body - the "data arrival" tick of the continuous loop.

Moves exactly ONE staged batch file from the queue Volume into the telemetry
landing Volume that Job B watches. Bronze's Auto Loader then ingests just that
new file (idempotent, checkpoint-tracked), so dripping one file per run gives a
realistic streaming-arrival cadence WITHOUT regenerating data or duplicating it.

Why a feeder instead of live generation?
    The generator builds one deterministic, physically-coherent dataset with a
    matching labels file. Re-running it per tick would emit unrelated random
    rides and break the train/eval label join. Replaying pre-built batches keeps
    the science intact while still exercising the pipeline continuously.

Schedule this every MINUTES_PER_FILE minutes (default 2). When the queue is
empty it exits cleanly; re-run setup_pipeline.py to refill it.
"""
import os

QUEUE_DIR    = "/Volumes/micromobility/landing/queue"
LANDING_TELE = "/Volumes/micromobility/landing/raw/telemetry"

# next queued batch (lexically sorted == chronological: batch_0001, 0002, ...)
queued = sorted([f for f in dbutils.fs.ls(QUEUE_DIR) if f.name.endswith(".csv")],
                key=lambda f: f.name)

if not queued:
    print("queue empty - nothing to feed. Re-run setup_pipeline.py to refill.")
    dbutils.notebook.exit("EMPTY")

nxt = queued[0]

# Land it under a unique, monotonic name so Auto Loader always sees a new file
# even if two batches share a window. ingest order is preserved by the prefix.
from datetime import datetime
stamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
dest_name = f"{stamp}__{nxt.name}"
dest = f"{LANDING_TELE}/{dest_name}"

dbutils.fs.cp(nxt.path, dest)
dbutils.fs.rm(nxt.path)        # remove from queue so it is fed exactly once

remaining = len(queued) - 1
print(f"fed {nxt.name} -> {dest}")
print(f"queue remaining: {remaining}")
dbutils.notebook.exit(f"FED {dest_name} | remaining {remaining}")
