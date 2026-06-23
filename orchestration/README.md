# Continuous pipeline orchestration

Wires the medallion pipeline (`bronze/ → silver/ → gold/`) into a self-running
loop on Databricks Jobs. **Status: deployed to Databricks Free Edition, both jobs
created and currently PAUSED.**

```
Job A  (cron, every 2 min)                 Job B  (file-arrival trigger)
┌─────────────────────────────┐            ┌───────────────────────────────────────┐
│ feed_next_batch             │  drops a   │ bronze ─▶ silver ─▶ gold_ride_stats    │
│  queue/batch_NNNN.csv  ─────┼──file──────▶│                       └▶ gold_device_  │
│  → landing/raw/telemetry/   │  into      │                          analytics      │
└─────────────────────────────┘  landing   └───────────────────────────────────────┘
```

## Why a feeder, not a live generator
`generate_telemetry.py` produces one deterministic, physically-coherent dataset
with a **matching** `anomaly_labels.csv`. Regenerating per tick would emit
unrelated random rides and break the label join that `gold/device_analytics.py`
relies on. So we generate **once** and **replay** the pre-split batch files one at
a time. Bronze's Auto Loader ingests each new file incrementally and idempotently
(checkpointed), so there is no duplication.

## Files
| File | Role |
|------|------|
| `setup_pipeline.py` | One-time: creates the catalog + 4 schemas (`landing`, `bronze`, `silver`, `gold`) and the `landing` volumes (`raw`, `queue`, `checkpoints`, `schemas`). Does **not** generate data. |
| `feed_next_batch.py` | Job A body: moves the next queued batch into `landing/raw/telemetry`; exits `EMPTY` when the queue drains. |
| `jobs/data_generator_job.json` | Job A definition, a quartz **cron** `0 0/2 * * * ?` (every 2 min), serverless. |
| `jobs/processing_pipeline_job.json` | Job B definition, a **file-arrival** trigger, 4 dependent tasks, serverless. |

## Import path (handled)
The pipeline notebooks import siblings (`from bronze.load_raw_data import …`).
Each entry notebook has a small `sys.path` shim at the top that adds the
`micromobility/` folder to the path, so the imports resolve no matter where the
job runs. **No extra setup needed.**

## How it was deployed (Free Edition specifics)
Free Edition is **serverless-only**, which shaped a few choices:
- Job compute blocks are omitted → tasks run on serverless automatically.
- Minute-level *periodic* triggers are rejected → Job A uses a quartz **cron**.
- `file_arrival.wait_after_last_change_seconds` must be **> 60**.
- Serverless restricts local-disk/subprocess → data is generated **locally** and
  pushed to the Volumes with the CLI, rather than generated on the cluster.

Deploy sequence (already done; here for reference / rebuilds):
```bash
P="--profile fredtaher88@gmail.com"
# 1. create UC objects
databricks jobs submit --json '{"run_name":"setup","tasks":[{"task_key":"setup",
  "notebook_task":{"notebook_path":"/Workspace/Users/fredtaher88@gmail.com/HMI/micromobility/orchestration/setup_pipeline"}}]}' $P
# 2. generate locally + push data
python generate_telemetry.py --out-dir /tmp/mm_gen --minutes-per-file 30
databricks fs cp --recursive /tmp/mm_gen/batches dbfs:/Volumes/micromobility/landing/queue $P
databricks fs cp /tmp/mm_gen/anomaly_labels.csv dbfs:/Volumes/micromobility/landing/raw/labels/anomaly_labels.csv $P
# 3. create the two jobs
databricks jobs create --json @orchestration/jobs/data_generator_job.json $P
databricks jobs create --json @orchestration/jobs/processing_pipeline_job.json $P
databricks jobs create --json @orchestration/jobs/ml_job.json $P   # the ML job (Option B)
```

## Operating it
- **One manual loop:** run `Micromobility_Data_Feeder` (id 649469527169466), then
  `Micromobility_Processing_Pipeline` (id 535912338653197), then refresh a dashboard.
- **Automatic:** in *Workflows*, unpause both jobs. Re-pause when done so the 2-min
  cron doesn't keep using compute.
- **Reset / replay:** re-run `setup_pipeline`, then re-push the batch files.

## Notes
- **Cadence:** `--minutes-per-file` (data generation) sets how much *event-time*
  each batch covers; Job A's cron sets how often one batch is fed (2 min).
- **Labels** are overwritten each bronze run (reference data), which is expected.
- **Idempotency:** bronze is the only Auto Loader step; silver/gold use
  `overwrite`, so a re-run of Job B always yields consistent tables.
