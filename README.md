# DRIVE35 Micromobility: Anomaly-Detection Data Pipeline

An end-to-end **Bronze → Silver → Gold** data pipeline on **Databricks** that turns
raw e-scooter sensor telemetry into clean, ML-ready tables, then detects unusual
(risky) rides with unsupervised machine learning. Built as an example for the **DRIVE35** project
at the University of Derby.

> 📖 New to the project or to Databricks? Read **[`WALKTHROUGH.md`](WALKTHROUGH.md)**,
> a full guide to every table, the methods, and the dashboard.

---

## What it does

```
generate_telemetry.py            → synthetic but realistic scooter data + a labels file
        │  (files arrive every 2 min)
        ▼
BRONZE   raw copy (Auto Loader, provenance only)
        ▼
SILVER   clean & repair (fix corrupt values, dedupe, unit-bug fix, impute, quarantine)
        ▼
GOLD     analytics + ML feature tables (ride stats, windows, device health,
        │   train/eval split with no label leakage)
        ├──► Dashboard  (one Python notebook: KPIs, battery, anomalies, maps, model-vs-truth)
        └──► ML  (Isolation Forest, unsupervised anomaly detection)
```

A two-job loop runs it continuously, and a third job runs the model after Gold is built.

## Highlights
- **Medallion architecture** with clear separation of concerns (data vs. modeling).
- **Auto Loader** incremental, idempotent ingestion.
- Careful **data quality**: corrupt sentinels, duplicates, a unit bug, and missing
  values are all handled, and impossible rows are *quarantined*, never deleted.
- **No label leakage**: the feature scaler is fit on normal data only; labels are
  used for *evaluation only*.
- **Unsupervised anomaly detection** (Isolation Forest), validated against
  held-out labels, scoring **ROC-AUC ≈ 0.87**.
- A single live **Python dashboard** (plotly + folium), including a
  *model-vs-truth* view.

## Repository layout
```
micromobility/                  (this repository)
├── README.md
├── WALKTHROUGH.md              # full guide
├── generate_telemetry.py       # makes the synthetic dataset + labels
├── requirements.txt
├── bronze/                     # raw ingestion (Auto Loader + provenance)
├── silver/                     # cleaning, repair, quarantine, imputation
├── gold/                       # ride stats, window features, device analytics, train/eval
├── ml/                         # isolation_forest_baseline.py (anomaly detection)
├── dashboards/                 # micromobility_dashboard.py (one combined dashboard)
├── orchestration/              # setup, feeder, and Job definitions (JSON)
│   ├── README.md               #   how the continuous loop is wired up
│   └── jobs/                   #   data_generator / processing_pipeline / ml job JSON
└── presentation/               # slides + briefing pack
```

## Tech stack
Databricks (Unity Catalog, Auto Loader, Jobs, serverless), PySpark, pandas, scikit-learn, plotly, folium

## Quick start

**1. Generate the data (locally):**
```bash
pip install -r requirements.txt
python generate_telemetry.py --out-dir . --minutes-per-file 30
```

**2. Deploy on Databricks:** see **[`orchestration/README.md`](orchestration/README.md)**
for the full deploy steps (create Unity Catalog objects, push the data, create the jobs).
In short: run `setup_pipeline`, push the batch files to the landing volume, then
create the three jobs from `orchestration/jobs/*.json`.

**3. View results:** open `dashboards/micromobility_dashboard` on Databricks,
attach **Serverless** compute, and **Run All**.

## A note on the data
The telemetry is **synthetic on purpose**. Real "dangerous" events (harsh braking,
swerves, impacts, etc.) are injected and saved to a **separate labels file**. This
gives a ground-truth "answer key" to *measure* the anomaly detector. The model
itself is **unsupervised** and never trains on the labels. On real-world data
(which has no labels), you would run the already-validated model and act on its
predictions.

## Status
Working end-to-end on Databricks Free Edition: pipeline + continuous loop +
dashboard + Isolation Forest baseline. A deeper LSTM autoencoder was prototyped
but not used (the free serverless tier could not install the deep-learning library).
