# Micromobility Project: for Databricks

This guide explains the whole project in easy words. You do **not** need to know
Databricks. It covers the data, the three data layers (Bronze, Silver, Gold)
with every table, the machine-learning part, and the dashboard.

---

## 1. What is this project?

We want to find **dangerous or strange e-scooter rides** from sensor data.

- Each scooter sends data many times (speed, lean, battery, location, and more).
- We build a **pipeline**. A pipeline takes raw, messy data and makes it clean
  and useful, step by step.
- Then we use **machine learning** to find rides that look unusual.

The project runs on **Databricks**.

---

## 2. Databricks words meanings

| Word | Easy meaning | Picture |
|------|--------------|---------|
| **Catalog** | The top box that holds all data | A big cabinet |
| **Schema** | A drawer inside the cabinet | A drawer named "Bronze" |
| **Table** | A sheet of rows and columns | One spreadsheet |
| **Volume** | A folder for files (like CSVs) | A folder of papers |
| **Notebook** | A file with code you can run | A recipe |
| **Job** | A robot that runs a notebook for you | An automatic timer |
| **Auto Loader** | A tool that reads only new files | A mail sorter |
| **Serverless** | Computer power that turns on when needed | A taxi you call |
| **Dashboard** | Charts that show the results | A report |

You mostly care about **tables** (the data) and **notebooks** (the code).

---

## 3. The data

The code, `generate_telemetry.py`, makes **fake but realistic** scooter
data. We use fake data because it lets us test our methods safely.

Each row of data is **one reading from one scooter at one moment**. It has:

- `event_time`: when the reading happened
- `device_id`: which scooter (e.g. DEV-001)
- `ride_id`: which trip
- `seq`: the order number of the reading in the trip (1, 2, 3, …)
- **Movement:** `speed_kmh`, `accel_x_ms2` (forward/back push),
  `accel_y_ms2` (side push), `accel_z_ms2` (up/down push), `lean_angle_deg`
- **Controls:** `throttle_pct` (gas pedal), `brake_pct`
- **Battery:** `motor_current_a`, `battery_voltage_v`, `battery_temp_c`
- **Location:** `gps_lat`, `gps_lon`

The program adds **two kinds of problems on purpose:**

1. **Real dangerous events** (called *anomalies*): hard braking, fast
   acceleration, swerving, battery drop, and impact (a hit). These are saved in
   a **separate labels file**, not in the sensor data.
2. **Messy data** (not dangerous, just dirty): missing values, repeated rows,
   wrong order, broken values like "ERR", untidy IDs, and one wrong unit.

**Why keep them apart?** "Dirty data" is a cleaning problem (Silver fixes it).
"Dangerous riding" is what the model must find. We keep the labels separate so
the model cannot cheat by looking at the answers.

---

## 4. The three layers: Bronze → Silver → Gold

The data moves through three steps. It gets better at each step.

```
raw files → BRONZE (copy) → SILVER (clean) → GOLD (ready to use)
```

- **Bronze** = save the raw data as it is. Change nothing.
- **Silver** = clean it. Fix the messy data.
- **Gold** = make useful tables for charts and the model.

We use three steps so that, if something looks wrong, it is easy to find where
the problem started.

---

### 4.1 Bronze schema (raw copy)

**`bronze.telemetry`**: the raw sensor data, exactly as it arrived.
- It has all the sensor columns from Section 3.
- The three "easy to break" columns (`speed_kmh`, `throttle_pct`,
  `battery_voltage_v`) are kept as **text** here, so a broken value like "ERR"
  cannot stop the loading.
- Extra "where did this come from" columns: `_source_file` (the file name),
  `_ingest_ts` (when Bronze saved it), `_bronze_id` (a unique row id),
  `_rescued_data` (anything that did not fit).

**`bronze.anomaly_labels`**: the answer key (the real dangerous events).
- `device_id`, `ride_id`: which scooter and trip
- `start_seq`, `end_seq`: the first and last reading number of the event
- `start_time`, `end_time`: the times
- `anomaly_type`: the kind of event (harsh_brake, swerve, etc.)

---

### 4.2 Silver schema (clean data)

**`silver.telemetry`**: the cleaned sensor data. Silver does these steps:
1. Turn broken text ("ERR", "-999", "NaN") into proper numbers (or empty).
2. Make device names tidy (so "dev_001" and "DEV-001" become one).
3. Remove exact repeated rows.
4. Move impossible rows to a side table (do not delete them).
5. Fix the wrong unit: some trips saved speed in the wrong unit; a check using
   GPS distance corrects them.
6. Fill small gaps using nearby readings (only inside the same trip).
- New helper columns: `speed_unit_corrected` (True if we fixed the unit),
  and `*_imputed` columns (True if we filled a missing value, e.g.
  `gps_lat_imputed`).

**`silver.telemetry_quarantine`**: the "sick bay". Rows that are impossible
(for example, a missing time or an out-of-range value) are kept here, not
deleted. It has the same columns plus `_quarantine_ts` (when it was set aside).

**`silver.dq_summary`**: a small quality report. One row that counts the total
`rows` and the number of empty values in each column (the `nulls__...` columns).

---

### 4.3 Gold schema (ready to use)

**`gold.ride_stats`**: one row **per trip**. A short summary of each ride.
- Time and size: `ride_start`, `ride_end`, `duration_s`, `n_samples`, `distance_m`
- Speed: `avg_speed_kmh`, `max_speed_kmh`
- Strong moves: `max_accel_ms2`, `max_brake_ms2` (hardest brake),
  `max_lateral_ms2` (sharp turn), `max_lean_deg`, `max_vertical_ms2` (big jolt)
- Use: `avg_throttle_pct`, `avg_motor_current_a`
- Battery: `batt_start_v`, `batt_end_v`, `batt_drop_v` (how much battery was
  used), `max_batt_temp_c`

**`gold.ride_window_features`**: one row **per 10-second window** of a trip.
This is the table the model can learn from.
- `win_id` (window number), `win_start`, `n` (readings in the window)
- For **each sensor** there are four numbers: `_mean` (average), `_std`
  (how much it changes), `_min` (lowest), `_max` (highest).

**`gold.device_analytics`**: one row **per scooter**. Fleet health.
- `n_rides`, `total_km`, `avg_speed_kmh`
- Battery: `avg_batt_drop_v`, `peak_batt_temp_c`
- Safety: `avg_harshest_brake_ms2`, `anomalous_rides`, `anomaly_rate`

**`gold.train_telemetry_normal`**: only the **normal** rides (no dangerous
events). This is what the model learns from. It has the sensor columns plus
**`*_z` columns**. A `_z` value is a "z-score": it shows how far a value is from
normal, in equal steps. Models like these tidy numbers.

**`gold.eval_telemetry_labeled`**: **all** rides, with a tag on each row:
`is_anomaly` (True/False) and `anomaly_type`. It also has the `*_z` columns.
We use this table to **test** the model. The tags are used only for testing,
never for training.

**`gold.feature_scaler`**: the numbers used to make the `_z` columns
(`feature`, `mean`, `std`). We learn these from normal data only, so the answers
do not leak into the model.

**`gold.anomaly_pred_iforest`**: the model's results (see Section 6).
- `anomaly_score` (how strange the row looks), `pred_anomaly` (the model's
  guess: 1 = anomaly), next to the truth `is_anomaly` / `anomaly_type`.

**`gold.iforest_metrics`**: the model's "report card": one row with scores like
`roc_auc`, `precision`, `recall`, `f1`, and counts `tp`, `fp`, `fn`, `tn`.

---

## 5. How it runs (the jobs)

Two robots (Jobs) keep the pipeline running:

- **Job A, the "Data Feeder"**: every 2 minutes it drops one new file into the
  inbox folder. This acts like new scooter data arriving.
- **Job B, the "Processing Pipeline"**: when a new file lands, it runs
  Bronze → Silver → Gold, in order.

So: a file arrives → it gets cleaned → the Gold tables grow → the dashboard can
show new numbers. Both jobs are **paused** by default, so they do not use
computer power when you do not need them.

---

## 6. The machine-learning part (finding anomalies)

**Goal:** find unusual rides **without** being told the answers. This is called
**unsupervised anomaly detection**.

**Method we use: Isolation Forest.** Code: `micromobility/ml/isolation_forest_baseline.py`.

Simple idea: the model learns what **normal** looks like. Then anything that is
easy to "cut off" from the rest is marked as strange.

Steps:
1. **Train** the model on normal rides only (`gold.train_telemetry_normal`). It
   never sees the answers.
2. **Score** every row in `gold.eval_telemetry_labeled`. A higher score means
   "more unusual".
3. **Check** the scores against the real labels. Did it find the real events?
4. **Save** the results to `gold.anomaly_pred_iforest` and the report card to
   `gold.iforest_metrics`.

**Results (first run):**
- `ROC-AUC = 0.86`. This is the main score. It means the model is good at
  putting real anomalies above normal rows. (1.0 is perfect, 0.5 is random.)
- `Precision ≈ 0.48`, `Recall ≈ 0.48`. At a chosen line, it finds about half
  the anomaly rows, and about half of its alarms are correct.
- This is a **good baseline** for a model that was never told the answers.

**Two honest notes:**
- We also tried a deeper model (an **LSTM autoencoder**). The free Databricks
  compute could not install the deep-learning library, so we stopped there. The
  Isolation Forest result is enough to show the idea works.
- **The model is not yet connected** to the Jobs or the dashboard. It is a
  separate notebook we run by hand. The pipeline jobs make only Bronze, Silver,
  and Gold. The dashboard shows the **true** labels, not the model's guesses.
  We can connect them later if needed.

---

## 7. The dashboard

There is **one** dashboard: a Python notebook called
`micromobility/dashboards/micromobility_dashboard`.

- It reads the Gold tables and draws charts with `plotly` and `folium`.
- To open it: go to the notebook, attach **Serverless** power (not the SQL
  Warehouse), and click **Run All**.

It has these parts:
1. **Fleet KPIs**, big numbers: rides, km, scooters, % unusual rides.
2. **Fleet usage**, a table of each scooter, plus rides and distance per
   scooter, and charts of speed and distance.
3. **Battery & health**, battery drop and heat per scooter (for maintenance).
4. **Anomalies**, types of dangerous events, and which scooter has more.
5. **Ride behaviour & timing**, hard braking vs leaning, and events over time.
6. **Maps**, a real map (folium) with scooter locations and event spots.
7. **Activity & efficiency**, rides over time, energy use, and event type per
   scooter.

The numbers are always **live** because it reads the Gold tables each time you
run it.

---

## 8. Quick map of everything

```
generate_telemetry.py  →  makes fake scooter data + a labels file
        │
        ▼  (files arrive every 2 min via Job A)
BRONZE   bronze.telemetry, bronze.anomaly_labels      (raw copy)
        │
        ▼  (Job B)
SILVER   silver.telemetry, silver.telemetry_quarantine, silver.dq_summary   (clean)
        │
        ▼
GOLD     ride_stats, ride_window_features, device_analytics,
         train_telemetry_normal, eval_telemetry_labeled, feature_scaler   (ready)
        │
        ├──►  Dashboard (one Python notebook)  →  charts & maps
        └──►  ML: Isolation Forest  →  anomaly_pred_iforest, iforest_metrics
```

That is the whole project: messy files come in, three layers clean and shape
them, a dashboard shows the story, and a model looks for unusual rides.
