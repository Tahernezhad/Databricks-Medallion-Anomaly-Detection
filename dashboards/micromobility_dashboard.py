# Databricks notebook source
# MAGIC %pip install folium

# COMMAND ----------

# MAGIC %md
# MAGIC # Micromobility — Combined Dashboard
# MAGIC Fleet-safety KPIs & charts **plus** device-location maps, all in one notebook (pure Python).
# MAGIC
# MAGIC **Run All** to view. Re-run after a pipeline loop to refresh — it always reads the **live** gold tables,
# MAGIC so the numbers are never stale. Attach to **Serverless** compute (not the SQL Warehouse).

# COMMAND ----------

# ---- load gold tables ONCE (small -> pandas) -------------------------------
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import folium

CATALOG = "micromobility"
ride = spark.table(f"{CATALOG}.gold.ride_stats").toPandas()
dev  = spark.table(f"{CATALOG}.gold.device_analytics").toPandas()
ev   = spark.table(f"{CATALOG}.gold.eval_telemetry_labeled").toPandas()

# ride-level anomaly flag (for colouring the scatter)
ride_anom = (ev.groupby(["device_id", "ride_id"])["is_anomaly"]
               .max().reset_index().rename(columns={"is_anomaly": "has_anom"}))
ride = ride.merge(ride_anom, on=["device_id", "ride_id"], how="left")
ride["ride_class"] = ride["has_anom"].fillna(False).map({True: "anomalous", False: "normal"})
geo = ev.dropna(subset=["gps_lat", "gps_lon"])

# COMMAND ----------

# MAGIC %md ## 1 · Fleet KPIs

# COMMAND ----------

total_rides    = len(ride)
total_km       = round(ride["distance_m"].sum() / 1000, 1)
active_devices = ride["device_id"].nunique()
n_anom_rides   = int(ride["has_anom"].fillna(False).sum())
anom_pct       = round(100 * n_anom_rides / total_rides, 1) if total_rides else 0

kpi = go.Figure()
for i, (label, val, suf) in enumerate([
        ("Total rides", total_rides, ""), ("Total km", total_km, " km"),
        ("Active devices", active_devices, ""), ("% anomalous rides", anom_pct, " %")]):
    kpi.add_trace(go.Indicator(mode="number", value=val, number={"suffix": suf},
                  title={"text": label}, domain={"row": 0, "column": i}))
kpi.update_layout(grid={"rows": 1, "columns": 4}, height=200, title="Fleet Safety — KPIs")
kpi.show()

# COMMAND ----------

# MAGIC %md ## 2 · Fleet usage (all vehicles)

# COMMAND ----------

# fleet-wide totals & averages (not just anomalies)
total_hours     = round(ride["duration_s"].sum() / 3600, 1)
avg_ride_km     = round(ride["distance_m"].mean() / 1000, 2)
fleet_avg_speed = round(ride["avg_speed_kmh"].mean(), 1)
avg_batt_drop   = round(ride["batt_drop_v"].mean(), 2)
k2 = go.Figure()
for i, (label, val, suf) in enumerate([
        ("Total ride-time", total_hours, " h"), ("Avg ride distance", avg_ride_km, " km"),
        ("Fleet avg speed", fleet_avg_speed, " km/h"), ("Avg battery drop", avg_batt_drop, " V")]):
    k2.add_trace(go.Indicator(mode="number", value=val, number={"suffix": suf},
                 title={"text": label}, domain={"row": 0, "column": i}))
k2.update_layout(grid={"rows": 1, "columns": 4}, height=200, title="Fleet usage — totals & averages")
k2.show()

# COMMAND ----------

# per-vehicle summary roster — one sortable row per vehicle (click a header to sort)
roster = (dev[["device_id", "n_rides", "total_km", "avg_speed_kmh",
               "avg_batt_drop_v", "peak_batt_temp_c", "anomalous_rides", "anomaly_rate"]]
          .sort_values("anomaly_rate", ascending=False).reset_index(drop=True))
display(roster)

# COMMAND ----------

# how much each vehicle is used
px.bar(dev.sort_values("n_rides", ascending=False), x="device_id", y="n_rides",
       title="Number of rides per vehicle").show()

# COMMAND ----------

px.bar(dev.sort_values("total_km", ascending=False), x="device_id", y="total_km",
       title="Total distance per vehicle (km)").show()

# COMMAND ----------

# spread of ride speeds & distances across the whole fleet
px.histogram(ride, x="avg_speed_kmh", nbins=20,
             title="Distribution of average ride speed (km/h)").show()

# COMMAND ----------

ride["distance_km"] = ride["distance_m"] / 1000
px.histogram(ride, x="distance_km", nbins=20,
             title="Distribution of ride distance (km)").show()

# COMMAND ----------

# MAGIC %md ## 3 · Battery & asset health

# COMMAND ----------

# which vehicles drain the most battery per ride (maintenance watchlist)
px.bar(dev.sort_values("avg_batt_drop_v", ascending=False), x="device_id", y="avg_batt_drop_v",
       color="avg_batt_drop_v", color_continuous_scale="Blues",
       title="Avg battery voltage drop per ride, by vehicle").show()

# COMMAND ----------

# overheating watch
px.bar(dev.sort_values("peak_batt_temp_c", ascending=False), x="device_id", y="peak_batt_temp_c",
       color="peak_batt_temp_c", color_continuous_scale="OrRd",
       title="Peak battery temperature by vehicle (°C)").show()

# COMMAND ----------

# MAGIC %md ## 4 · Anomalies

# COMMAND ----------

by_type = (ev[ev["is_anomaly"]].groupby("anomaly_type").size()
           .reset_index(name="rows_flagged").sort_values("rows_flagged", ascending=False))
px.bar(by_type, x="anomaly_type", y="rows_flagged", color="anomaly_type",
       text="rows_flagged", title="Flagged rows by anomaly type").show()

# COMMAND ----------

px.bar(dev.sort_values("anomaly_rate", ascending=False),
       x="device_id", y="anomaly_rate", color="anomaly_rate",
       color_continuous_scale="Reds", title="Anomaly rate by device").show()

# COMMAND ----------

# MAGIC %md ## 5 · Ride behaviour & timing

# COMMAND ----------

px.scatter(ride, x="max_brake_ms2", y="max_lean_deg", color="ride_class",
           hover_data=["device_id", "ride_id"], size="max_vertical_ms2",
           color_discrete_map={"anomalous": "crimson", "normal": "steelblue"},
           title="Ride behaviour extremes (brake vs lean)").show()

# COMMAND ----------

ev["hr"] = pd.to_datetime(ev["event_time"]).dt.floor("h")
over_time = ev[ev["is_anomaly"]].groupby("hr").size().reset_index(name="anomaly_rows")
px.line(over_time, x="hr", y="anomaly_rows", markers=True,
        title="Anomaly rows over time").show()

# COMMAND ----------

# MAGIC %md ## 6 · Device location maps (folium — real interactive map)

# COMMAND ----------

PALETTE = ["red", "blue", "green", "purple", "orange", "darkred",
           "cadetblue", "darkgreen", "darkblue", "pink", "black", "gray"]

def map_html(df, color_col, title, popup_cols):
    cats = sorted(df[color_col].dropna().unique())
    cmap = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(cats)}
    center = [df["gps_lat"].mean(), df["gps_lon"].mean()]
    m = folium.Map(location=center, zoom_start=13, tiles="OpenStreetMap")
    for _, r in df.iterrows():
        popup = "<br>".join(f"{c}: {r[c]}" for c in popup_cols)
        col = cmap.get(r[color_col], "gray")
        folium.CircleMarker(location=[r["gps_lat"], r["gps_lon"]], radius=6,
                            color=col, fill=True, fill_color=col, fill_opacity=0.85,
                            popup=folium.Popup(popup, max_width=260)).add_to(m)
    legend = "".join(f'<span style="color:{c};font-size:18px">&#9679;</span>&nbsp;{k}&nbsp;&nbsp;'
                     for k, c in cmap.items())
    return (f"<h3 style='font-family:sans-serif'>{title}</h3>"
            f"<div style='font-family:sans-serif;margin-bottom:6px'>{legend}</div>"
            + m._repr_html_())

# COMMAND ----------

latest = geo.sort_values("event_time").groupby("device_id").tail(1)
displayHTML(map_html(latest, "device_id", "Latest position per device",
                     ["device_id", "event_time"]))

# COMMAND ----------

displayHTML(map_html(geo[geo["is_anomaly"]], "anomaly_type", "Anomaly hotspots",
                     ["device_id", "ride_id", "anomaly_type"]))

# COMMAND ----------

# MAGIC %md ## 7 · Fleet activity & efficiency

# COMMAND ----------

# fleet activity: how many rides start over time (usage pattern)
ride["ride_hour"] = pd.to_datetime(ride["ride_start"]).dt.floor("h")
activity = ride.groupby("ride_hour").size().reset_index(name="rides_started")
px.bar(activity, x="ride_hour", y="rides_started",
       title="Fleet activity — rides started over time").show()

# COMMAND ----------

# energy use vs distance — each point is a ride (higher battery drop for same
# distance = less efficient). Colour = vehicle.
px.scatter(ride, x="distance_km", y="batt_drop_v", color="device_id",
           hover_data=["ride_id", "avg_speed_kmh"],
           title="Energy use vs distance (battery drop vs ride distance)").show()

# COMMAND ----------

# which anomaly types each vehicle exhibits (safety profile per vehicle)
atv = (ev[ev["is_anomaly"]].groupby(["device_id", "anomaly_type"]).size()
       .reset_index(name="rows"))
px.bar(atv, x="device_id", y="rows", color="anomaly_type", barmode="stack",
       title="Anomaly types by vehicle").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8 · Anomaly detection — model vs truth (Isolation Forest)
# MAGIC The model's **guess** compared to the **true** labels. `is_anomaly` = truth,
# MAGIC `pred_anomaly` = the model's guess, `anomaly_score` = how unusual a row looks.

# COMMAND ----------

import numpy as np
pred = spark.table(f"{CATALOG}.gold.anomaly_pred_iforest").toPandas()
mets = spark.table(f"{CATALOG}.gold.iforest_metrics").toPandas().iloc[0]

# COMMAND ----------

# model scorecard
sc = go.Figure()
for i, (label, val) in enumerate([("ROC-AUC", mets["roc_auc"]), ("Precision", mets["precision"]),
                                  ("Recall", mets["recall"]), ("F1", mets["f1"])]):
    sc.add_trace(go.Indicator(mode="number", value=val, title={"text": label},
                 domain={"row": 0, "column": i}))
sc.update_layout(grid={"rows": 1, "columns": 4}, height=200, title="Isolation Forest — scorecard")
sc.show()

# COMMAND ----------

# confusion matrix: rows = truth, columns = model guess
cm = np.array([[int(mets["tn"]), int(mets["fp"])], [int(mets["fn"]), int(mets["tp"])]])
px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
          x=["guess: normal", "guess: anomaly"], y=["truth: normal", "truth: anomaly"],
          labels=dict(color="rows"),
          title="Confusion matrix — truth vs model guess").show()

# COMMAND ----------

# does the model separate normal from anomaly? (anomalies should score higher)
pred["truth"] = pred["is_anomaly"].map({True: "actual anomaly", False: "normal"})
px.histogram(pred, x="anomaly_score", color="truth", nbins=50, barmode="overlay",
             opacity=0.7,
             title="Anomaly score by true label (clear separation = the model works)").show()

# COMMAND ----------

# how much of EACH anomaly type the model caught (recall per type)
caught = (pred[pred["is_anomaly"]].groupby("anomaly_type")["pred_anomaly"].mean()
          .reset_index().rename(columns={"pred_anomaly": "fraction_caught"})
          .sort_values("fraction_caught", ascending=False))
px.bar(caught, x="anomaly_type", y="fraction_caught", color="fraction_caught",
       color_continuous_scale="Greens", range_y=[0, 1],
       title="Fraction of each anomaly type the model caught (recall by type)").show()
