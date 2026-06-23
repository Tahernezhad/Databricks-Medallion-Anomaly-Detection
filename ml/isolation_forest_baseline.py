# Databricks notebook source
# micromobility/ml/isolation_forest_baseline.py
"""
Isolation Forest — unsupervised anomaly-detection BASELINE.

METHOD
------
1. Train an Isolation Forest on the 'normal' manifold ONLY
   (gold.train_telemetry_normal — rides with zero labelled anomalies),
   using the z-scored channel features. The model never sees the labels.
2. Score every row of gold.eval_telemetry_labeled with an anomaly score
   (higher = more anomalous).
3. Evaluate against the held-out labels (used for SCORING only):
   threshold-free ROC-AUC & PR-AUC, plus precision/recall/F1 at a threshold
   set to the true anomaly rate.
4. Persist per-row predictions (gold.anomaly_pred_iforest) and a one-row
   metrics summary (gold.iforest_metrics).

Run on Serverless compute.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support, confusion_matrix)

CATALOG = "micromobility"

train = spark.table(f"{CATALOG}.gold.train_telemetry_normal").toPandas()
ev    = spark.table(f"{CATALOG}.gold.eval_telemetry_labeled").toPandas()

# z-scored channel features (built by gold/device_analytics.py, no leakage)
FEATS = [c for c in train.columns if c.endswith("_z")]
print("features used:", FEATS)

Xtr = train[FEATS].fillna(0.0).values
Xev = ev[FEATS].fillna(0.0).values
y   = ev["is_anomaly"].astype(int).values

# ---- 1. fit on NORMAL only -------------------------------------------------
iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
iforest.fit(Xtr)

# ---- 2. score eval rows (higher = more anomalous) --------------------------
score = -iforest.score_samples(Xev)
ev["anomaly_score"] = score

# ---- 3. evaluate against labels --------------------------------------------
roc = roc_auc_score(y, score)
pr  = average_precision_score(y, score)
rate = float(y.mean())
thr = float(np.quantile(score, 1 - rate))           # flag the top `rate` fraction
pred = (score >= thr).astype(int)
ev["pred_anomaly"] = pred
p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
cm = confusion_matrix(y, pred)
print(f"ROC-AUC={roc:.3f}  PR-AUC={pr:.3f}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")

# ---- 4a. persist per-row predictions ---------------------------------------
out = ev[["device_id", "ride_id", "seq", "is_anomaly", "anomaly_type"]].copy()
out["event_time"]    = ev["event_time"].astype(str)
out["anomaly_score"] = score.astype(float)
out["pred_anomaly"]  = pred.astype(int)
out["is_anomaly"]    = out["is_anomaly"].astype(bool)
out["anomaly_type"]  = out["anomaly_type"].astype(object).where(pd.notnull(out["anomaly_type"]), None)
(spark.createDataFrame(out)
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.gold.anomaly_pred_iforest"))

# ---- 4b. persist one-row metrics summary -----------------------------------
metrics = pd.DataFrame([{
    "model": "isolation_forest", "n_eval": int(len(y)), "anomaly_rate": round(rate, 4),
    "roc_auc": round(float(roc), 3), "pr_auc": round(float(pr), 3),
    "precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f1), 3),
    "threshold": round(thr, 3),
    "tp": int(cm[1, 1]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tn": int(cm[0, 0])}])
(spark.createDataFrame(metrics)
    .write.mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable(f"{CATALOG}.gold.iforest_metrics"))
print("wrote gold.anomaly_pred_iforest and gold.iforest_metrics")
