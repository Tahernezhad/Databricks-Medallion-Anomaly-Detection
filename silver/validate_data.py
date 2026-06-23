# Databricks module: silver/validate_data.py
"""
Silver data-quality helpers: typed parsing, expectations, and quarantine.

METHOD
------
1. parse_and_type()   - turn sentinel-corrupt STRING columns into clean DOUBLEs.
                        Anything that isn't a finite number ("ERR", "-999",
                        "NaN", blanks) becomes NULL so it can be imputed later.
2. RANGE_RULES        - physically-IMPOSSIBLE bounds only. They are deliberately
                        loose so genuine anomalies survive (impact accel_z ~50,
                        harsh-brake accel_x ~-9, swerve lean ~35). We quarantine
                        bad DATA, never abnormal BEHAVIOUR.
3. split_quarantine() - rows failing hard rules (no timestamp / id, impossible
                        values) go to a quarantine table instead of being
                        dropped, so nothing disappears silently.
4. dq_summary()       - per-batch metrics for monitoring / a DQ dashboard.
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

SENTINELS = ["ERR", "-999", "NaN", "nan", "", "null", "NULL"]
STRING_NUMERIC_COLS = ["speed_kmh", "throttle_pct", "battery_voltage_v"]

# loose, impossible-only bounds (None = unbounded on that side)
RANGE_RULES = {
    "speed_kmh":         (0.0, 100.0),    # e-scooter; >100 km/h impossible
    "throttle_pct":      (0.0, 100.0),
    "brake_pct":         (0.0, 100.0),
    "battery_voltage_v": (0.0, 70.0),
    "battery_temp_c":    (-20.0, 120.0),
    "gps_lat":           (52.5, 53.4),    # generous bbox around Derby
    "gps_lon":           (-2.0, -1.0),
    # NB: NO bounds on accel_* or lean_angle - those carry the anomalies.
}


def parse_and_type(df: DataFrame) -> DataFrame:
    """Coerce sentinel-laden string columns to clean doubles (bad -> NULL)."""
    for c in STRING_NUMERIC_COLS:
        cleaned = F.when(F.trim(F.col(c)).isin(SENTINELS), None).otherwise(F.trim(F.col(c)))
        df = df.withColumn(c, cleaned.cast("double"))
    df = (df
          .withColumn("event_time", F.to_timestamp("event_time"))
          .withColumn("ingest_time", F.to_timestamp("ingest_time")))
    return df


def _impossible_predicate(df: DataFrame):
    cond = F.col("event_time").isNull() | F.col("device_id").isNull() | \
           F.col("ride_id").isNull() | F.col("seq").isNull()
    for c, (lo, hi) in RANGE_RULES.items():
        if c not in df.columns:
            continue
        # only flag NON-NULL out-of-range values (nulls are imputed, not bad)
        if lo is not None:
            cond = cond | (F.col(c).isNotNull() & (F.col(c) < F.lit(lo)))
        if hi is not None:
            cond = cond | (F.col(c).isNotNull() & (F.col(c) > F.lit(hi)))
    return cond


def split_quarantine(df: DataFrame):
    """Return (clean_df, quarantine_df). Bad data is kept, not dropped."""
    bad = _impossible_predicate(df)
    quarantine = df.filter(bad).withColumn("_quarantine_ts", F.current_timestamp())
    clean = df.filter(~bad)
    return clean, quarantine


def dq_summary(df: DataFrame) -> DataFrame:
    """One-row-per-metric DQ report for monitoring."""
    metrics = [F.count(F.lit(1)).alias("rows")]
    for c in df.columns:
        if c.startswith("_"):
            continue
        metrics.append(F.sum(F.col(c).isNull().cast("int")).alias(f"nulls__{c}"))
    return df.select(*metrics)
