"""
Synthetic micro-mobility fleet telemetry generator.

Design goals
------------
1. NORMAL rides are physically coherent, not random noise. Speed follows a smooth
   profile; longitudinal acceleration is its time-derivative; lateral acceleration
   comes from turning; battery voltage sags under current draw and drifts down with
   cumulative energy; GPS is integrated from the velocity vector. This matters because
   a reconstruction model (e.g. an LSTM autoencoder) can only learn a "manifold of
   normal" if normal HAS structure.

2. GENUINE anomalies are physically plausible but risky events, injected as deviations
   and recorded in a SEPARATE labels file. Types follow the standard anomaly taxonomy
   (Chandola, Banerjee & Kumar, 2009): point/short-collective (impact), and contextual/
   collective (harsh brake, swerve, aggressive accel, battery sag).

3. DATA-QUALITY defects (missing values, duplicates, out-of-order rows, corrupt
   sentinels, dirty IDs, a unit bug) are injected but NOT labelled as anomalies. These
   are silver's job to clean. Keeping them separate from genuine anomalies avoids
   confusing "bad data" with "abnormal behaviour".

Labels live ONLY in anomaly_labels.csv, never in the telemetry, so they cannot leak
into model features.
"""

import argparse
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ----------------------------- defaults ------------------------------------
SAMPLE_HZ = 1.0                 # one reading per second
N_DEVICES = 10
RIDES_PER_DEVICE = (4, 8)       # inclusive range, random per device
RIDE_DURATION_S = (120, 480)    # 2 to 8 minutes
ANOMALY_RIDE_FRACTION = 0.20    # share of rides carrying >=1 genuine anomaly
BASE_LAT, BASE_LON = 52.922, -1.477   # Derby-ish city centre
START_TIME = datetime(2025, 6, 1, 8, 0, 0)
DEFAULT_SEED = 42

ANOMALY_TYPES = ["harsh_brake", "aggressive_accel", "swerve", "battery_sag", "impact"]


def smooth(x, w=5):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def make_speed_profile(n, rng, vmax_kmh):
    """Smooth km/h speed profile that starts and ends near zero."""
    n_ctrl = max(2, n // 25)
    ctrl_idx = np.linspace(0, n - 1, n_ctrl).astype(int)
    ctrl_val = rng.uniform(0, vmax_kmh, size=n_ctrl)
    ctrl_val[0] = 0.0
    ctrl_val[-1] = 0.0
    speed = np.interp(np.arange(n), ctrl_idx, ctrl_val)
    # trapezoid envelope: ramp up first 10s, ramp down last 10s
    env = np.ones(n)
    ramp = min(10, n // 4)
    if ramp > 0:
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
    speed = speed * env
    speed = smooth(speed, 7) + rng.normal(0, 0.4, n)
    return np.clip(speed, 0, None)


def generate_ride(device_id, ride_id, ride_start, soc_start_v, rng):
    dt = 1.0 / SAMPLE_HZ
    duration = int(rng.integers(RIDE_DURATION_S[0], RIDE_DURATION_S[1] + 1))
    n = int(duration * SAMPLE_HZ)
    seq = np.arange(n)

    vmax_kmh = rng.uniform(15, 28)
    speed_kmh = make_speed_profile(n, rng, vmax_kmh)
    speed_ms = speed_kmh / 3.6

    accel_x = np.gradient(speed_ms, dt) + rng.normal(0, 0.15, n)

    throttle = np.clip(
        100 * (0.45 * (speed_ms / max(speed_ms.max(), 1e-6)) + 0.55 * np.clip(accel_x, 0, None) / 3.0),
        0, 100,
    ) + rng.normal(0, 3, n)
    throttle = np.clip(throttle, 0, 100)

    brake_pct = np.clip(100 * np.clip(-accel_x, 0, None) / 4.0, 0, 100) + rng.normal(0, 2, n)
    brake_pct = np.clip(brake_pct, 0, 100)

    motor_current = np.clip(2 + 0.35 * throttle + 2.0 * np.clip(accel_x, 0, None), 0, 60) + rng.normal(0, 0.8, n)
    motor_current = np.clip(motor_current, 0, None)

    # turning -> lateral accel + lean angle + heading
    yaw_rate_dps = smooth(rng.normal(0, 4, n), 9)
    yaw_rate_rad = np.deg2rad(yaw_rate_dps)
    accel_y = speed_ms * yaw_rate_rad + rng.normal(0, 0.2, n)
    lean_angle = np.clip(np.rad2deg(np.arctan2(speed_ms * yaw_rate_rad, 9.81)), -35, 35) + rng.normal(0, 1.0, n)

    accel_z = 9.81 + rng.normal(0, 0.25, n)
    # occasional small road bumps
    for _ in range(rng.integers(0, 4)):
        b = rng.integers(0, n)
        accel_z[b] += rng.uniform(2, 5)

    heading = np.cumsum(yaw_rate_rad) * dt + rng.uniform(0, 2 * np.pi)
    vx = speed_ms * np.cos(heading)
    vy = speed_ms * np.sin(heading)
    east_m = np.cumsum(vx) * dt
    north_m = np.cumsum(vy) * dt
    base_lat = BASE_LAT + rng.normal(0, 0.01)
    base_lon = BASE_LON + rng.normal(0, 0.01)
    gps_lat = base_lat + north_m / 111_111.0
    gps_lon = base_lon + east_m / (111_111.0 * np.cos(np.deg2rad(base_lat)))

    cum_energy = np.cumsum(motor_current) * dt
    battery_voltage = soc_start_v - 0.05 * motor_current - 0.0006 * cum_energy + rng.normal(0, 0.05, n)
    battery_temp = 25 + 0.0008 * cum_energy + 0.05 * smooth(motor_current, 9) + rng.normal(0, 0.2, n)

    df = pd.DataFrame({
        "device_id": device_id,
        "ride_id": ride_id,
        "seq": seq,
        "speed_kmh": np.round(speed_kmh, 3),
        "accel_x_ms2": np.round(accel_x, 3),
        "accel_y_ms2": np.round(accel_y, 3),
        "accel_z_ms2": np.round(accel_z, 3),
        "lean_angle_deg": np.round(lean_angle, 3),
        "throttle_pct": np.round(throttle, 2),
        "brake_pct": np.round(brake_pct, 2),
        "motor_current_a": np.round(motor_current, 3),
        "battery_voltage_v": np.round(battery_voltage, 3),
        "battery_temp_c": np.round(battery_temp, 3),
        "gps_lat": np.round(gps_lat, 6),
        "gps_lon": np.round(gps_lon, 6),
    })

    times = [ride_start + timedelta(seconds=float(s) * dt) for s in seq]
    df.insert(0, "event_time", [t.isoformat() for t in times])
    df.insert(1, "ingest_time",
              [(t + timedelta(seconds=float(rng.uniform(0, 3)))).isoformat() for t in times])
    return df, times


def inject_anomaly(df, times, rng):
    """Mutate one window in-place; return a label dict."""
    n = len(df)
    atype = rng.choice(ANOMALY_TYPES)
    wlen = int(rng.integers(5, 21))
    s0 = int(rng.integers(int(0.15 * n), max(int(0.15 * n) + 1, int(0.8 * n) - wlen)))
    s1 = min(n - 1, s0 + wlen)
    idx = np.arange(s0, s1 + 1)

    if atype == "harsh_brake":
        df.loc[idx, "accel_x_ms2"] = np.linspace(-7, -9, len(idx)).round(3)
        df.loc[idx, "brake_pct"] = 100.0
        df.loc[idx, "throttle_pct"] = 0.0
        df.loc[idx, "speed_kmh"] = np.clip(
            df.loc[idx, "speed_kmh"].values - np.linspace(2, 18, len(idx)), 0, None).round(3)
    elif atype == "aggressive_accel":
        df.loc[idx, "accel_x_ms2"] = np.round(rng.uniform(3.5, 5.0, len(idx)), 3)
        df.loc[idx, "throttle_pct"] = 100.0
        df.loc[idx, "motor_current_a"] = np.round(df.loc[idx, "motor_current_a"].values + 50, 3)
    elif atype == "swerve":
        wave = np.sin(np.linspace(0, 4 * np.pi, len(idx)))
        df.loc[idx, "lean_angle_deg"] = np.round(35 * wave, 3)
        df.loc[idx, "accel_y_ms2"] = np.round(df.loc[idx, "accel_y_ms2"].values + 4 * wave, 3)
    elif atype == "battery_sag":
        dip = np.concatenate([np.linspace(0, -9, len(idx) // 2 + 1),
                              np.linspace(-9, 0, len(idx) - len(idx) // 2 - 1)])[:len(idx)]
        df.loc[idx, "battery_voltage_v"] = np.round(df.loc[idx, "battery_voltage_v"].values + dip, 3)
        df.loc[idx, "battery_temp_c"] = np.round(df.loc[idx, "battery_temp_c"].values + 8, 3)
    elif atype == "impact":
        hit = idx[: min(2, len(idx))]
        df.loc[hit, "accel_z_ms2"] = np.round(df.loc[hit, "accel_z_ms2"].values + rng.uniform(25, 40), 3)

    return {
        "device_id": df["device_id"].iloc[0],
        "ride_id": df["ride_id"].iloc[0],
        "start_seq": int(s0),
        "end_seq": int(s1),
        "start_time": times[s0].isoformat(),
        "end_time": times[s1].isoformat(),
        "anomaly_type": atype,
    }


def add_quality_defects(df, rng):
    """Injects messiness for silver to clean. Returns df (rows may grow)."""
    n = len(df)

    # 1. missing values (~2.5% of cells in selected columns)
    for col in ["gps_lat", "gps_lon", "battery_temp_c", "lean_angle_deg", "motor_current_a"]:
        miss = rng.random(n) < 0.025
        df.loc[miss, col] = np.nan

    # 2. corrupt sentinels (~0.4% of cells) -> string junk, forces type handling
    for col in ["speed_kmh", "battery_voltage_v", "throttle_pct"]:
        df[col] = df[col].astype(object)  # allow mixed numeric/string in this column
        bad = np.where(rng.random(n) < 0.004)[0]
        for i in bad:
            df.iat[i, df.columns.get_loc(col)] = rng.choice(["ERR", "-999", "NaN"])

    # 3. dirty device_id casing/whitespace for two devices
    dirty_devices = rng.choice(df["device_id"].unique(), size=2, replace=False)
    for dev in dirty_devices:
        rows = df.index[(df["device_id"] == dev) & (rng.random(n) < 0.3)]
        df.loc[rows, "device_id"] = rng.choice([f" {dev} ", dev.lower(), dev.replace("-", "_")])

    # 4. silent UNIT bug: 1-2 rides store speed in m/s, not km/h (looks ~3.6x too small)
    unit_bug_rides = rng.choice(df["ride_id"].unique(), size=2, replace=False)
    for rid in unit_bug_rides:
        rows = df.index[df["ride_id"] == rid]
        vals = pd.to_numeric(df.loc[rows, "speed_kmh"], errors="coerce") / 3.6
        df.loc[rows, "speed_kmh"] = vals.round(3)

    # 5. exact duplicate rows (~1%)
    dup = df.sample(frac=0.01, random_state=int(rng.integers(0, 1e6)))
    df = pd.concat([df, dup], ignore_index=True)

    # 6. out-of-order: shuffle ALL rows so event_time is not sorted (silver must ORDER BY)
    df = df.sample(frac=1.0, random_state=int(rng.integers(0, 1e6))).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--devices", type=int, default=N_DEVICES)
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--minutes-per-file", type=int, default=0,
                    help="If >0, also split telemetry into time-windowed batch files "
                         "(e.g. 2 = one file per 2 minutes of event_time) for the "
                         "scheduled file-arrival pattern.")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    all_rides, labels = [], []
    clock = START_TIME
    ride_counter = 0

    for d in range(args.devices):
        device_id = f"DEV-{d:03d}"
        n_rides = int(rng.integers(RIDES_PER_DEVICE[0], RIDES_PER_DEVICE[1] + 1))
        soc = rng.uniform(50.5, 52.0)  # full pack volts at start of device's day
        for _ in range(n_rides):
            ride_id = f"R-{ride_counter:05d}"
            ride_counter += 1
            df, times = generate_ride(device_id, ride_id, clock, soc, rng)
            if rng.random() < ANOMALY_RIDE_FRACTION:
                n_anom = int(rng.integers(1, 3))  # 1-2 anomalies in the ride
                for _ in range(n_anom):
                    labels.append(inject_anomaly(df, times, rng))
            all_rides.append(df)
            # advance clock; drop SoC per ride
            clock = times[-1] + timedelta(minutes=float(rng.uniform(3, 12)))
            soc -= rng.uniform(0.4, 1.1)

    telemetry = pd.concat(all_rides, ignore_index=True)
    telemetry = add_quality_defects(telemetry, rng)

    tele_path = os.path.join(args.out_dir, "telemetry_raw.csv")
    lab_path = os.path.join(args.out_dir, "anomaly_labels.csv")
    telemetry.to_csv(tele_path, index=False)
    pd.DataFrame(labels).to_csv(lab_path, index=False)

    if args.minutes_per_file > 0:
        batch_dir = os.path.join(args.out_dir, "batches")
        os.makedirs(batch_dir, exist_ok=True)
        et = pd.to_datetime(telemetry["event_time"], errors="coerce")
        bucket = et.dt.floor(f"{args.minutes_per_file}min")
        for i, (_, g) in enumerate(telemetry.groupby(bucket), start=1):
            g.to_csv(os.path.join(batch_dir, f"batch_{i:04d}.csv"), index=False)

    # ---- sanity report ----
    print("rows:", len(telemetry))
    print("rides:", telemetry["ride_id"].nunique(), "| devices:", telemetry["device_id"].nunique())
    print("labelled anomaly segments:", len(labels))
    print("anomalous rides:", pd.DataFrame(labels)["ride_id"].nunique() if labels else 0)
    print("anomaly type counts:\n", pd.DataFrame(labels)["anomaly_type"].value_counts() if labels else "none")
    print("null counts:\n", telemetry.isna().sum())
    print("dup rows (exact):", telemetry.duplicated().sum())
    print("event_time sorted ascending:", telemetry["event_time"].is_monotonic_increasing)


if __name__ == "__main__":
    main()
