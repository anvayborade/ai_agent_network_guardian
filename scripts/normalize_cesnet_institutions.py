from pathlib import Path
import numpy as np
import pandas as pd

# =========================
# EDIT THESE PATHS IF NEEDED
# =========================
INSTITUTIONS_DIR = Path("agg_10_minutes")
TIMES_FILE = Path("times_10_minutes.csv")
OUT_DIR = Path("data/raw/public")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = OUT_DIR / "time_series.csv"

# -------------------------
# Load times lookup
# -------------------------
times_df = pd.read_csv(TIMES_FILE)
times_df["timestamp"] = pd.to_datetime(times_df["time"], utc=True, errors="coerce")
times_df = times_df[["id_time", "timestamp"]].copy()

# -------------------------
# Helper: robust z-score
# -------------------------
def robust_z(x: pd.Series) -> pd.Series:
    x = x.astype(float)
    if len(x) == 0:
        return pd.Series([], dtype=float)
    med = x.median()
    mad = np.median(np.abs(x - med))
    mad = mad if mad > 1e-8 else 1e-8
    return 0.6745 * (x - med) / mad

all_rows = []

csv_files = sorted(INSTITUTIONS_DIR.glob("*.csv"), key=lambda p: int(p.stem))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {INSTITUTIONS_DIR}")

print(f"Found {len(csv_files)} institution CSV files")

for i, fp in enumerate(csv_files, start=1):
    node_id = int(fp.stem)

    try:
        df = pd.read_csv(fp)
    except Exception as e:
        print(f"Skipping {fp.name}: read error -> {e}")
        continue

    # Check if file is empty
    if df.empty:
        print(f"Skipping {fp.name}: empty dataframe")
        continue

    # Required columns check
    required_cols = ["id_time", "n_flows", "n_packets", "n_bytes", "avg_duration"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"Skipping {fp.name}: missing columns -> {missing_cols}")
        continue

    # Convert critical numeric columns safely
    numeric_cols = [
        "n_flows",
        "n_packets",
        "n_bytes",
        "avg_duration",
        "average_n_dest_asn",
        "average_n_dest_ip",
        "tcp_udp_ratio_packets",
        "dir_ratio_packets",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where essential values are missing
    df = df.dropna(subset=["id_time", "n_flows", "n_packets", "n_bytes", "avg_duration"]).copy()

    if df.empty:
        print(f"Skipping {fp.name}: no valid rows after cleaning")
        continue

    # Merge with timestamps
    df = df.merge(times_df, on="id_time", how="left")

    # Drop rows with invalid timestamps
    df = df.dropna(subset=["timestamp"]).copy()

    if df.empty:
        print(f"Skipping {fp.name}: no valid rows after timestamp merge")
        continue

    df = df.sort_values("id_time").reset_index(drop=True)

    # Safe arrays for percentile calculations
    n_bytes_vals = df["n_bytes"].dropna().to_numpy()
    n_flows_vals = df["n_flows"].dropna().to_numpy()

    if len(n_bytes_vals) == 0 or len(n_flows_vals) == 0:
        print(f"Skipping {fp.name}: percentile arrays empty")
        continue

    # -------------------------
    # Map CESNET fields to working schema
    # -------------------------
    df["throughput"] = df["n_bytes"].astype(float)

    p95_bytes = max(np.percentile(n_bytes_vals, 95), 1.0)
    df["utilization"] = np.clip(100.0 * df["n_bytes"] / p95_bytes, 0, 100)

    p95_flows = max(np.percentile(n_flows_vals, 95), 1.0)
    df["cpu"] = np.clip(100.0 * df["n_flows"] / p95_flows, 0, 100)

    df["temperature"] = 30.0 + 0.5 * df["cpu"]

    if "average_n_dest_asn" in df.columns:
        df["route_flaps"] = df["average_n_dest_asn"].diff().abs().fillna(0)
    else:
        df["route_flaps"] = 0.0

    df["latency"] = df["avg_duration"].astype(float)
    df["packet_loss"] = 0.0
    df["is_weekend"] = df["timestamp"].dt.dayofweek.isin([5, 6]).astype(int)

    # -------------------------
    # Pseudo anomaly labels
    # -------------------------
    score_cols = []

    for col in [
        "n_flows",
        "n_packets",
        "n_bytes",
        "avg_duration",
        "average_n_dest_asn",
        "average_n_dest_ip",
        "tcp_udp_ratio_packets",
        "dir_ratio_packets",
    ]:
        if col in df.columns:
            s = robust_z(df[col].dropna())
            # Re-align to original dataframe index
            if len(s) > 0:
                aligned = robust_z(df[col].fillna(df[col].median()))
                score_cols.append(aligned.abs())

    if len(score_cols) == 0:
        df["anomaly_label"] = 0
    else:
        z_stack = np.vstack([s.values for s in score_cols]).T
        max_z = z_stack.max(axis=1)
        df["anomaly_label"] = (max_z > 5.0).astype(int)

    out = pd.DataFrame({
        "timestamp": df["timestamp"],
        "node_id": node_id,
        "utilization": df["utilization"],
        "cpu": df["cpu"],
        "temperature": df["temperature"],
        "route_flaps": df["route_flaps"],
        "latency": df["latency"],
        "packet_loss": df["packet_loss"],
        "throughput": df["throughput"],
        "anomaly_label": df["anomaly_label"],
        "is_weekend": df["is_weekend"],
    })

    all_rows.append(out)

    if i % 25 == 0 or i == len(csv_files):
        print(f"Processed {i}/{len(csv_files)} files")

if len(all_rows) == 0:
    raise RuntimeError("No valid institution CSVs were processed. Please check file paths and CSV format.")

final_df = pd.concat(all_rows, ignore_index=True)
final_df = final_df.sort_values(["timestamp", "node_id"]).reset_index(drop=True)

final_df.to_csv(OUT_FILE, index=False)

print(f"\nSaved normalized file to: {OUT_FILE}")
print(final_df.head())
print(final_df.shape)
print(final_df["anomaly_label"].value_counts(dropna=False))