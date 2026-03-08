from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def load_public_time_series(base_dir: str | Path = 'data/raw/public'):
    base_dir = Path(base_dir)
    ts_path = base_dir / 'time_series.csv'
    topo_path = base_dir / 'topology.csv'
    if not ts_path.exists() or not topo_path.exists():
        raise FileNotFoundError(
            'Missing normalized public CSVs. Expected data/raw/public/time_series.csv and topology.csv'
        )

    df = pd.read_csv(ts_path)
    topo = pd.read_csv(topo_path)

    required = [
        'timestamp', 'node_id', 'utilization', 'cpu', 'temperature',
        'route_flaps', 'latency', 'packet_loss', 'throughput', 'anomaly_label'
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns in time_series.csv: {missing}')

    nodes = sorted(df['node_id'].unique().tolist())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    timestamps = sorted(df['timestamp'].unique().tolist())
    time_to_idx = {t: i for i, t in enumerate(timestamps)}

    F_cols = ['utilization', 'cpu', 'temperature', 'route_flaps', 'latency', 'packet_loss', 'throughput']
    series = np.zeros((len(timestamps), len(nodes), len(F_cols)), dtype=np.float32)
    labels = np.zeros((len(timestamps), len(nodes)), dtype=np.int64)

    for _, row in df.iterrows():
        ti = time_to_idx[row['timestamp']]
        ni = node_to_idx[row['node_id']]
        series[ti, ni, :] = row[F_cols].astype(float).values
        labels[ti, ni] = int(row['anomaly_label'])

    if 'root_cause_node' in df.columns:
        root_cause_by_time = (
            df.groupby('timestamp')['root_cause_node']
            .agg(lambda x: x.dropna().iloc[0] if len(x.dropna()) > 0 else None)
            .to_dict()
        )
        root_cause_idx = {
            time_to_idx[t]: (node_to_idx[v] if v in node_to_idx else -1)
            for t, v in root_cause_by_time.items()
        }
    else:
        root_cause_idx = {}

    edges = [(node_to_idx[s], node_to_idx[t]) for s, t in topo[['source', 'target']].values]
    topology = {'nodes': nodes, 'edges': edges}
    return series, labels, topology, root_cause_idx
