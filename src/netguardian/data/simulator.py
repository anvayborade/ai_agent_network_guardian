from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np
import networkx as nx


FEATURE_NAMES = [
    'utilization',
    'cpu',
    'temperature',
    'route_flaps',
    'latency',
    'packet_loss',
    'throughput',
]

INCIDENT_TYPES = ['congestion', 'hardware_degradation', 'route_flap']


@dataclass
class SimulatorConfig:
    num_core: int = 3
    num_aggregation: int = 5
    num_edge: int = 12
    incident_probability: float = 0.08
    min_incident_duration: int = 8
    max_incident_duration: int = 24


class SyntheticISPGenerator:
    def __init__(self, config: SimulatorConfig, seed: int = 42):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.graph, self.node_roles = self._build_topology()
        self.node_names = [str(n) for n in self.graph.nodes()]
        self.node_index = {n: i for i, n in enumerate(self.node_names)}
        self.adj = nx.to_numpy_array(self.graph, dtype=np.float32)

    def _build_topology(self):
        g = nx.Graph()
        roles = {}
        core = [f'core_{i}' for i in range(self.config.num_core)]
        agg = [f'agg_{i}' for i in range(self.config.num_aggregation)]
        edge = [f'edge_{i}' for i in range(self.config.num_edge)]
        for n in core:
            g.add_node(n)
            roles[n] = 'core'
        for n in agg:
            g.add_node(n)
            roles[n] = 'aggregation'
        for n in edge:
            g.add_node(n)
            roles[n] = 'edge'

        for i in range(len(core)):
            for j in range(i + 1, len(core)):
                g.add_edge(core[i], core[j])

        for a in agg:
            c = self.rng.choice(core)
            g.add_edge(a, c)
            if self.rng.random() < 0.6:
                c2 = self.rng.choice(core)
                if c2 != c:
                    g.add_edge(a, c2)

        for i, e in enumerate(edge):
            a = agg[i % len(agg)]
            g.add_edge(e, a)
            if self.rng.random() < 0.35:
                a2 = self.rng.choice(agg)
                if a2 != a:
                    g.add_edge(e, a2)
        return g, roles

    def _role_baseline(self, role: str):
        if role == 'core':
            return np.array([55, 48, 48, 0.05, 8, 0.20, 800], dtype=np.float32)
        if role == 'aggregation':
            return np.array([48, 42, 44, 0.04, 10, 0.25, 550], dtype=np.float32)
        return np.array([35, 30, 40, 0.02, 14, 0.15, 220], dtype=np.float32)

    def _apply_incident(self, x, incident_type: str, severity: float, root_idx: int):
        impacted = {root_idx: 1.0}
        for nb in self.graph.neighbors(self.node_names[root_idx]):
            impacted[self.node_index[nb]] = 0.55
        for idx, factor in impacted.items():
            if incident_type == 'congestion':
                x[idx, 0] += 25 * severity * factor
                x[idx, 4] += 18 * severity * factor
                x[idx, 5] += 1.6 * severity * factor
                x[idx, 6] -= 70 * severity * factor
            elif incident_type == 'hardware_degradation':
                x[idx, 1] += 18 * severity * factor
                x[idx, 2] += 12 * severity * factor
                x[idx, 4] += 10 * severity * factor
                x[idx, 5] += 0.8 * severity * factor
            elif incident_type == 'route_flap':
                x[idx, 3] += 4 * severity * factor
                x[idx, 4] += 14 * severity * factor
                x[idx, 5] += 0.6 * severity * factor
                x[idx, 6] -= 40 * severity * factor
        return x

    def generate_sequence(self, timesteps: int):
        N = len(self.node_names)
        F = len(FEATURE_NAMES)
        data = np.zeros((timesteps, N, F), dtype=np.float32)
        anomaly_labels = np.zeros((timesteps, N), dtype=np.int64)
        root_cause = np.full((timesteps,), -1, dtype=np.int64)
        incident_type_idx = np.full((timesteps,), -1, dtype=np.int64)
        incident_active = 0
        active_root = None
        active_type = None
        active_severity = 0.0

        role_map = [self.node_roles[n] for n in self.node_names]

        for t in range(timesteps):
            hour = (t % 96) / 4.0
            diurnal = 1.0 + 0.25 * math.sin(2 * math.pi * hour / 24.0)
            x_t = []
            for role in role_map:
                base = self._role_baseline(role).copy()
                noise = self.rng.normal(0, [5, 4, 2, 0.1, 1.5, 0.08, 20], size=7)
                vec = base.copy()
                vec[0] *= diurnal
                vec[6] *= diurnal
                vec += noise
                x_t.append(vec)
            x_t = np.vstack(x_t).astype(np.float32)

            if incident_active <= 0 and self.rng.random() < self.config.incident_probability:
                incident_active = int(self.rng.integers(self.config.min_incident_duration, self.config.max_incident_duration + 1))
                active_root = int(self.rng.integers(0, N))
                active_type = str(self.rng.choice(INCIDENT_TYPES))
                active_severity = float(self.rng.uniform(0.7, 1.3))

            if incident_active > 0:
                decay = incident_active / max(self.config.max_incident_duration, 1)
                x_t = self._apply_incident(x_t, active_type, severity=active_severity * (0.6 + decay), root_idx=active_root)
                root_cause[t] = active_root
                incident_type_idx[t] = INCIDENT_TYPES.index(active_type)
                anomaly_labels[t, active_root] = 1
                for nb in self.graph.neighbors(self.node_names[active_root]):
                    anomaly_labels[t, self.node_index[nb]] = 1
                incident_active -= 1

            x_t[:, 0] = np.clip(x_t[:, 0], 0, 100)
            x_t[:, 1] = np.clip(x_t[:, 1], 0, 100)
            x_t[:, 2] = np.clip(x_t[:, 2], 20, 100)
            x_t[:, 3] = np.clip(x_t[:, 3], 0, None)
            x_t[:, 4] = np.clip(x_t[:, 4], 0, None)
            x_t[:, 5] = np.clip(x_t[:, 5], 0, None)
            x_t[:, 6] = np.clip(x_t[:, 6], 10, None)
            data[t] = x_t

        return {
            'series': data,
            'anomaly_labels': anomaly_labels,
            'root_cause': root_cause,
            'incident_type_idx': incident_type_idx,
            'adjacency': self.adj.astype(np.float32),
            'node_names': self.node_names,
            'feature_names': FEATURE_NAMES,
        }


def save_simulation_split(out_path: str | Path, payload: dict) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        series=payload['series'],
        anomaly_labels=payload['anomaly_labels'],
        root_cause=payload['root_cause'],
        incident_type_idx=payload['incident_type_idx'],
        adjacency=payload['adjacency'],
    )


def save_topology_json(out_path: str | Path, node_names: list[str], adjacency: np.ndarray) -> None:
    g = nx.from_numpy_array(adjacency)
    edges = list(g.edges())
    out = {'nodes': node_names, 'edges': edges}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)


def load_npz_split(path: str | Path) -> dict:
    data = np.load(path)
    return {k: data[k] for k in data.files}
