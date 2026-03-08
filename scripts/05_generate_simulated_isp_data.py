from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd

FEATURE_COLS = [
    "utilization",
    "cpu",
    "temperature",
    "route_flaps",
    "latency",
    "packet_loss",
    "throughput",
    "is_weekend",
]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)


def assign_roles(G: nx.Graph) -> Dict[int, str]:
    deg = dict(G.degree())
    nodes_sorted = [n for n, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)]
    n = len(nodes_sorted)
    n_core = max(2, int(round(0.12 * n)))
    n_agg = max(4, int(round(0.28 * n)))
    roles = {}
    for i, node in enumerate(nodes_sorted):
        if i < n_core:
            roles[node] = "core"
        elif i < n_core + n_agg:
            roles[node] = "aggregation"
        else:
            roles[node] = "edge"
    return roles


def choose_root_node(nodes: List[int], roles: Dict[int, str], incident_type: str) -> int:
    if incident_type == "core_overload":
        pool = [n for n in nodes if roles[n] == "core"]
    elif incident_type == "backhaul_congestion":
        pool = [n for n in nodes if roles[n] in ["core", "aggregation"]]
    elif incident_type == "route_flap":
        pool = [n for n in nodes if roles[n] == "aggregation"]
    elif incident_type == "hardware_degradation":
        pool = [n for n in nodes if roles[n] in ["aggregation", "edge"]]
    elif incident_type == "fiber_cut":
        pool = [n for n in nodes if roles[n] == "edge"]
    else:
        pool = nodes
    return int(random.choice(pool if pool else nodes))


def incident_profile(incident_type: str, severity: float, d: int, t_rel: int) -> Dict[str, float]:
    delay = d
    if incident_type == "core_overload":
        onset = max(0, t_rel - delay)
        amp = severity * np.exp(-0.55 * d) * (1 - np.exp(-onset / 4.0))
        return {
            "util": 32 * amp,
            "cpu": 22 * amp,
            "temp": 9 * amp,
            "lat": 14 * amp,
            "loss": 0.040 * amp,
            "route": 0.2 * amp,
            "throughput_mul": max(0.65, 1.0 - 0.12 * amp),
            "risk": 1.2 * amp,
        }

    if incident_type == "backhaul_congestion":
        onset = max(0, t_rel - delay)
        amp = severity * np.exp(-0.7 * d) * (1 - np.exp(-onset / 3.0))
        return {
            "util": 26 * amp,
            "cpu": 14 * amp,
            "temp": 5 * amp,
            "lat": 19 * amp,
            "loss": 0.055 * amp,
            "route": 0.1 * amp,
            "throughput_mul": max(0.55, 1.0 - 0.18 * amp),
            "risk": 1.15 * amp,
        }

    if incident_type == "route_flap":
        amp = severity * np.exp(-0.8 * d)
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * t_rel / 5.0)
        amp = amp * pulse
        return {
            "util": 8 * amp,
            "cpu": 10 * amp,
            "temp": 3 * amp,
            "lat": 16 * amp,
            "loss": 0.030 * amp,
            "route": 7.0 * amp,
            "throughput_mul": max(0.72, 1.0 - 0.12 * amp),
            "risk": 1.0 * amp,
        }

    if incident_type == "hardware_degradation":
        onset = max(0, t_rel - delay)
        amp = severity * np.exp(-0.9 * d) * min(1.0, onset / 15.0)
        return {
            "util": 10 * amp,
            "cpu": 19 * amp,
            "temp": 16 * amp,
            "lat": 8 * amp,
            "loss": 0.015 * amp,
            "route": 0.1 * amp,
            "throughput_mul": max(0.76, 1.0 - 0.08 * amp),
            "risk": 0.9 * amp,
        }

    if incident_type == "fiber_cut":
        amp = severity * np.exp(-1.2 * d)
        return {
            "util": 4 * amp,
            "cpu": 3 * amp,
            "temp": 1 * amp,
            "lat": 28 * amp,
            "loss": 0.085 * amp,
            "route": 2.2 * amp,
            "throughput_mul": max(0.15, 1.0 - 0.75 * amp),
            "risk": 1.35 * amp,
        }

    return {"util": 0, "cpu": 0, "temp": 0, "lat": 0, "loss": 0, "route": 0, "throughput_mul": 1.0, "risk": 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", type=str, default="data/raw/public/topology_small.csv")
    parser.add_argument("--outdir", type=str, default="data/raw/sim")
    parser.add_argument("--num-steps", type=int, default=2016, help="2016 ~= two weeks at 10-minute granularity")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--incident-gap-min", type=int, default=45)
    parser.add_argument("--incident-gap-max", type=int, default=160)
    parser.add_argument("--horizon", type=int, default=3, help="future affected label horizon in steps")
    args = parser.parse_args()

    seed_everything(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    topo = pd.read_csv(args.topology)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)

    G = nx.Graph()
    G.add_edges_from(topo[["source", "target"]].itertuples(index=False, name=None))
    nodes = sorted(G.nodes())
    roles = assign_roles(G)
    deg = dict(G.degree())

    start_ts = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    timestamps = pd.date_range(start_ts, periods=args.num_steps, freq="10min")

    capacities = {}
    base_latency = {}
    base_util = {}
    for n in nodes:
        role = roles[n]
        if role == "core":
            capacities[n] = float(np.random.uniform(7e9, 1.1e10))
            base_latency[n] = float(np.random.uniform(5, 9))
            base_util[n] = float(np.random.uniform(38, 55))
        elif role == "aggregation":
            capacities[n] = float(np.random.uniform(2.5e9, 6e9))
            base_latency[n] = float(np.random.uniform(8, 14))
            base_util[n] = float(np.random.uniform(28, 48))
        else:
            capacities[n] = float(np.random.uniform(5e8, 2.5e9))
            base_latency[n] = float(np.random.uniform(12, 22))
            base_util[n] = float(np.random.uniform(18, 38))

    # Schedule incidents
    incident_types = [
        "core_overload",
        "backhaul_congestion",
        "route_flap",
        "hardware_degradation",
        "fiber_cut",
    ]
    t = 60
    incidents = []
    incident_id = 0
    while t < args.num_steps - 120:
        incident_type = random.choice(incident_types)
        duration = random.randint(18, 72) if incident_type != "hardware_degradation" else random.randint(72, 180)
        root = choose_root_node(nodes, roles, incident_type)
        severity = float(np.random.uniform(0.7, 1.25))
        incidents.append({
            "incident_id": incident_id,
            "type": incident_type,
            "root": int(root),
            "start": int(t),
            "end": int(min(args.num_steps - 1, t + duration)),
            "severity": severity,
        })
        incident_id += 1
        t += random.randint(args.incident_gap_min, args.incident_gap_max)

    all_shortest = dict(nx.all_pairs_shortest_path_length(G, cutoff=6))

    rows = []
    risk_matrix = np.zeros((args.num_steps, len(nodes)), dtype=np.float32)
    root_cause_matrix = np.zeros((args.num_steps, len(nodes)), dtype=np.int8)

    for ti, ts in enumerate(timestamps):
        day_phase = 2 * np.pi * ((ti % 144) / 144.0)
        week_phase = 2 * np.pi * ((ti % (144 * 7)) / (144.0 * 7))
        is_weekend = 1 if ts.dayofweek >= 5 else 0

        for j, n in enumerate(nodes):
            util = base_util[n] + 9.0 * np.sin(day_phase + (n % 7) * 0.15) + 3.0 * np.sin(week_phase)
            util += np.random.normal(0, 2.0)
            cpu = 18 + 0.72 * util + np.random.normal(0, 1.5)
            temperature = 32 + 0.33 * cpu + np.random.normal(0, 0.8)
            route_flaps = max(0.0, np.random.poisson(0.05))
            latency = base_latency[n] + 0.07 * max(util - 45, 0) + np.random.normal(0, 0.8)
            packet_loss = max(0.0, np.random.beta(0.5, 40) * 0.01)
            throughput = capacities[n] * np.clip(util / 100.0, 0.02, 0.98) * (0.85 + np.random.rand() * 0.25)
            risk = max(0.0, (util - 70) / 30.0)
            root_cause = 0

            # incident contributions
            throughput_mul = 1.0
            for inc in incidents:
                if not (inc["start"] <= ti <= inc["end"]):
                    continue
                d = all_shortest.get(inc["root"], {}).get(n, None)
                if d is None:
                    continue
                contrib = incident_profile(inc["type"], inc["severity"], d=d, t_rel=ti - inc["start"])
                util += contrib["util"]
                cpu += contrib["cpu"]
                temperature += contrib["temp"]
                route_flaps += contrib["route"]
                latency += contrib["lat"]
                packet_loss += contrib["loss"]
                throughput_mul *= contrib["throughput_mul"]
                risk += contrib["risk"]
                if n == inc["root"]:
                    root_cause = 1

            throughput *= throughput_mul
            util = float(np.clip(util, 0, 100))
            cpu = float(np.clip(cpu, 0, 100))
            temperature = float(np.clip(temperature, 20, 95))
            route_flaps = float(np.clip(route_flaps, 0, 40))
            latency = float(np.clip(latency, 1, 250))
            packet_loss = float(np.clip(packet_loss, 0, 1.0))
            throughput = float(max(1e6, throughput))
            anomaly = int((risk >= 0.55) or (latency > 35) or (packet_loss > 0.03) or (route_flaps > 3.0))

            rows.append({
                "timestamp": ts,
                "node_id": int(n),
                "node_role": roles[n],
                "utilization": util,
                "cpu": cpu,
                "temperature": temperature,
                "route_flaps": route_flaps,
                "latency": latency,
                "packet_loss": packet_loss,
                "throughput": throughput,
                "is_weekend": int(is_weekend),
                "anomaly_label": anomaly,
                "root_cause_label": int(root_cause),
            })
            risk_matrix[ti, j] = anomaly
            root_cause_matrix[ti, j] = root_cause

    df = pd.DataFrame(rows)

    # future affected label
    future_aff = np.zeros_like(risk_matrix, dtype=np.int8)
    h = int(args.horizon)
    if h > 0:
        future_aff[:-h] = risk_matrix[h:]
    df["future_affected_label"] = future_aff.reshape(-1)

    topo_out = outdir / "topology_sim.csv"
    topo.to_csv(topo_out, index=False)
    csv_out = outdir / "time_series_sim.csv"
    df.to_csv(csv_out, index=False)

    incidents_df = pd.DataFrame(incidents)
    incidents_df["root_role"] = incidents_df["root"].map(roles)
    incidents_out = outdir / "incidents_sim.csv"
    incidents_df.to_csv(incidents_out, index=False)

    meta = {
        "num_nodes": len(nodes),
        "num_steps": args.num_steps,
        "num_incidents": len(incidents),
        "anomaly_rate": float(df["anomaly_label"].mean()),
        "root_rate": float(df["root_cause_label"].mean()),
        "future_affected_rate": float(df["future_affected_label"].mean()),
    }
    with open(outdir / "sim_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved:", csv_out)
    print("Saved:", topo_out)
    print("Saved:", incidents_out)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
