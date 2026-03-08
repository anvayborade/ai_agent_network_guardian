from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.netguardian.models.graphdiffusion import diffusion_postprocess
from .types import Observation


def _build_adjacency_from_topology(topology_csv: Path, node_ids: List[int]) -> np.ndarray:
    topo = pd.read_csv(topology_csv)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)
    node_to_idx = {n: i for i, n in enumerate(node_ids)}
    adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    for s, t in topo[["source", "target"]].itertuples(index=False):
        if s in node_to_idx and t in node_to_idx:
            i, j = node_to_idx[s], node_to_idx[t]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def choose_snapshot(sim_df: pd.DataFrame, mode: str = "last") -> Tuple[int, pd.DataFrame]:
    sim_df = sim_df.sort_values(["timestamp", "node_id"]).reset_index(drop=True)
    unique_ts = sim_df["timestamp"].drop_duplicates().tolist()

    if mode == "last":
        ts = unique_ts[-1]
        return len(unique_ts) - 1, sim_df[sim_df["timestamp"] == ts].copy()

    if mode == "worst":
        grouped = sim_df.groupby("timestamp").agg(
            anomaly_ratio=("anomaly_label", "mean"),
            avg_latency=("latency", "mean"),
            avg_utilization=("utilization", "mean"),
            avg_packet_loss=("packet_loss", "mean"),
        )
        score = (
            grouped["anomaly_ratio"]
            + grouped["avg_latency"] / 100.0
            + grouped["avg_utilization"] / 100.0
            + grouped["avg_packet_loss"] / 0.05
        )
        ts = score.idxmax()
        return unique_ts.index(ts), sim_df[sim_df["timestamp"] == ts].copy()

    # random
    ts = np.random.choice(unique_ts)
    return unique_ts.index(ts), sim_df[sim_df["timestamp"] == ts].copy()


def build_observation(
    sim_csv: str | Path,
    topology_csv: str | Path,
    gnn_risk_json: str | Path,
    diffusion_params_json: str | Path,
    snapshot_mode: str = "last",
) -> Observation:
    sim_df = pd.read_csv(sim_csv, parse_dates=["timestamp"])
    snapshot_index, snap = choose_snapshot(sim_df, mode=snapshot_mode)

    payload = json.loads(Path(gnn_risk_json).read_text(encoding="utf-8"))
    node_ids = [int(n) for n in payload["node_ids"]]
    risk_scores = np.array(payload["risk_scores"], dtype=np.float32)

    dparams = json.loads(Path(diffusion_params_json).read_text(encoding="utf-8"))
    adj = _build_adjacency_from_topology(Path(topology_csv), node_ids)
    diff = diffusion_postprocess(
        current_risk=risk_scores,
        adj=adj,
        node_ids=node_ids,
        alpha=float(dparams.get("alpha", 0.2)),
        beta=float(dparams.get("beta", 0.9)),
        num_steps=int(dparams.get("steps", 2)),
        blast_threshold=float(dparams.get("blast_threshold", 0.3))
    )

    snap = snap.copy()
    snap["node_id"] = snap["node_id"].astype(int)

    node_metric_map: Dict[int, Dict[str, float]] = {}
    for n in node_ids:
        row = snap[snap["node_id"] == n]
        if row.empty:
            continue
        r = row.iloc[0]
        node_metric_map[int(n)] = {
            "latency": float(r.get("latency", 0.0)),
            "packet_loss": float(r.get("packet_loss", 0.0)),
            "utilization": float(r.get("utilization", 0.0)),
            "throughput": float(r.get("throughput", 0.0)),
            "route_flaps": float(r.get("route_flaps", 0.0)),
            "cpu": float(r.get("cpu", 0.0)),
            "temperature": float(r.get("temperature", 0.0)),
            "anomaly_label": float(r.get("anomaly_label", 0.0)),
        }

    top_root_idx = np.argsort(-risk_scores)[:10]
    root_nodes = [int(node_ids[i]) for i in top_root_idx]
    root_scores = [float(risk_scores[i]) for i in top_root_idx]
    future_nodes = [int(n) for n, _ in diff.top_future_nodes]
    future_scores = [float(s) for _, s in diff.top_future_nodes]

    root_df = snap[snap["node_id"].isin(root_nodes[:5])].copy()

    # hotspot counts
    num_high_latency_nodes = int((snap["latency"] >= 60).sum())
    num_high_loss_nodes = int((snap["packet_loss"] >= 0.02).sum())
    num_high_util_nodes = int((snap["utilization"] >= 75).sum())
    num_high_flap_nodes = int((snap["route_flaps"] >= 2.0).sum())
    num_hot_nodes = int(
        (
            (snap["latency"] >= 60)
            | (snap["packet_loss"] >= 0.02)
            | (snap["utilization"] >= 75)
            | (snap["cpu"] >= 85)
            | (snap["temperature"] >= 72)
        ).sum()
    )

    tcn_alert_ratio = float(snap.get("anomaly_label", pd.Series([0])).mean())

    return Observation(
        timestamp=str(snap["timestamp"].iloc[0]),
        snapshot_index=snapshot_index,
        num_nodes=len(node_ids),
        avg_latency=float(snap["latency"].mean()),
        avg_packet_loss=float(snap["packet_loss"].mean()),
        avg_utilization=float(snap["utilization"].mean()),
        avg_throughput=float(snap["throughput"].mean()),
        avg_route_flaps=float(snap["route_flaps"].mean()),
        max_temperature=float(snap["temperature"].max()),
        max_cpu=float(snap["cpu"].max()),
        tcn_alert_ratio=tcn_alert_ratio,
        root_nodes=root_nodes,
        root_risk_scores=root_scores,
        root_avg_latency=float(root_df["latency"].mean()) if not root_df.empty else 0.0,
        root_avg_packet_loss=float(root_df["packet_loss"].mean()) if not root_df.empty else 0.0,
        root_avg_utilization=float(root_df["utilization"].mean()) if not root_df.empty else 0.0,
        root_avg_route_flaps=float(root_df["route_flaps"].mean()) if not root_df.empty else 0.0,
        root_max_cpu=float(root_df["cpu"].max()) if not root_df.empty else 0.0,
        root_max_temperature=float(root_df["temperature"].max()) if not root_df.empty else 0.0,
        num_high_latency_nodes=num_high_latency_nodes,
        num_high_loss_nodes=num_high_loss_nodes,
        num_high_util_nodes=num_high_util_nodes,
        num_high_flap_nodes=num_high_flap_nodes,
        num_hot_nodes=num_hot_nodes,
        blast_radius=diff.blast_radius,
        cascade_probability=diff.cascade_probability,
        top_future_nodes=future_nodes,
        top_future_scores=future_scores,
        node_metrics=node_metric_map,
    )