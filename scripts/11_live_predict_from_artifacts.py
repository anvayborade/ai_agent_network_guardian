from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn as nn

from src.netguardian.models.graphdiffusion import diffusion_postprocess

BASE_FEATURE_COLS = [
    "utilization", "cpu", "temperature", "route_flaps",
    "latency", "packet_loss", "throughput", "is_weekend",
]
SIGNAL_FEATURES = ["utilization", "latency", "throughput"]
LABEL_COL = "anomaly_label"
REQ_COLS = ["timestamp", "node_id", *BASE_FEATURE_COLS, LABEL_COL]

class ResidualTCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.resample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()
    def chomp(self, x: torch.Tensor, chomp_size: int) -> torch.Tensor:
        return x[:, :, :-chomp_size] if chomp_size > 0 else x
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad1 = self.conv1.padding[0]
        out = self.conv1(x)
        out = self.chomp(out, pad1)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        pad2 = self.conv2.padding[0]
        out = self.conv2(out)
        out = self.chomp(out, pad2)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)
        res = self.resample(x)
        if res.shape[-1] != out.shape[-1]:
            res = res[:, :, -out.shape[-1]:]
        return self.relu(out + res)

class TCNBinaryClassifier(nn.Module):
    def __init__(self, in_features: int, channels: List[int], kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        layers = []
        prev = in_features
        for i, ch in enumerate(channels):
            layers.append(ResidualTCNBlock(prev, ch, kernel_size, 2 ** i, dropout))
            prev = ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(prev, prev), nn.ReLU(), nn.Dropout(dropout), nn.Linear(prev, 1))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        h = self.tcn(x)
        return self.head(h[:, :, -1]).squeeze(-1)

class TCNInferencer:
    def __init__(self, ckpt_path: Path, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.feature_cols = ckpt["feature_cols"]
        self.mean = np.array(ckpt["mean"], dtype=np.float32)
        self.std = np.array(ckpt["std"], dtype=np.float32)
        self.window = int(ckpt["window"])
        model = TCNBinaryClassifier(len(self.feature_cols), ckpt.get("channels", [32,64,64]), int(ckpt.get("kernel_size", 3)), float(ckpt.get("dropout",0.1))).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model
        self.device = device
        self.use_amp = device.type == "cuda"
    @torch.no_grad()
    def score_at_index(self, raw_node_x: np.ndarray, t: int) -> float:
        if t < self.window - 1:
            return 0.0
        seg = raw_node_x[t - self.window + 1:t + 1].astype(np.float32)
        seg = (seg - self.mean) / self.std
        xb = torch.from_numpy(seg[None, ...]).to(self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
            p = torch.sigmoid(self.model(xb)).float().cpu().numpy()[0]
        return float(p)

class DenseGCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = torch.matmul(adj, x)
        h = self.lin(h)
        b, n, c = h.shape
        h = self.bn(h.reshape(b*n, c)).reshape(b, n, c)
        return self.dropout(self.act(h))

class DenseGCNNodeClassifier(nn.Module):
    def __init__(self, in_features: int, hidden: int = 96, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = DenseGCNLayer(in_features, hidden, dropout)
        self.gcn2 = DenseGCNLayer(hidden, hidden, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.head(self.gcn2(self.gcn1(x, adj), adj)).squeeze(-1)

def choose_snapshot(sim_df: pd.DataFrame, mode: str = "last", snapshot_index: int | None = None) -> Tuple[int, pd.DataFrame]:
    sim_df = sim_df.sort_values(["timestamp", "node_id"]).reset_index(drop=True)
    unique_ts = sim_df["timestamp"].drop_duplicates().tolist()
    if snapshot_index is not None:
        idx = max(0, min(snapshot_index, len(unique_ts)-1))
        ts = unique_ts[idx]
        return idx, sim_df[sim_df["timestamp"] == ts].copy()
    if mode == "random":
        idx = int(np.random.randint(0, len(unique_ts)))
        ts = unique_ts[idx]
        return idx, sim_df[sim_df["timestamp"] == ts].copy()
    if mode == "last":
        idx = len(unique_ts)-1
        ts = unique_ts[idx]
        return idx, sim_df[sim_df["timestamp"] == ts].copy()
    grouped = sim_df.groupby("timestamp").agg(anomaly_ratio=(LABEL_COL, "mean"), avg_latency=("latency", "mean"), avg_utilization=("utilization", "mean"), avg_packet_loss=("packet_loss", "mean"))
    score = grouped["anomaly_ratio"] + grouped["avg_latency"]/100 + grouped["avg_utilization"]/100 + grouped["avg_packet_loss"]/0.05
    ts = score.idxmax()
    return unique_ts.index(ts), sim_df[sim_df["timestamp"] == ts].copy()

def spectral_entropy(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32) - float(np.mean(seg))
    if len(seg) < 2:
        return 0.0
    p = np.abs(np.fft.rfft(seg))**2
    s = p.sum()
    if s <= 1e-8:
        return 0.0
    p = np.clip(p/s, 1e-12, None)
    return float(-(p*np.log(p)).sum() / np.log(len(p)))

def dominant_frequency(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32) - float(np.mean(seg))
    if len(seg) < 4:
        return 0.0
    mag = np.abs(np.fft.rfft(seg))
    if len(mag) <= 1:
        return 0.0
    mag[0] = 0.0
    return float(int(np.argmax(mag))/max(len(seg),1))

def wavelet_energies(seg: np.ndarray, levels: int = 3) -> list[float]:
    seg = seg.astype(np.float32)
    if len(seg) < 4:
        return [0.0]*levels
    w = pywt.Wavelet("db2")
    use_level = max(1, min(levels, pywt.dwt_max_level(len(seg), w.dec_len)))
    coeffs = pywt.wavedec(seg, wavelet="db2", level=use_level)
    e = [float(np.mean(d.astype(np.float32)**2)) for d in coeffs[1:]][::-1]
    while len(e) < levels:
        e.append(0.0)
    return e[:levels]

def roll_block(series: np.ndarray, t: int, window: int, levels: int = 3) -> np.ndarray:
    start = max(0, t-window+1)
    seg = series[start:t+1].astype(np.float32)
    if len(seg) == 0:
        return np.zeros(8+levels, dtype=np.float32)
    vals = [float(seg.mean()), float(seg.std()), float((seg[-1]-seg[0])/max(len(seg)-1,1)), float(seg.min()), float(seg.max()), float(np.mean(np.abs(np.diff(seg)))) if len(seg)>1 else 0.0, dominant_frequency(seg), spectral_entropy(seg)]
    vals.extend(wavelet_energies(seg, levels))
    return np.array(vals, dtype=np.float32)

def build_adjacency(topology_csv: Path, node_ids: List[int], self_loop_weight: float = 1.0) -> np.ndarray:
    topo = pd.read_csv(topology_csv)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)
    node_to_idx = {n:i for i,n in enumerate(node_ids)}
    adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    for s,t in topo[["source","target"]].itertuples(index=False):
        if s in node_to_idx and t in node_to_idx:
            i,j = node_to_idx[s], node_to_idx[t]
            adj[i,j] = 1.0; adj[j,i] = 1.0
    np.fill_diagonal(adj, self_loop_weight)
    deg = adj.sum(axis=1)
    inv = np.power(np.clip(deg,1.0,None), -0.5)
    return inv[:,None]*adj*inv[None,:]

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sim-csv", required=True)
    p.add_argument("--topology", required=True)
    p.add_argument("--tcn-ckpt", required=True)
    p.add_argument("--gnn-ckpt", required=True)
    p.add_argument("--diffusion-params", required=True)
    p.add_argument("--out", default="artifacts/live_prediction.json")
    p.add_argument("--gnn-risk-out", default="artifacts/live_gnn_risk.json")
    p.add_argument("--snapshot-mode", default="random", choices=["random","last","worst"])
    p.add_argument("--snapshot-index", type=int, default=None)
    p.add_argument("--gnn-hidden", type=int, default=96)
    p.add_argument("--gnn-dropout", type=float, default=0.1)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    sim_df = pd.read_csv(args.sim_csv, usecols=REQ_COLS, parse_dates=["timestamp"])
    sim_df["node_id"] = sim_df["node_id"].astype(int)
    snapshot_index, snap = choose_snapshot(sim_df, mode=args.snapshot_mode, snapshot_index=args.snapshot_index)
    gnn_ckpt = torch.load(args.gnn_ckpt, map_location=device, weights_only=False)
    node_ids = [int(n) for n in gnn_ckpt["nodes"]]
    feature_window = int(gnn_ckpt.get("feature_window", 60))
    gmean = np.array(gnn_ckpt["mean"], dtype=np.float32)
    gstd = np.where(np.array(gnn_ckpt["std"], dtype=np.float32)==0, 1.0, np.array(gnn_ckpt["std"], dtype=np.float32))
    times = np.sort(sim_df["timestamp"].unique())
    target_ts = snap["timestamp"].iloc[0]
    target_t = int(np.where(times == target_ts)[0][0])
    x_list=[]
    for col in BASE_FEATURE_COLS:
        pt = sim_df.pivot_table(index="timestamp", columns="node_id", values=col, fill_value=0.0)
        pt = pt.reindex(index=times, columns=node_ids, fill_value=0.0)
        x_list.append(pt.to_numpy(dtype=np.float32))
    x_raw = np.stack(x_list, axis=-1)
    tcn = TCNInferencer(Path(args.tcn_ckpt), device)
    tcn_scores = np.zeros(len(node_ids), dtype=np.float32)
    node_features=[]
    for i in range(len(node_ids)):
        raw_node = x_raw[:, i, :]
        tcn_scores[i] = tcn.score_at_index(raw_node, target_t)
        feats=[raw_node[target_t]]
        for sig in SIGNAL_FEATURES:
            feats.append(roll_block(raw_node[:, BASE_FEATURE_COLS.index(sig)], target_t, feature_window, levels=3))
        feats.append(np.array([tcn_scores[i]], dtype=np.float32))
        node_features.append(np.concatenate(feats, axis=0))
    x_one = np.stack(node_features, axis=0).astype(np.float32)
    x_one = (x_one - gmean)/gstd
    adj_np = build_adjacency(Path(args.topology), node_ids)
    adj = torch.from_numpy(adj_np).to(device)
    model = DenseGCNNodeClassifier(in_features=x_one.shape[-1], hidden=args.gnn_hidden, dropout=args.gnn_dropout).to(device)
    model.load_state_dict(gnn_ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_one[None,...]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            risk_scores = torch.sigmoid(model(xb, adj)).float().cpu().numpy()[0]
    dparams = json.loads(Path(args.diffusion_params).read_text(encoding="utf-8"))
    diff = diffusion_postprocess(current_risk=risk_scores, adj=adj_np, node_ids=node_ids, alpha=float(dparams.get("alpha",0.2)), beta=float(dparams.get("beta",0.9)), num_steps=int(dparams.get("steps",2)), blast_threshold=float(dparams.get("blast_threshold",0.3)))
    node_metric_map = {}
    for n in node_ids:
        row = snap[snap["node_id"] == n]
        if row.empty: continue
        r=row.iloc[0]
        node_metric_map[int(n)] = {k: float(r.get(k,0.0)) for k in ["latency","packet_loss","utilization","throughput","route_flaps","cpu","temperature","anomaly_label"]}
    top_idx = np.argsort(-risk_scores)[:10]
    obs = {
        "timestamp": str(target_ts),
        "snapshot_index": int(snapshot_index),
        "num_nodes": int(len(node_ids)),
        "avg_latency": float(snap["latency"].mean()),
        "avg_packet_loss": float(snap["packet_loss"].mean()),
        "avg_utilization": float(snap["utilization"].mean()),
        "avg_throughput": float(snap["throughput"].mean()),
        "avg_route_flaps": float(snap["route_flaps"].mean()),
        "max_temperature": float(snap["temperature"].max()),
        "max_cpu": float(snap["cpu"].max()),
        "tcn_alert_ratio": float((tcn_scores >= 0.5).mean()),
        "root_nodes": [int(node_ids[i]) for i in top_idx],
        "root_risk_scores": [float(risk_scores[i]) for i in top_idx],
        "blast_radius": int(diff.blast_radius),
        "cascade_probability": float(diff.cascade_probability),
        "top_future_nodes": [int(n) for n,_ in diff.top_future_nodes],
        "top_future_scores": [float(s) for _,s in diff.top_future_nodes],
        "node_metrics": node_metric_map,
    }
    result = {"observation": obs, "node_ids": [int(n) for n in node_ids], "tcn_scores": [float(x) for x in tcn_scores.tolist()], "gnn_risk_scores": [float(x) for x in risk_scores.tolist()], "future_risk_steps": diff.future_risk_steps.tolist(), "final_risk": diff.final_risk.tolist(), "params_used": dparams}
    outp=Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True); outp.write_text(json.dumps(result, indent=2), encoding='utf-8')
    riskp=Path(args.gnn_risk_out); riskp.parent.mkdir(parents=True, exist_ok=True); riskp.write_text(json.dumps({"node_ids": [int(n) for n in node_ids], "risk_scores": [float(x) for x in risk_scores.tolist()]}, indent=2), encoding='utf-8')
    print('Saved:', outp)
    print('Saved:', riskp)
    print(json.dumps({"timestamp": obs['timestamp'], "snapshot_index": obs['snapshot_index'], "tcn_alert_ratio": obs['tcn_alert_ratio'], "blast_radius": obs['blast_radius'], "cascade_probability": obs['cascade_probability'], "top_root_nodes": obs['root_nodes'][:5]}, indent=2))

if __name__ == '__main__':
    main()
