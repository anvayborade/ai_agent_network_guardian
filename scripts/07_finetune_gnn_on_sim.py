from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

BASE_FEATURE_COLS = [
    "utilization",
    "cpu",
    "temperature",
    "route_flaps",
    "latency",
    "packet_loss",
    "throughput",
    "is_weekend",
]
SIGNAL_FEATURES = ["utilization", "latency", "throughput"]
ROOT_LABEL_COL = "root_cause_label"
REQ_COLS = ["timestamp", "node_id", *BASE_FEATURE_COLS, ROOT_LABEL_COL, "future_affected_label"]


# ---------- reproducibility ----------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------- dataset ----------
class SnapshotDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx])


# ---------- TCN for feature extraction ----------
class ResidualTCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.resample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()

    def chomp(self, x, chomp_size):
        return x[:, :, :-chomp_size] if chomp_size > 0 else x

    def forward(self, x):
        out = self.conv1(x)
        out = self.chomp(out, self.conv1.padding[0])
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.chomp(out, self.conv2.padding[0])
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)
        res = self.resample(x)
        if res.shape[-1] != out.shape[-1]:
            res = res[:, :, -out.shape[-1] :]
        return self.relu(out + res)


class TCNBinaryClassifier(nn.Module):
    def __init__(self, in_features: int, channels: List[int], kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        prev = in_features
        for i, ch in enumerate(channels):
            layers.append(ResidualTCNBlock(prev, ch, kernel_size, 2 ** i, dropout))
            prev = ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(prev, prev), nn.ReLU(), nn.Dropout(dropout), nn.Linear(prev, 1))

    def forward(self, x):
        x = x.transpose(1, 2)
        h = self.tcn(x)
        h_last = h[:, :, -1]
        return self.head(h_last).squeeze(-1)


class TCNInferencer:
    def __init__(self, ckpt_path: Path, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.feature_cols = ckpt["feature_cols"]
        self.mean = np.array(ckpt["mean"], dtype=np.float32)
        self.std = np.array(ckpt["std"], dtype=np.float32)
        self.window = int(ckpt["window"])
        channels = ckpt.get("channels", [32, 64, 64])
        kernel_size = ckpt.get("kernel_size", 3)
        dropout = ckpt.get("dropout", 0.1)
        self.device = device
        self.use_amp = device.type == "cuda"
        self.model = TCNBinaryClassifier(len(self.feature_cols), channels, kernel_size, dropout).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def score_selected(self, raw_node_x: np.ndarray, sample_idx: np.ndarray, batch_size: int = 512) -> np.ndarray:
        scores = np.zeros(len(sample_idx), dtype=np.float32)
        valid_positions, windows = [], []
        for out_i, t in enumerate(sample_idx):
            if t < self.window - 1:
                continue
            seg = raw_node_x[t - self.window + 1 : t + 1].astype(np.float32)
            seg = (seg - self.mean) / self.std
            windows.append(seg)
            valid_positions.append(out_i)
        if not windows:
            return scores
        for start in range(0, len(windows), batch_size):
            chunk = np.stack(windows[start : start + batch_size], axis=0)
            xb = torch.from_numpy(chunk).to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                logits = self.model(xb)
                probs = torch.sigmoid(logits).float().cpu().numpy()
            for pos, p in zip(valid_positions[start : start + batch_size], probs):
                scores[pos] = float(p)
        return scores


# ---------- GNN ----------
class DenseGCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        h = torch.matmul(adj, x)
        h = self.lin(h)
        b, n, c = h.shape
        h = self.bn(h.reshape(b * n, c)).reshape(b, n, c)
        h = self.act(h)
        h = self.dropout(h)
        return h


class DenseGCNNodeClassifier(nn.Module):
    def __init__(self, in_features: int, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.gcn1 = DenseGCNLayer(in_features, hidden, dropout)
        self.gcn2 = DenseGCNLayer(hidden, hidden, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        h = self.gcn1(x, adj)
        h = self.gcn2(h, adj)
        return self.head(h).squeeze(-1)


# ---------- IO ----------
def load_and_pivot(csv_path: Path, topology_path: Path):
    dtype_map = {
        "node_id": "int32",
        "utilization": "float32",
        "cpu": "float32",
        "temperature": "float32",
        "route_flaps": "float32",
        "latency": "float32",
        "packet_loss": "float32",
        "throughput": "float32",
        "is_weekend": "float32",
        "root_cause_label": "int8",
        "future_affected_label": "int8",
    }
    df = pd.read_csv(csv_path, usecols=REQ_COLS, dtype=dtype_map, parse_dates=["timestamp"])
    topo = pd.read_csv(topology_path)
    df["node_id"] = df["node_id"].astype(int)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)

    nodes = sorted(df["node_id"].unique())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    times = np.sort(df["timestamp"].unique())

    x_list = []
    for col in BASE_FEATURE_COLS:
        p = df.pivot_table(index="timestamp", columns="node_id", values=col, fill_value=0.0)
        p = p.reindex(index=times, columns=nodes, fill_value=0.0)
        x_list.append(p.to_numpy(dtype=np.float32))
    x = np.stack(x_list, axis=-1)

    p_root = df.pivot_table(index="timestamp", columns="node_id", values=ROOT_LABEL_COL, fill_value=0.0)
    p_root = p_root.reindex(index=times, columns=nodes, fill_value=0.0)
    y = p_root.to_numpy(dtype=np.float32)

    p_future = df.pivot_table(index="timestamp", columns="node_id", values="future_affected_label", fill_value=0.0)
    p_future = p_future.reindex(index=times, columns=nodes, fill_value=0.0)
    y_future = p_future.to_numpy(dtype=np.float32)

    adj = np.zeros((len(nodes), len(nodes)), dtype=np.float32)
    for s, t in topo[["source", "target"]].itertuples(index=False):
        if s in node_to_idx and t in node_to_idx:
            i, j = node_to_idx[s], node_to_idx[t]
            adj[i, j] = 1.0
            adj[j, i] = 1.0
    np.fill_diagonal(adj, 1.0)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.clip(deg, 1.0, None), -0.5)
    adj = deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
    return x, y, y_future, adj, nodes, times


# ---------- features ----------
def spectral_entropy_from_segment(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32) - np.float32(seg.mean())
    if len(seg) < 2:
        return 0.0
    fft_vals = np.fft.rfft(seg)
    power = np.abs(fft_vals) ** 2
    s = power.sum()
    if s <= 1e-8:
        return 0.0
    p = np.clip(power / s, 1e-12, None)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def dominant_frequency_from_segment(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32) - np.float32(seg.mean())
    if len(seg) < 4:
        return 0.0
    mag = np.abs(np.fft.rfft(seg))
    if len(mag) <= 1:
        return 0.0
    mag[0] = 0.0
    return float(int(np.argmax(mag)) / max(len(seg), 1))


def wavelet_detail_energies(seg: np.ndarray, wavelet: str = "db2", levels: int = 3) -> List[float]:
    seg = seg.astype(np.float32)
    if len(seg) < 4:
        return [0.0] * levels
    w = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(seg), w.dec_len)
    use_level = max(1, min(levels, max_level))
    coeffs = pywt.wavedec(seg, wavelet=wavelet, level=use_level)
    details = coeffs[1:]
    energies = [float(np.mean(d.astype(np.float32) ** 2)) for d in details][::-1]
    while len(energies) < levels:
        energies.append(0.0)
    return energies[:levels]


def rolling_feature_block_for_series(series: np.ndarray, sample_idx: np.ndarray, window: int, levels: int = 3) -> np.ndarray:
    out = np.zeros((len(sample_idx), 8 + levels), dtype=np.float32)
    for k, t in enumerate(sample_idx):
        start = max(0, t - window + 1)
        seg = series[start : t + 1].astype(np.float32)
        if len(seg) == 0:
            continue
        out[k, 0] = float(seg.mean())
        out[k, 1] = float(seg.std())
        out[k, 2] = float((seg[-1] - seg[0]) / max(len(seg) - 1, 1))
        out[k, 3] = float(seg.min())
        out[k, 4] = float(seg.max())
        out[k, 5] = float(np.mean(np.abs(np.diff(seg)))) if len(seg) > 1 else 0.0
        out[k, 6] = dominant_frequency_from_segment(seg)
        out[k, 7] = spectral_entropy_from_segment(seg)
        out[k, 8:] = np.array(wavelet_detail_energies(seg, levels=levels), dtype=np.float32)
    return out


def build_augmented_snapshots(x_raw, y_root, sample_idx, feature_window, tcn_infer: TCNInferencer | None):
    feature_names = list(BASE_FEATURE_COLS)
    for sig in SIGNAL_FEATURES:
        feature_names.extend([
            f"{sig}_roll_mean", f"{sig}_roll_std", f"{sig}_roll_slope", f"{sig}_roll_min", f"{sig}_roll_max",
            f"{sig}_roll_change_rate", f"{sig}_fft_dom_freq", f"{sig}_fft_spec_entropy",
            f"{sig}_wavelet_e1", f"{sig}_wavelet_e2", f"{sig}_wavelet_e3",
        ])
    if tcn_infer is not None:
        feature_names.append("tcn_score")

    S, N = len(sample_idx), x_raw.shape[1]
    x_aug = np.zeros((S, N, len(feature_names)), dtype=np.float32)
    y_sub = y_root[sample_idx]

    sig_idx_map = [BASE_FEATURE_COLS.index(c) for c in SIGNAL_FEATURES]
    for node_i in tqdm(range(N), desc="Building sim GNN features", leave=False):
        raw_node = x_raw[:, node_i, :]
        parts = [raw_node[sample_idx]]
        for sig_idx in sig_idx_map:
            parts.append(rolling_feature_block_for_series(raw_node[:, sig_idx], sample_idx, feature_window, 3))
        if tcn_infer is not None:
            score = tcn_infer.score_selected(raw_node, sample_idx).reshape(-1, 1)
            parts.append(score.astype(np.float32))
        x_aug[:, node_i, :] = np.concatenate(parts, axis=1)
    return x_aug, y_sub, feature_names


# ---------- split ----------
def split_time(x: np.ndarray, y: np.ndarray, val_ratio: float = 0.15, test_ratio: float = 0.15):
    t = x.shape[0]
    train_end = int(t * (1.0 - val_ratio - test_ratio))
    val_end = int(t * (1.0 - test_ratio))
    x_train, y_train = x[:train_end], y[:train_end]
    x_val, y_val = x[train_end:val_end], y[train_end:val_end]
    x_test, y_test = x[val_end:], y[val_end:]
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std == 0, 1.0, std)
    return (x_train - mean) / std, y_train, (x_val - mean) / std, y_val, (x_test - mean) / std, y_test, mean, std


def make_loader(ds: Dataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    kwargs = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers, "pin_memory": torch.cuda.is_available(), "drop_last": False}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(np.int32)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auroc"] = float("nan")
    return out


def run_epoch(model, loader, adj, optimizer, criterion, device, scaler, use_amp, epoch, epochs, split_name):
    is_train = optimizer is not None
    model.train(is_train)
    running_loss, n_items = 0.0, 0
    all_probs, all_true = [], []
    pbar = tqdm(loader, desc=f"{split_name} {epoch}/{epochs}", leave=False)
    for xb, yb in pbar:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb, adj)
                loss = criterion(logits, yb)
            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        bs = xb.size(0)
        running_loss += loss.detach().item() * bs
        n_items += bs
        all_probs.append(torch.sigmoid(logits.detach()).float().cpu().numpy().reshape(-1))
        all_true.append(yb.detach().float().cpu().numpy().reshape(-1))
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_true).astype(np.int32)
    return running_loss / max(n_items, 1), compute_metrics(y_true, y_prob)


def export_last_test_snapshot_risk(model, x_test, adj, device, out_path, nodes):
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_test[-1:]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(xb, adj)
            probs = torch.sigmoid(logits).float().cpu().numpy()[0]
    payload = {"node_ids": [int(n) for n in nodes], "risk_scores": probs.tolist()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Saved:", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/sim/time_series_sim.csv")
    parser.add_argument("--topology", type=str, default="data/raw/sim/topology_sim.csv")
    parser.add_argument("--tcn-ckpt", type=str, default="artifacts/tcn_sim_ft.pt")
    parser.add_argument("--out", type=str, default="artifacts/gnn_sim_root.pt")
    parser.add_argument("--metrics-out", type=str, default="artifacts/gnn_sim_root_metrics.json")
    parser.add_argument("--risk-json-out", type=str, default="artifacts/gnn_sim_last_snapshot_risk.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--feature-window", type=int, default=60)
    parser.add_argument("--snapshot-stride", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    x_raw, y_root, y_future, adj_np, nodes, times = load_and_pivot(Path(args.csv), Path(args.topology))
    sample_idx = np.arange(0, x_raw.shape[0], args.snapshot_stride, dtype=np.int32)
    tcn_infer = TCNInferencer(Path(args.tcn_ckpt), device=device)
    x, y, feature_names = build_augmented_snapshots(x_raw, y_root, sample_idx, args.feature_window, tcn_infer)

    x_train, y_train, x_val, y_val, x_test, y_test, mean, std = split_time(x, y)
    train_ds = SnapshotDataset(x_train, y_train)
    val_ds = SnapshotDataset(x_val, y_val)
    test_ds = SnapshotDataset(x_test, y_test)
    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, True)
    val_loader = make_loader(val_ds, args.batch_size, args.num_workers, False)
    test_loader = make_loader(test_ds, args.batch_size, args.num_workers, False)

    adj = torch.from_numpy(adj_np).to(device)
    model = DenseGCNNodeClassifier(in_features=x.shape[-1], hidden=args.hidden, dropout=args.dropout).to(device)

    pos = float(y_train.sum())
    neg = float(y_train.size - pos)
    pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, adj, optimizer, criterion, device, scaler, use_amp, epoch, args.epochs, "train")
        val_loss, val_metrics = run_epoch(model, val_loader, adj, None, criterion, device, scaler, use_amp, epoch, args.epochs, "val")
        scheduler.step(val_metrics["f1"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            "val_loss": val_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(json.dumps(row, indent=2))
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_cols": feature_names,
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "nodes": [int(n) for n in nodes],
                    "feature_window": int(args.feature_window),
                    "snapshot_stride": int(args.snapshot_stride),
                },
                args.out,
            )

    ckpt = torch.load(args.out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_metrics = run_epoch(model, test_loader, adj, None, criterion, device, scaler, use_amp, args.epochs, args.epochs, "test")
    export_last_test_snapshot_risk(model, x_test, adj, device, args.risk_json_out, nodes)

    final = {
        "best_val_f1": best_val_f1,
        "test_loss": test_loss,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "train_snapshots": len(train_ds),
        "val_snapshots": len(val_ds),
        "test_snapshots": len(test_ds),
        "num_nodes": len(nodes),
        "num_features": len(feature_names),
        "device": str(device),
        "amp": use_amp,
    }
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump({"history": history, "final": final}, f, indent=2)
    print("Saved:", args.out)
    print("Saved:", args.metrics_out)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()