from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

# =========================================================
# BASE FEATURES FROM CSV
# =========================================================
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
LABEL_COL = "anomaly_label"
REQ_COLS = ["timestamp", "node_id", *BASE_FEATURE_COLS, LABEL_COL]

# which raw signals to enrich with rolling / FFT / wavelet features
SIGNAL_FEATURES = ["utilization", "latency", "throughput"]


# =========================================================
# REPRODUCIBILITY
# =========================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================================================
# DATASET
# =========================================================
class SnapshotDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]), torch.from_numpy(self.y[idx])


# =========================================================
# TCN MODEL DEFINITION (for loading pretrained TCN score)
# Must match your TCN training architecture
# =========================================================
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
            res = res[:, :, -out.shape[-1] :]
        return self.relu(out + res)


class TCNBinaryClassifier(nn.Module):
    def __init__(self, in_features: int, channels: List[int], kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        layers = []
        prev = in_features
        for i, ch in enumerate(channels):
            dilation = 2 ** i
            layers.append(ResidualTCNBlock(prev, ch, kernel_size, dilation, dropout))
            prev = ch
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(prev, prev),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prev, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        x = x.transpose(1, 2)  # [B, F, T]
        h = self.tcn(x)
        h_last = h[:, :, -1]
        logits = self.head(h_last).squeeze(-1)
        return logits


class TCNInferencer:
    def __init__(self, ckpt_path: Path, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        self.feature_cols = ckpt["feature_cols"]
        self.mean = np.array(ckpt["mean"], dtype=np.float32)
        self.std = np.array(ckpt["std"], dtype=np.float32)
        self.window = int(ckpt["window"])
        self.device = device
        self.use_amp = device.type == "cuda"

        model = TCNBinaryClassifier(
            in_features=len(self.feature_cols),
            channels=[32, 64, 64],
            kernel_size=3,
            dropout=0.1,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model

    @torch.no_grad()
    def score_selected(
        self,
        raw_node_x: np.ndarray,           # [T, F_base]
        sample_idx: np.ndarray,           # selected timestamps from original timeline
        batch_size: int = 512,
    ) -> np.ndarray:
        scores = np.zeros(len(sample_idx), dtype=np.float32)
        valid_positions = []
        windows = []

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

            pos_chunk = valid_positions[start : start + batch_size]
            for pos, p in zip(pos_chunk, probs):
                scores[pos] = float(p)

        return scores


# =========================================================
# GNN MODEL
# =========================================================
class DenseGCNLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: [B, N, F], adj: [N, N]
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
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, adj)
        h = self.gcn2(h, adj)
        logits = self.head(h).squeeze(-1)  # [B, N]
        return logits


# =========================================================
# LOADING RAW SNAPSHOTS
# =========================================================
def load_and_pivot(csv_path: Path, topology_path: Path, max_nodes: int | None = None):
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
        "anomaly_label": "int8",
    }

    df = pd.read_csv(csv_path, usecols=REQ_COLS, dtype=dtype_map, parse_dates=["timestamp"])
    topo = pd.read_csv(topology_path)

    df["node_id"] = df["node_id"].astype(int)
    topo["source"] = topo["source"].astype(int)
    topo["target"] = topo["target"].astype(int)

    if max_nodes is not None:
        keep_nodes = sorted(df["node_id"].unique())[: max_nodes]
        df = df[df["node_id"].isin(keep_nodes)].copy()
        topo = topo[topo["source"].isin(keep_nodes) & topo["target"].isin(keep_nodes)].copy()

    nodes = sorted(df["node_id"].unique())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    times = np.sort(df["timestamp"].unique())

    # raw feature tensor [T, N, F]
    x_list = []
    for col in BASE_FEATURE_COLS:
        p = df.pivot_table(index="timestamp", columns="node_id", values=col, fill_value=0.0)
        p = p.reindex(index=times, columns=nodes, fill_value=0.0)
        x_list.append(p.to_numpy(dtype=np.float32))
    x = np.stack(x_list, axis=-1)

    # labels [T, N]
    p_y = df.pivot_table(index="timestamp", columns="node_id", values=LABEL_COL, fill_value=0.0)
    p_y = p_y.reindex(index=times, columns=nodes, fill_value=0.0)
    y = p_y.to_numpy(dtype=np.float32)

    # adjacency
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

    return x, y, adj, nodes, times


# =========================================================
# SIGNAL FEATURE HELPERS
# =========================================================
def spectral_entropy_from_segment(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32)
    seg = seg - seg.mean()
    if len(seg) < 2:
        return 0.0
    fft_vals = np.fft.rfft(seg)
    power = np.abs(fft_vals) ** 2
    power_sum = power.sum()
    if power_sum <= 1e-8:
        return 0.0
    p = power / power_sum
    p = np.clip(p, 1e-12, None)
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def dominant_frequency_from_segment(seg: np.ndarray) -> float:
    seg = seg.astype(np.float32)
    seg = seg - seg.mean()
    if len(seg) < 4:
        return 0.0
    fft_vals = np.fft.rfft(seg)
    mag = np.abs(fft_vals)
    if len(mag) <= 1:
        return 0.0
    mag[0] = 0.0
    idx = int(np.argmax(mag))
    return float(idx / max(len(seg), 1))


def wavelet_detail_energies(seg: np.ndarray, wavelet: str = "db2", levels: int = 3) -> List[float]:
    seg = seg.astype(np.float32)
    if len(seg) < 4:
        return [0.0] * levels

    w = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(seg), w.dec_len)
    use_level = max(1, min(levels, max_level))

    coeffs = pywt.wavedec(seg, wavelet=wavelet, level=use_level)
    # coeffs = [approx, detail_L, detail_(L-1), ... , detail_1]
    details = coeffs[1:]
    energies = [float(np.mean(d.astype(np.float32) ** 2)) for d in details]

    # pad to fixed length = levels, ordered low->high detail index
    while len(energies) < levels:
        energies.append(0.0)

    # energies already correspond to detail_L ... detail_1, reverse for readability
    energies = energies[::-1][:levels]
    return energies


def rolling_feature_block_for_series(series: np.ndarray, sample_idx: np.ndarray, window: int, levels: int = 3) -> np.ndarray:
    """
    Returns features per sampled timestamp:
    [mean, std, slope, min, max, change_rate, fft_dom_freq, fft_spec_entropy, wavelet_e1..eL]
    """
    out = np.zeros((len(sample_idx), 8 + levels), dtype=np.float32)

    for k, t in enumerate(sample_idx):
        start = max(0, t - window + 1)
        seg = series[start : t + 1].astype(np.float32)

        if len(seg) == 0:
            continue

        mean = float(seg.mean())
        std = float(seg.std())
        mn = float(seg.min())
        mx = float(seg.max())
        slope = float((seg[-1] - seg[0]) / max(len(seg) - 1, 1))
        change_rate = float(np.mean(np.abs(np.diff(seg)))) if len(seg) > 1 else 0.0

        dom_freq = dominant_frequency_from_segment(seg)
        spec_entropy = spectral_entropy_from_segment(seg)
        wave_e = wavelet_detail_energies(seg, wavelet="db2", levels=levels)

        out[k, 0] = mean
        out[k, 1] = std
        out[k, 2] = slope
        out[k, 3] = mn
        out[k, 4] = mx
        out[k, 5] = change_rate
        out[k, 6] = dom_freq
        out[k, 7] = spec_entropy
        out[k, 8 : 8 + levels] = np.array(wave_e, dtype=np.float32)

    return out


def build_augmented_snapshots(
    x_raw: np.ndarray,                     # [T, N, F_base]
    y_raw: np.ndarray,                     # [T, N]
    sample_idx: np.ndarray,                # sampled timestamps from original timeline
    feature_window: int,
    use_signal_features: bool,
    use_tcn_score: bool,
    tcn_infer: TCNInferencer | None,
    wavelet_levels: int = 3,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Returns:
      x_aug [S, N, F_aug]
      y_sub [S, N]
      feature_names
    """
    T, N, F = x_raw.shape
    base_sub = x_raw[sample_idx]          # [S, N, F_base]
    y_sub = y_raw[sample_idx]             # [S, N]

    parts_per_node = []
    feature_names = list(BASE_FEATURE_COLS)

    signal_indices = [BASE_FEATURE_COLS.index(c) for c in SIGNAL_FEATURES]

    if use_signal_features:
        for sig in SIGNAL_FEATURES:
            feature_names.extend([
                f"{sig}_roll_mean",
                f"{sig}_roll_std",
                f"{sig}_roll_slope",
                f"{sig}_roll_min",
                f"{sig}_roll_max",
                f"{sig}_roll_change_rate",
                f"{sig}_fft_dom_freq",
                f"{sig}_fft_spec_entropy",
                *[f"{sig}_wavelet_e{i}" for i in range(1, wavelet_levels + 1)],
            ])

    if use_tcn_score:
        feature_names.append("tcn_score")

    x_aug = np.zeros((len(sample_idx), N, len(feature_names)), dtype=np.float32)

    pbar = tqdm(range(N), desc="Building GNN node features", leave=False)
    for node_i in pbar:
        raw_node = x_raw[:, node_i, :]               # [T, F_base]
        node_parts = [raw_node[sample_idx]]          # [S, F_base]

        if use_signal_features:
            for sig_idx in signal_indices:
                series = raw_node[:, sig_idx]
                block = rolling_feature_block_for_series(
                    series=series,
                    sample_idx=sample_idx,
                    window=feature_window,
                    levels=wavelet_levels,
                )
                node_parts.append(block)

        if use_tcn_score and tcn_infer is not None:
            score = tcn_infer.score_selected(
                raw_node_x=raw_node,
                sample_idx=sample_idx,
                batch_size=512,
            ).reshape(-1, 1)
            node_parts.append(score.astype(np.float32))

        node_feat = np.concatenate(node_parts, axis=1)  # [S, F_aug]
        x_aug[:, node_i, :] = node_feat

    return x_aug, y_sub, feature_names


# =========================================================
# SPLIT + NORMALIZE
# =========================================================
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

    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std
    return (x_train, y_train), (x_val, y_val), (x_test, y_test), mean, std


def make_loader(ds: Dataset, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(ds, **kwargs)


# =========================================================
# METRICS
# =========================================================
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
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


# =========================================================
# TRAIN / EVAL
# =========================================================
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    adj: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool,
    epoch: int,
    epochs: int,
    split_name: str,
):
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0
    n_items = 0
    all_probs: List[np.ndarray] = []
    all_true: List[np.ndarray] = []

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

        batch_size = xb.size(0)
        running_loss += loss.detach().item() * batch_size
        n_items += batch_size

        probs = torch.sigmoid(logits.detach()).float().cpu().numpy().reshape(-1)
        true = yb.detach().float().cpu().numpy().reshape(-1)
        all_probs.append(probs)
        all_true.append(true)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_true).astype(np.int32)
    metrics = compute_metrics(y_true, y_prob)
    avg_loss = running_loss / max(n_items, 1)
    return avg_loss, metrics

def export_last_test_snapshot_risk(model, x_test, adj, device, out_path, nodes):
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(x_test[-1:]).to(device)  # last snapshot, shape [1, N, F]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(xb, adj)
            probs = torch.sigmoid(logits).float().cpu().numpy()[0]   # [N]

    payload = {
        "node_ids": [int(n) for n in nodes],
        "risk_scores": probs.tolist(),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Saved:", out_path)


# =========================================================
# MAIN
# =========================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/public/time_series_small.csv")
    parser.add_argument("--topology", type=str, default="data/raw/public/topology_small.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="artifacts")

    # new feature arguments
    parser.add_argument("--feature-window", type=int, default=60)
    parser.add_argument("--snapshot-stride", type=int, default=6)
    parser.add_argument("--use-signal-features", action="store_true", default=True)
    parser.add_argument("--no-signal-features", dest="use_signal_features", action="store_false")
    parser.add_argument("--use-tcn-score", action="store_true", default=True)
    parser.add_argument("--no-tcn-score", dest="use_tcn_score", action="store_false")
    parser.add_argument("--tcn-ckpt", type=str, default="artifacts/tcn_best.pt")
    args = parser.parse_args()

    seed_everything(args.seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.csv} and {args.topology} ...")
    x_raw, y_raw, adj_np, nodes, times = load_and_pivot(
        Path(args.csv),
        Path(args.topology),
        max_nodes=args.max_nodes,
    )

    print("Raw tensor shape [T, N, F_base]:", x_raw.shape)
    print("Raw label shape [T, N]:", y_raw.shape)

    sample_idx = np.arange(0, x_raw.shape[0], args.snapshot_stride, dtype=np.int32)
    print("Using sampled snapshots:", len(sample_idx), "with stride =", args.snapshot_stride)

    tcn_infer = None
    if args.use_tcn_score:
        ckpt_path = Path(args.tcn_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"TCN checkpoint not found: {ckpt_path}")
        print(f"Loading TCN checkpoint from: {ckpt_path}")
        tcn_infer = TCNInferencer(ckpt_path=ckpt_path, device=device)

    x, y, feature_names = build_augmented_snapshots(
        x_raw=x_raw,
        y_raw=y_raw,
        sample_idx=sample_idx,
        feature_window=args.feature_window,
        use_signal_features=args.use_signal_features,
        use_tcn_score=args.use_tcn_score,
        tcn_infer=tcn_infer,
        wavelet_levels=3,
    )

    print("Augmented tensor shape [S, N, F_aug]:", x.shape)
    print("Augmented label shape [S, N]:", y.shape)
    print("Num augmented features:", len(feature_names))

    (x_train, y_train), (x_val, y_val), (x_test, y_test), mean, std = split_time(x, y)

    train_ds = SnapshotDataset(x_train, y_train)
    val_ds = SnapshotDataset(x_val, y_val)
    test_ds = SnapshotDataset(x_test, y_test)

    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, args.num_workers, shuffle=False)
    test_loader = make_loader(test_ds, args.batch_size, args.num_workers, shuffle=False)

    adj = torch.from_numpy(adj_np).to(device)

    model = DenseGCNNodeClassifier(
        in_features=x.shape[-1],
        hidden=args.hidden,
        dropout=args.dropout,
    ).to(device)

    pos = float(y_train.sum())
    neg = float(y_train.size - pos)
    pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model, train_loader, adj, optimizer, criterion, device, scaler, use_amp, epoch, args.epochs, "train"
        )
        val_loss, val_metrics = run_epoch(
            model, val_loader, adj, None, criterion, device, scaler, use_amp, epoch, args.epochs, "val"
        )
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
                outdir / "gnn_best.pt",
            )

    ckpt = torch.load(outdir / "gnn_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_metrics = run_epoch(
        model, test_loader, adj, None, criterion, device, scaler, use_amp, args.epochs, args.epochs, "test"
    )

    final_metrics = {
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
        "use_signal_features": args.use_signal_features,
        "use_tcn_score": args.use_tcn_score,
        "feature_window": args.feature_window,
        "snapshot_stride": args.snapshot_stride,
    }

    with open(outdir / "gnn_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "final": final_metrics}, f, indent=2)

    print("Saved:", outdir / "gnn_best.pt")
    print("Saved:", outdir / "gnn_metrics.json")
    print(json.dumps(final_metrics, indent=2))

    export_last_test_snapshot_risk(
    model=model,
    x_test=x_test,
    adj=adj,
    device=device,
    out_path=outdir / "gnn_last_snapshot_risk.json",
    nodes=nodes,
    )

    print("Saved last snapshot")


if __name__ == "__main__":
    main()