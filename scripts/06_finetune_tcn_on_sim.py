from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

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
LABEL_COL = "anomaly_label"
REQ_COLS = ["timestamp", "node_id", *FEATURE_COLS, LABEL_COL]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class SplitData:
    per_node_x: Dict[int, np.ndarray]
    per_node_y: Dict[int, np.ndarray]
    mean: np.ndarray
    std: np.ndarray


class TCNWindowDataset(Dataset):
    def __init__(self, per_node_x, per_node_y, window: int, stride: int = 1):
        self.per_node_x = per_node_x
        self.per_node_y = per_node_y
        self.window = window
        self.index: List[Tuple[int, int]] = []
        for node_id, x in per_node_x.items():
            n = len(x)
            if n < window:
                continue
            for s in range(0, n - window + 1, stride):
                self.index.append((node_id, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx: int):
        node_id, start = self.index[idx]
        x = self.per_node_x[node_id][start : start + self.window]
        y = self.per_node_y[node_id][start + self.window - 1]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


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


def load_csv(path: Path) -> pd.DataFrame:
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
    df = pd.read_csv(path, usecols=REQ_COLS, dtype=dtype_map, parse_dates=["timestamp"])
    return df.sort_values(["node_id", "timestamp"]).reset_index(drop=True)


def build_splits(df: pd.DataFrame, val_ratio: float = 0.15, test_ratio: float = 0.15):
    ts = np.sort(df["timestamp"].unique())
    t1 = int(len(ts) * (1.0 - val_ratio - test_ratio))
    t2 = int(len(ts) * (1.0 - test_ratio))
    train_df = df[df["timestamp"].isin(ts[:t1])].copy()
    val_df = df[df["timestamp"].isin(ts[t1:t2])].copy()
    test_df = df[df["timestamp"].isin(ts[t2:])].copy()

    mean = train_df[FEATURE_COLS].mean().to_numpy(dtype=np.float32)
    std = train_df[FEATURE_COLS].std().replace(0, 1.0).to_numpy(dtype=np.float32)

    def make(frame):
        px, py = {}, {}
        for node_id, g in frame.groupby("node_id", sort=True):
            x = g[FEATURE_COLS].to_numpy(dtype=np.float32)
            x = (x - mean) / std
            y = g[LABEL_COL].to_numpy(dtype=np.float32)
            px[int(node_id)] = x
            py[int(node_id)] = y
        return SplitData(px, py, mean, std)

    return make(train_df), make(val_df), make(test_df)


def make_loader(ds, batch_size, num_workers, shuffle):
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


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.int32)
    out = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    except Exception:
        out["auprc"] = float("nan")
    return out


def run_epoch(model, loader, optimizer, criterion, device, scaler, use_amp, epoch, epochs, split_name):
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
                logits = model(xb)
                loss = criterion(logits, yb)
            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        bs = xb.size(0)
        running_loss += loss.detach().item() * bs
        n_items += bs
        all_probs.append(torch.sigmoid(logits.detach()).float().cpu().numpy())
        all_true.append(yb.detach().float().cpu().numpy())
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_true).astype(np.int32)
    return running_loss / max(n_items, 1), compute_metrics(y_true, y_prob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/sim/time_series_sim.csv")
    parser.add_argument("--pretrained", type=str, default="artifacts/tcn_best.pt")
    parser.add_argument("--out", type=str, default="artifacts/tcn_sim_ft.pt")
    parser.add_argument("--metrics-out", type=str, default="artifacts/tcn_sim_ft_metrics.json")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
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

    df = load_csv(Path(args.csv))
    train_split, val_split, test_split = build_splits(df)
    train_ds = TCNWindowDataset(train_split.per_node_x, train_split.per_node_y, args.window, args.stride)
    val_ds = TCNWindowDataset(val_split.per_node_x, val_split.per_node_y, args.window, args.stride)
    test_ds = TCNWindowDataset(test_split.per_node_x, test_split.per_node_y, args.window, args.stride)
    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, True)
    val_loader = make_loader(val_ds, args.batch_size, args.num_workers, False)
    test_loader = make_loader(test_ds, args.batch_size, args.num_workers, False)

    ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
    channels = ckpt.get("channels", [32, 64, 64])
    kernel_size = ckpt.get("kernel_size", 3)
    model = TCNBinaryClassifier(len(FEATURE_COLS), channels=channels, kernel_size=kernel_size, dropout=args.dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    y_all = np.concatenate(list(train_split.per_node_y.values()))
    pos, neg = float((y_all == 1).sum()), float((y_all == 0).sum())
    pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, optimizer, criterion, device, scaler, use_amp, epoch, args.epochs, "train")
        val_loss, val_metrics = run_epoch(model, val_loader, None, criterion, device, scaler, use_amp, epoch, args.epochs, "val")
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
                    "feature_cols": FEATURE_COLS,
                    "mean": train_split.mean.tolist(),
                    "std": train_split.std.tolist(),
                    "window": int(args.window),
                    "channels": channels,
                    "kernel_size": kernel_size,
                    "dropout": float(args.dropout),
                },
                args.out,
            )

    ckpt = torch.load(args.out, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_metrics = run_epoch(model, test_loader, None, criterion, device, scaler, use_amp, args.epochs, args.epochs, "test")
    final = {
        "best_val_f1": best_val_f1,
        "test_loss": test_loss,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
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
