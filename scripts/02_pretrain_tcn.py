from __future__ import annotations

import argparse
import json
import math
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
    def __init__(
        self,
        per_node_x: Dict[int, np.ndarray],
        per_node_y: Dict[int, np.ndarray],
        window: int,
        stride: int = 1,
    ) -> None:
        self.per_node_x = per_node_x
        self.per_node_y = per_node_y
        self.window = window
        self.stride = stride
        self.index: List[Tuple[int, int]] = []

        for node_id, x in per_node_x.items():
            n = len(x)
            if n < window:
                continue
            starts = range(0, n - window + 1, stride)
            for s in starts:
                self.index.append((node_id, s))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        node_id, start = self.index[idx]
        x = self.per_node_x[node_id][start : start + self.window]
        y = self.per_node_y[node_id][start + self.window - 1]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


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


def load_csv(path: Path, max_nodes: int | None = None) -> pd.DataFrame:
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
    if max_nodes is not None:
        keep_nodes = sorted(df["node_id"].unique())[: max_nodes]
        df = df[df["node_id"].isin(keep_nodes)].copy()
    df = df.sort_values(["node_id", "timestamp"]).reset_index(drop=True)
    return df


def build_splits(df: pd.DataFrame, val_ratio: float = 0.15, test_ratio: float = 0.15) -> Tuple[SplitData, SplitData, SplitData]:
    unique_ts = np.sort(df["timestamp"].unique())
    n_t = len(unique_ts)
    train_end = int(n_t * (1.0 - val_ratio - test_ratio))
    val_end = int(n_t * (1.0 - test_ratio))

    train_ts = set(unique_ts[:train_end])
    val_ts = set(unique_ts[train_end:val_end])
    test_ts = set(unique_ts[val_end:])

    train_df = df[df["timestamp"].isin(train_ts)].copy()
    val_df = df[df["timestamp"].isin(val_ts)].copy()
    test_df = df[df["timestamp"].isin(test_ts)].copy()

    mean = train_df[FEATURE_COLS].mean().to_numpy(dtype=np.float32)
    std = train_df[FEATURE_COLS].std().replace(0, 1.0).to_numpy(dtype=np.float32)

    def make_split(frame: pd.DataFrame) -> SplitData:
        per_node_x: Dict[int, np.ndarray] = {}
        per_node_y: Dict[int, np.ndarray] = {}
        for node_id, g in frame.groupby("node_id", sort=True):
            x = g[FEATURE_COLS].to_numpy(dtype=np.float32)
            x = (x - mean) / std
            y = g[LABEL_COL].to_numpy(dtype=np.float32)
            per_node_x[int(node_id)] = x
            per_node_y[int(node_id)] = y
        return SplitData(per_node_x=per_node_x, per_node_y=per_node_y, mean=mean, std=std)

    return make_split(train_df), make_split(val_df), make_split(test_df)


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


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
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


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool,
    epoch: int,
    epochs: int,
    split_name: str,
) -> Tuple[float, Dict[str, float]]:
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

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = xb.size(0)
        running_loss += loss.detach().item() * batch_size
        n_items += batch_size

        probs = torch.sigmoid(logits.detach()).float().cpu().numpy()
        true = yb.detach().float().cpu().numpy()
        all_probs.append(probs)
        all_true.append(true)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_true).astype(np.int32)
    metrics = compute_metrics(y_true, y_prob)
    avg_loss = running_loss / max(n_items, 1)
    return avg_loss, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/raw/public/time_series_small.csv")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-nodes", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outdir", type=str, default="artifacts")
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

    print(f"Loading {args.csv} ...")
    df = load_csv(Path(args.csv), max_nodes=args.max_nodes)
    print(df.shape)
    print("Unique nodes:", df["node_id"].nunique())

    train_split, val_split, test_split = build_splits(df)

    train_ds = TCNWindowDataset(train_split.per_node_x, train_split.per_node_y, window=args.window, stride=args.stride)
    val_ds = TCNWindowDataset(val_split.per_node_x, val_split.per_node_y, window=args.window, stride=args.stride)
    test_ds = TCNWindowDataset(test_split.per_node_x, test_split.per_node_y, window=args.window, stride=args.stride)

    print("Train windows:", len(train_ds))
    print("Val windows:", len(val_ds))
    print("Test windows:", len(test_ds))

    train_loader = make_loader(train_ds, args.batch_size, args.num_workers, shuffle=True)
    val_loader = make_loader(val_ds, args.batch_size, args.num_workers, shuffle=False)
    test_loader = make_loader(test_ds, args.batch_size, args.num_workers, shuffle=False)

    model = TCNBinaryClassifier(
        in_features=len(FEATURE_COLS),
        channels=[32, 64, 64],
        kernel_size=3,
        dropout=args.dropout,
    ).to(device)

    # class balance for BCE
    y_all = np.concatenate(list(train_split.per_node_y.values()))
    pos = float((y_all == 1).sum())
    neg = float((y_all == 0).sum())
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
                    "window": args.window,
                },
                outdir / "tcn_best.pt",
            )
    
    ckpt = torch.load(outdir / "tcn_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_metrics = run_epoch(model, test_loader, None, criterion, device, scaler, use_amp, args.epochs, args.epochs, "test")

    final_metrics = {
        "best_val_f1": best_val_f1,
        "test_loss": test_loss,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "test_windows": len(test_ds),
        "device": str(device),
        "amp": use_amp,
    }

    with open(outdir / "tcn_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "final": final_metrics}, f, indent=2)

    print("Saved:", outdir / "tcn_best.pt")
    print("Saved:", outdir / "tcn_metrics.json")
    print(json.dumps(final_metrics, indent=2))


if __name__ == "__main__":
    main()