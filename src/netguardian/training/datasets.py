from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset
from netguardian.data.feature_engineering import make_windows


class TCNWindowDataset(Dataset):
    def __init__(self, series: np.ndarray, labels: np.ndarray, window_size: int):
        raw, eng, y, meta = make_windows(series, labels, window_size)
        self.raw = raw
        self.eng = eng
        self.y = y
        self.meta = meta

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.raw[idx], dtype=torch.float32),
            torch.tensor(self.eng[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


class GNNSnapshotDataset(Dataset):
    def __init__(self, series: np.ndarray, labels: np.ndarray, root_cause: np.ndarray, adjacency: np.ndarray, window_size: int, tcn_scores: np.ndarray | None = None):
        self.node_x = []
        self.y = []
        self.adj = []
        T, N, F = series.shape
        for t in range(window_size - 1, T):
            if root_cause[t] < 0:
                continue
            x = series[t].copy()
            if tcn_scores is not None:
                x = np.concatenate([x, tcn_scores[t][:, None]], axis=1)
            self.node_x.append(x.astype(np.float32))
            self.y.append(int(root_cause[t]))
            self.adj.append(adjacency.astype(np.float32))
        self.node_x = np.stack(self.node_x) if self.node_x else np.zeros((0, adjacency.shape[0], series.shape[-1]), dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)
        self.adj = np.stack(self.adj) if self.adj else np.zeros((0, *adjacency.shape), dtype=np.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.node_x[idx], dtype=torch.float32),
            torch.tensor(self.adj[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )
