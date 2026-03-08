from __future__ import annotations
import numpy as np
import torch
from netguardian.data.feature_engineering import extract_window_features


def infer_tcn_scores(model, series: np.ndarray, window_size: int, device: str = 'cpu') -> np.ndarray:
    T, N, F = series.shape
    scores = np.zeros((T, N), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for n in range(N):
            for t in range(window_size - 1, T):
                window = series[t - window_size + 1 : t + 1, n, :].astype(np.float32)
                eng = extract_window_features(window)
                raw_x = torch.tensor(window[None, ...], dtype=torch.float32, device=device)
                eng_x = torch.tensor(eng[None, ...], dtype=torch.float32, device=device)
                prob = torch.sigmoid(model(raw_x, eng_x)).item()
                scores[t, n] = prob
    return scores


def infer_gnn_logits(model, node_x: np.ndarray, adjacency: np.ndarray, device: str = 'cpu') -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(node_x[None, ...], dtype=torch.float32, device=device)
        adj = torch.tensor(adjacency[None, ...], dtype=torch.float32, device=device)
        logits = model(x, adj)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return probs
