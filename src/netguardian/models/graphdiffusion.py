from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DiffusionOutput:
    current_risk: np.ndarray          # [N]
    future_risk_steps: np.ndarray     # [K, N]
    final_risk: np.ndarray            # [N]
    blast_radius: int
    cascade_probability: float
    top_future_nodes: List[Tuple[int, float]]


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    adj = adj.astype(np.float32).copy()
    np.fill_diagonal(adj, 1.0)
    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.power(np.clip(deg, 1.0, None), -0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


class GraphDiffusionModel(nn.Module):
    """
    Simple learnable diffusion layer over graph risk.

    Inputs:
      risk: [B, N]
      adj:  [N, N]

    Output:
      propagated_risk: [B, N]
    """
    def __init__(self, alpha: float = 0.65, beta: float = 0.35, num_steps: int = 3):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(beta, dtype=torch.float32))
        self.num_steps = num_steps

    def forward(self, risk: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        risk: [B, N]
        adj:  [N, N]
        """
        alpha = torch.clamp(self.alpha, 0.0, 1.0)
        beta = torch.clamp(self.beta, 0.0, 1.0)

        r = risk
        steps = []

        for _ in range(self.num_steps):
            propagated = torch.matmul(r, adj)      # [B, N]
            r = alpha * r + beta * propagated
            r = torch.clamp(r, 0.0, 1.0)
            steps.append(r)

        return r, steps


def diffusion_postprocess(
    current_risk: np.ndarray,
    adj: np.ndarray,
    node_ids: List[int],
    alpha: float = 0.65,
    beta: float = 0.35,
    num_steps: int = 3,
    blast_threshold: float = 0.6,
) -> DiffusionOutput:
    """
    Pure numpy inference helper for agent/simulator use.
    """
    A = normalize_adjacency(adj)
    r = current_risk.astype(np.float32).copy()
    r = np.clip(r, 0.0, 1.0)

    future_steps = []
    for _ in range(num_steps):
        propagated = A @ r
        r = np.clip(alpha * r + beta * propagated, 0.0, 1.0)
        future_steps.append(r.copy())

    future_steps_arr = np.stack(future_steps, axis=0)  # [K, N]
    final_risk = future_steps_arr[-1]

    blast_radius = int((final_risk >= blast_threshold).sum())

    # simple cascade score summary
    cascade_probability = float(np.clip(final_risk.mean(), 0.0, 1.0))

    top_idx = np.argsort(-final_risk)[:10]
    top_future_nodes = [(int(node_ids[i]), float(final_risk[i])) for i in top_idx]

    return DiffusionOutput(
        current_risk=current_risk,
        future_risk_steps=future_steps_arr,
        final_risk=final_risk,
        blast_radius=blast_radius,
        cascade_probability=cascade_probability,
        top_future_nodes=top_future_nodes,
    )