from __future__ import annotations
import torch
from torch import nn


def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    I = torch.eye(adj.shape[-1], device=adj.device).unsqueeze(0).expand(adj.shape[0], -1, -1)
    A = adj + I
    degree = torch.sum(A, dim=-1)
    d_inv_sqrt = torch.pow(degree.clamp(min=1e-8), -0.5)
    D = torch.diag_embed(d_inv_sqrt)
    return D @ A @ D


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        x = adj_norm @ x
        return self.linear(x)


class GNNRootCauseNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.gc1 = GraphConv(in_dim, hidden_dim)
        self.gc2 = GraphConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, node_x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        adj_norm = normalize_adjacency(adj)
        h = torch.relu(self.gc1(node_x, adj_norm))
        h = self.dropout(h)
        h = torch.relu(self.gc2(h, adj_norm))
        logits = self.out(h).squeeze(-1)
        return logits
