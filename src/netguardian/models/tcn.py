from __future__ import annotations
import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else None
        self.padding = padding

    def forward(self, x):
        out = self.net(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        res = x if self.downsample is None else self.downsample(x)
        if self.padding > 0 and res.shape[-1] != out.shape[-1]:
            res = res[:, :, -out.shape[-1]:]
        return torch.relu(out + res)


class TCNAnomalyNet(nn.Module):
    def __init__(self, raw_dim: int, engineered_dim: int, channels=(32, 64), dropout: float = 0.2):
        super().__init__()
        layers = []
        in_ch = raw_dim
        for i, out_ch in enumerate(channels):
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size=3, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.temporal_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels[-1], 64),
            nn.ReLU(),
        )
        self.engineered_head = nn.Sequential(
            nn.Linear(engineered_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, raw_x, eng_x):
        x = raw_x.transpose(1, 2)
        x = self.tcn(x)
        t_emb = self.temporal_head(x)
        e_emb = self.engineered_head(eng_x)
        fused = torch.cat([t_emb, e_emb], dim=1)
        logits = self.classifier(fused).squeeze(1)
        return logits
