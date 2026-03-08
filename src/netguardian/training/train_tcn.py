from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from netguardian.models.tcn import TCNAnomalyNet
from netguardian.utils.metrics import binary_classification_metrics
from netguardian.utils.io import save_json, ensure_dir


class TCNTrainer:
    def __init__(self, model: TCNAnomalyNet, lr: float = 1e-3, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _run_epoch(self, loader: DataLoader, train: bool = True):
        self.model.train(train)
        total_loss = 0.0
        probs_all, y_all = [], []
        for raw_x, eng_x, y in loader:
            raw_x, eng_x, y = raw_x.to(self.device), eng_x.to(self.device), y.to(self.device)
            logits = self.model(raw_x, eng_x)
            loss = self.criterion(logits, y)
            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            total_loss += float(loss.item()) * len(y)
            probs_all.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            y_all.extend(y.detach().cpu().numpy().astype(int).tolist())
        return total_loss / max(len(loader.dataset), 1), np.asarray(y_all), np.asarray(probs_all)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int, checkpoint_path: str | Path, metrics_path: str | Path):
        history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}
        best_f1 = -1.0
        checkpoint_path = Path(checkpoint_path)
        ensure_dir(checkpoint_path.parent)

        for epoch in range(1, epochs + 1):
            train_loss, _, _ = self._run_epoch(train_loader, train=True)
            val_loss, y_true, y_prob = self._run_epoch(val_loader, train=False)
            metrics = binary_classification_metrics(y_true, y_prob, threshold=0.5)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_metrics'].append(metrics)

            if metrics['f1'] > best_f1:
                best_f1 = metrics['f1']
                torch.save(self.model.state_dict(), checkpoint_path)

            print(f"[TCN] epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} f1={metrics['f1']:.4f} auroc={metrics['auroc']:.4f}")

        save_json(history, metrics_path)
        return history
