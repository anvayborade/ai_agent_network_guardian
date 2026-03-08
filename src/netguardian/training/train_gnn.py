from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from netguardian.models.gcn import GNNRootCauseNet
from netguardian.utils.metrics import multiclass_metrics
from netguardian.utils.io import save_json, ensure_dir


class GNNTrainer:
    def __init__(self, model: GNNRootCauseNet, lr: float = 1e-3, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def _run_epoch(self, loader: DataLoader, train: bool = True):
        self.model.train(train)
        total_loss = 0.0
        y_true_all, y_pred_all, prob_all = [], [], []
        for node_x, adj, y in loader:
            node_x, adj, y = node_x.to(self.device), adj.to(self.device), y.to(self.device)
            logits = self.model(node_x, adj)
            loss = self.criterion(logits, y)
            if train:
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            total_loss += float(loss.item()) * len(y)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            pred = np.argmax(probs, axis=1)
            y_true_all.extend(y.detach().cpu().numpy().tolist())
            y_pred_all.extend(pred.tolist())
            prob_all.extend(probs.tolist())
        prob_all = np.asarray(prob_all) if prob_all else None
        return total_loss / max(len(loader.dataset), 1), np.asarray(y_true_all), np.asarray(y_pred_all), prob_all

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int, checkpoint_path: str | Path, metrics_path: str | Path):
        history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}
        best_macro_f1 = -1.0
        checkpoint_path = Path(checkpoint_path)
        ensure_dir(checkpoint_path.parent)

        for epoch in range(1, epochs + 1):
            train_loss, _, _, _ = self._run_epoch(train_loader, train=True)
            val_loss, y_true, y_pred, prob = self._run_epoch(val_loader, train=False)
            metrics = multiclass_metrics(y_true, y_pred, topk_probs=prob, topk=3)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_metrics'].append(metrics)

            if metrics['macro_f1'] > best_macro_f1:
                best_macro_f1 = metrics['macro_f1']
                torch.save(self.model.state_dict(), checkpoint_path)

            print(f"[GNN] epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")

        save_json(history, metrics_path)
        return history
