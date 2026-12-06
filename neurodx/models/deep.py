"""Deep-learning detectors on raw multichannel windows (PyTorch).

- cnn : 1-D temporal CNN across channels
- lstm: LSTM over a downsampled sequence of channel vectors
- rnn : vanilla (Elman) RNN, same shape as the LSTM, as a simple baseline
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .base import SeizureModel


class CNN1D(nn.Module):
    def __init__(self, n_channels: int, width: int = 32, dropout: float = 0.3):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o),
                                 nn.ReLU(), nn.MaxPool1d(4))

        self.features = nn.Sequential(
            block(n_channels, width, 7),
            block(width, width * 2, 7),
            block(width * 2, width * 4, 5),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 4, 1))

    def forward(self, x):                     # (B, C, T)
        return self.head(self.features(x)).squeeze(-1)


class RecurrentNet(nn.Module):
    def __init__(self, n_channels: int, cell: str = "lstm", hidden: int = 64,
                 layers: int = 2, pool: int = 8, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AvgPool1d(pool)       # 1024 samples -> 128 steps
        rnn_cls = {"lstm": nn.LSTM, "rnn": nn.RNN, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_channels, hidden, num_layers=layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, 1))

    def forward(self, x):                     # (B, C, T)
        x = self.pool(x).transpose(1, 2)      # (B, T', C)
        out, _ = self.rnn(x)
        return self.head(out.mean(dim=1)).squeeze(-1)


class EEGNet(nn.Module):
    """Compact CNN for EEG (Lawhern et al., 2018): temporal filters -> depthwise
    spatial filters per temporal filter -> separable conv. Few parameters, so it
    generalises better across patients than larger CNNs on small datasets."""

    def __init__(self, n_channels: int, f1: int = 8, d: int = 2, f2: int = 16,
                 kern: int = 64, dropout: float = 0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False),   # depthwise spatial
            nn.BatchNorm2d(f1 * d), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
            nn.Conv2d(f1 * d, f2, 1, bias=False),                              # separable
            nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.head = nn.Linear(f2, 1)

    def forward(self, x):                     # (B, C, T)
        x = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(x.mean(dim=(2, 3))).squeeze(-1)


class _TorchModel(SeizureModel):
    family = "deep"
    defaults = {"epochs": 15, "batch_size": 64, "lr": 1e-3, "weight_decay": 1e-4, "seed": 0}

    def __init__(self, sfreq: float = 256.0, **params):
        super().__init__(sfreq, **{**self.defaults, **params})
        self.net: Optional[nn.Module] = None
        self.n_channels: Optional[int] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build(self, n_channels: int) -> nn.Module:  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray):
        p = self.params
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        self.n_channels = X.shape[1]
        self.net = self.build(self.n_channels).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        pos = max(int(y.sum()), 1)
        pos_weight = torch.tensor([(len(y) - pos) / pos], device=self.device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        Xt = torch.from_numpy(X.astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32))
        history = []
        for epoch in range(p["epochs"]):
            self.net.train()
            order = rng.permutation(len(X))
            total = 0.0
            for i in range(0, len(order), p["batch_size"]):
                idx = order[i:i + p["batch_size"]]
                xb, yb = Xt[idx].to(self.device), yt[idx].to(self.device)
                # light augmentation: random per-window amplitude scaling
                xb = xb * torch.empty(len(idx), 1, 1, device=self.device).uniform_(0.8, 1.2)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            history.append(total / len(X))
        self.metrics["train_loss"] = history
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Model is not trained/loaded")
        self.net.eval()
        out = []
        Xt = torch.from_numpy(X.astype(np.float32))
        for i in range(0, len(Xt), 256):
            out.append(torch.sigmoid(self.net(Xt[i:i + 256].to(self.device))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def _save_weights(self, path: Path):
        torch.save(self.net.state_dict(), path / "model.pt")
        (path / "arch.json").write_text(json.dumps({"n_channels": self.n_channels}))

    def _load_weights(self, path: Path):
        self.n_channels = json.loads((path / "arch.json").read_text())["n_channels"]
        self.net = self.build(self.n_channels).to(self.device)
        self.net.load_state_dict(torch.load(path / "model.pt", map_location=self.device))
        self.net.eval()


class CNNModel(_TorchModel):
    name = "cnn"

    def build(self, n_channels):
        return CNN1D(n_channels)


class LSTMModel(_TorchModel):
    name = "lstm"

    def build(self, n_channels):
        return RecurrentNet(n_channels, cell="lstm")


class RNNModel(_TorchModel):
    name = "rnn"

    def build(self, n_channels):
        return RecurrentNet(n_channels, cell="rnn", hidden=48)


class EEGNetModel(_TorchModel):
    name = "eegnet"
    defaults = {**_TorchModel.defaults, "epochs": 20, "lr": 2e-3}

    def build(self, n_channels):
        return EEGNet(n_channels)
