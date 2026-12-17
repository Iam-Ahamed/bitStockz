"""Extensible PyTorch Sequence Architectures: LSTM, GRU, TCN, CNN-LSTM, Transformer, TFT."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

try:  # clear, actionable error instead of a bare ImportError deep in a stack trace
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR: Optional[str] = None
except ImportError as exc:  # pragma: no cover - exercised only without torch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = (
        "PyTorch is required for deep sequence models. Install the CPU wheel with: "
        "pip install torch --index-url https://download.pytorch.org/whl/cpu"
    )


def require_torch() -> None:
    """Raise a clear RuntimeError when sequence models are used without PyTorch."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(TORCH_IMPORT_ERROR or "PyTorch is not installed.")


_ModuleBase: Any = nn.Module if TORCH_AVAILABLE else object


class LSTMClassifierNet(_ModuleBase):
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        require_torch()
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUClassifierNet(_ModuleBase):
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        require_torch()
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class TCNClassifierNet(_ModuleBase):
    """Causal 1D Dilated Temporal Convolutional Network."""

    def __init__(self, input_dim: int, channels: int = 32) -> None:
        require_torch()
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, channels, kernel_size=3, padding=2, dilation=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=2)
        self.relu = nn.ReLU()
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, F) -> (B, F, T)
        z = x.transpose(1, 2)
        t_len = z.shape[-1]
        z = self.relu(self.conv1(z)[:, :, :t_len])
        z = self.relu(self.conv2(z)[:, :, :t_len])
        return self.head(z[:, :, -1]).squeeze(-1)


class CNNLSTMClassifierNet(_ModuleBase):
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        require_torch()
        super().__init__()
        self.conv = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.head(out[:, -1, :]).squeeze(-1)


class TransformerClassifierNet(_ModuleBase):
    def __init__(self, input_dim: int, d_model: int = 32) -> None:
        require_torch()
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.proj(x))
        return self.head(z[:, -1, :]).squeeze(-1)


class TemporalFusionTransformerNet(_ModuleBase):
    """Lightweight Variable-Selection Gated + LSTM + MultiheadAttention TFT architecture."""

    def __init__(self, input_dim: int, d_model: int = 32) -> None:
        require_torch()
        super().__init__()
        self.var_gate = nn.Sequential(nn.Linear(input_dim, input_dim), nn.Sigmoid())
        self.proj = nn.Linear(input_dim, d_model)
        self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = x * self.var_gate(x)
        seq, _ = self.lstm(self.proj(gated))
        attn_out, _ = self.attn(seq, seq, seq)
        fused = self.norm(seq + attn_out)
        return self.head(fused[:, -1, :]).squeeze(-1)


SEQUENCE_ARCHITECTURES: Dict[str, Type[nn.Module]] = {
    "lstm": LSTMClassifierNet,
    "gru": GRUClassifierNet,
    "tcn": TCNClassifierNet,
    "cnn_lstm": CNNLSTMClassifierNet,
    "transformer": TransformerClassifierNet,
    "tft": TemporalFusionTransformerNet,
}


class SequenceModelRunner:
    """Quality-gated PyTorch sequence trainer; only trains when sample depth is sufficient."""

    MIN_SAMPLES_FOR_DEEP_LEARNING = 350

    @staticmethod
    def available_architectures() -> list[str]:
        return list(SEQUENCE_ARCHITECTURES.keys())

    def evaluate_if_ready(
        self,
        X: np.ndarray,
        y: np.ndarray,
        architecture: str = "lstm",
        seq_len: int = 20,
        epochs: int = 12,
        tabular_auc: float = 0.5,
        purge_gap: int = 5,
        embargo_gap: Optional[int] = None,
        latest_window: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Gate deep learning behind sufficient sample depth & baseline tabular signal."""
        if len(X) < self.MIN_SAMPLES_FOR_DEEP_LEARNING:
            return {
                "status": "gated_insufficient_data",
                "architecture": architecture,
                "required_samples": self.MIN_SAMPLES_FOR_DEEP_LEARNING,
                "available_samples": int(len(X)),
                "available_architectures": self.available_architectures(),
                "bullish_probability": None,
                "validation_roc_auc": None,
            }

        if tabular_auc < 0.51:
            return {
                "status": "gated_weak_signal",
                "architecture": architecture,
                "reason": f"Tabular baseline AUC ({tabular_auc:.3f}) below gate; skipping deep learning.",
                "available_architectures": self.available_architectures(),
                "bullish_probability": None,
                "validation_roc_auc": None,
            }

        if architecture not in SEQUENCE_ARCHITECTURES:
            raise ValueError(f"Unknown sequence architecture '{architecture}'.")

        torch.manual_seed(42)
        # Strict chronological split first, then normalize using ONLY training slice stats (zero leakage)
        split_row = max(seq_len + 20, int(len(X) * 0.75))
        mean = np.mean(X[:split_row], axis=0)
        raw_std = np.std(X[:split_row], axis=0)
        std = np.where(raw_std > 1e-6, raw_std, 1.0)
        X_norm = (X - mean) / std

        seqs, labels, seq_end_rows = [], [], []
        for i in range(seq_len, len(X_norm)):
            seqs.append(X_norm[i - seq_len : i])
            labels.append(y[i])
            seq_end_rows.append(i)
        seqs_arr = np.asarray(seqs, dtype=np.float32)
        labels_arr = np.asarray(labels, dtype=np.float32)
        end_rows_arr = np.asarray(seq_end_rows, dtype=int)

        eff_purge = max(1, int(purge_gap))
        eff_embargo = max(eff_purge, int(embargo_gap if embargo_gap is not None else eff_purge))
        tr_mask = end_rows_arr <= (split_row - eff_purge)
        val_mask = end_rows_arr >= (split_row + seq_len + eff_embargo)
        if tr_mask.sum() < 20 or val_mask.sum() < 15:
            return {
                "status": "gated_insufficient_data",
                "architecture": architecture,
                "required_samples": self.MIN_SAMPLES_FOR_DEEP_LEARNING,
                "available_samples": int(len(X)),
                "available_architectures": self.available_architectures(),
                "bullish_probability": None,
                "validation_roc_auc": None,
            }

        X_tr = torch.tensor(seqs_arr[tr_mask])
        y_tr = torch.tensor(labels_arr[tr_mask])
        X_val = torch.tensor(seqs_arr[val_mask])
        y_val = labels_arr[val_mask]

        net = SEQUENCE_ARCHITECTURES[architecture](input_dim=X.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()

        net.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = net(X_tr)
            loss = loss_fn(logits, y_tr)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(net(X_val)).numpy()
            if latest_window is not None and len(latest_window) >= seq_len:
                win_norm = (latest_window[-seq_len:] - mean) / std
                latest_seq = torch.tensor(win_norm[None, :, :], dtype=torch.float32)
            else:
                latest_seq = torch.tensor(X_norm[-seq_len:][None, :, :], dtype=torch.float32)
            latest_prob = float(torch.sigmoid(net(latest_seq)).item())

        val_acc = float(accuracy_score(y_val, (val_probs >= 0.5).astype(int)))
        val_auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) == 2 else 0.5
        brier = float(brier_score_loss(y_val, val_probs))

        return {
            "status": "validated",
            "architecture": architecture,
            "available_architectures": self.available_architectures(),
            "bullish_probability": round(latest_prob, 4),
            "validation_accuracy": round(val_acc, 4),
            "validation_roc_auc": round(val_auc, 4),
            "brier_score": round(brier, 4),
        }
