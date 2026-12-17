"""Regression tests for optional PyTorch handling in models_sequence."""

from __future__ import annotations

import importlib
import sys

import pytest


def test_models_sequence_imports_without_torch_and_raises_on_instantiation(monkeypatch):
    import app.engines.ml.models_sequence as models_sequence

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "torch.nn", None)

    reloaded = importlib.reload(models_sequence)
    try:
        assert reloaded.TORCH_AVAILABLE is False
        assert reloaded.SequenceModelRunner.available_architectures() == [
            "lstm",
            "gru",
            "tcn",
            "cnn_lstm",
            "transformer",
            "tft",
        ]
        for cls_name in (
            "LSTMClassifierNet",
            "GRUClassifierNet",
            "TCNClassifierNet",
            "CNNLSTMClassifierNet",
            "TransformerClassifierNet",
            "TemporalFusionTransformerNet",
        ):
            cls = getattr(reloaded, cls_name)
            with pytest.raises(RuntimeError, match="PyTorch"):
                cls(input_dim=8)
    finally:
        monkeypatch.undo()
        importlib.reload(models_sequence)
