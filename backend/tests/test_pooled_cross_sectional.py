"""Tests for date-grouped purged CV, pooled cross-sectional trainer, rank metrics & inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
from app.engines.ml.models_tabular import purged_embargoed_date_splits
from app.engines.ml.pooled_trainer import PooledCrossSectionalTrainer, compute_walk_forward_rank_metrics
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_panel_df(n_days: int = 130, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-15", periods=n_days, tz="Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    rets = rng.normal(0.001, 0.016, size=n_days)
    close = 500.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = close[0] * 0.995
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.015, size=n_days))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.015, size=n_days))
    vol = rng.integers(300_000, 2_000_000, size=n_days)
    dp = np.clip(50.0 + rng.normal(0.0, 10.0, size=n_days), 15.0, 95.0)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "delivery_pct": dp,
            "delivery_qty": (vol * (dp / 100.0)).astype(int),
        },
        index=idx,
    )


def test_purged_embargoed_date_splits_no_same_day_leak():
    dates = pd.bdate_range("2026-01-01", periods=60)
    panel_dates = pd.Series(np.repeat(dates, 4))
    splits = list(purged_embargoed_date_splits(panel_dates, n_splits=3, purge_days=5, embargo_days=5))
    assert len(splits) >= 2
    for tr_idx, val_idx in splits:
        tr_dates = set(pd.to_datetime(panel_dates.iloc[tr_idx]).dt.normalize())
        val_dates = set(pd.to_datetime(panel_dates.iloc[val_idx]).dt.normalize())
        assert tr_dates.isdisjoint(val_dates)
        assert max(tr_dates) < min(val_dates)


def test_compute_walk_forward_rank_metrics():
    dates = pd.bdate_range("2026-01-01", periods=10)
    rows = []
    rng = np.random.default_rng(42)
    for d in dates:
        preds = np.linspace(0.05, 0.95, 20)
        rets = preds * 4.0 + rng.normal(0.0, 0.2, size=20)
        for p, r in zip(preds, rets):
            rows.append((d, p, r))
    df = pd.DataFrame(rows, columns=["d", "p", "r"])
    m = compute_walk_forward_rank_metrics(df["d"], df["p"].to_numpy(), df["r"].to_numpy())
    assert m["oof_ic"] > 0.8
    assert m["oof_rank_ic"] > 0.8
    assert m["oof_decile_spread_pct"] > 2.5
    assert m["oof_eval_days"] == 10


def test_pooled_trainer_end_to_end_and_predictor_prefers_pooled(tmp_path):
    mm = ModelManager(artifacts_root=tmp_path)
    df_by_sym = {f"SYM{i}": _make_panel_df(140, seed=10 + i) for i in range(6)}
    secs = {f"SYM{i}": ("IT" if i < 3 else "Banking") for i in range(6)}

    trainer = PooledCrossSectionalTrainer(model_manager=mm)
    res = trainer.train_and_promote(
        horizon="short_term",
        n_splits=2,
        force_promote=True,
        df_by_symbol=df_by_sym,
        sector_by_symbol=secs,
    )
    assert res["promoted"] is True
    assert "oof_ic" in res["metrics"]
    assert "oof_rank_ic" in res["metrics"]
    assert "oof_decile_spread_pct" in res["metrics"]

    bundle, _ = mm.load_active_bundle_with_meta(POOLED_SYMBOL, "short_term")
    assert bundle is not None and "ranker" in bundle

    # Verify MLPredictionEngine prefers the pooled model in fast_screener_mode for short_term
    enr = TechnicalAnalysisEngine().compute_dataframe(df_by_sym["SYM0"])
    engine = MLPredictionEngine(model_manager=mm)
    pred = engine.predict_next(
        enr,
        horizon="short_term",
        symbol="SYM0",
        use_saved_model=True,
        fast_screener_mode=True,
    )
    assert pred["model_scope"] == "pooled"
    assert pred["inference_source"] == "saved_pooled_bundle"
    assert pred["expected_return_rank"] is not None
    assert 0.0 <= pred["expected_return_rank"] <= 1.0
    assert pred["prob_target1_before_sl"] is not None
