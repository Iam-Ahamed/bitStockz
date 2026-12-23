"""Tests for Bhavcopy delivery features, lagged FII/DII z-scores, cross-sectional ranks, zero leakage & parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.engines.market_intelligence.fii_dii_store import FIIDIIFlowStore
from app.engines.ml.features import CLEAN_FEATURE_COLUMNS, FEATURE_COLUMNS, FeatureEngineer
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _make_daily_ohlcv(n: int = 80, seed: int = 7, with_delivery: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-15", periods=n, tz="Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30)
    rets = rng.normal(0.001, 0.015, size=n)
    close = 1000.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = close[0] * 0.995
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.015, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.015, size=n))
    vol = rng.integers(500_000, 3_000_000, size=n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
        index=idx,
    )
    if with_delivery:
        dp = np.clip(50.0 + rng.normal(0.0, 8.0, size=n), 10.0, 95.0)
        dp[-1] = 88.0
        df["delivery_pct"] = dp
        df["delivery_qty"] = (vol * (dp / 100.0)).astype(int)
    return df


def test_delivery_and_fii_dii_zero_lookahead_and_lag(tmp_path):
    fii_store = FIIDIIFlowStore(db_path=tmp_path / "fii_test.sqlite")
    raw = _make_daily_ohlcv(80, seed=11, with_delivery=True)
    dates = [d.strftime("%Y-%m-%d") for d in raw.index]
    rng = np.random.default_rng(99)
    fii_rows = [
        {
            "trade_date": dt,
            "fii_net_cr": float(rng.normal(200.0, 1200.0)),
            "dii_net_cr": float(rng.normal(400.0, 900.0)),
        }
        for dt in dates
    ]
    # Inject extreme spike on the FINAL date T: must NOT leak into bar T (1-day lag!)
    fii_rows[-1]["fii_net_cr"] = 999999.0
    fii_store.upsert_flows(fii_rows)

    tech = TechnicalAnalysisEngine()
    enr = tech.compute_dataframe(raw)
    fe = FeatureEngineer(fii_dii_store=fii_store)
    feats_full = fe.build_features(enr)

    # Perturb future bars after bar k = 55 and verify bar 55 is bit-for-bit identical
    k = 55
    raw_mut = raw.copy()
    raw_mut.iloc[k + 1 :, raw_mut.columns.get_loc("close")] *= 1.35
    raw_mut.iloc[k + 1 :, raw_mut.columns.get_loc("delivery_pct")] = 99.0
    enr_mut = tech.compute_dataframe(raw_mut)
    feats_mut = fe.build_features(enr_mut)

    for col in (
        "delivery_pct",
        "delivery_pct_zscore_20d",
        "delivery_volume_ratio",
        "price_up_delivery_spike",
        "fii_net_zscore_5d",
        "fii_net_zscore_20d",
        "dii_net_zscore_5d",
        "dii_net_zscore_20d",
    ):
        assert np.isclose(float(feats_full[col].iloc[k]), float(feats_mut[col].iloc[k]), atol=1e-9), col

    # Verify bar T's fii_net_zscore_5d did NOT see the 999999.0 flow published on bar T itself
    fii_rows_neg = [dict(r) for r in fii_rows]
    fii_rows_neg[-1]["fii_net_cr"] = -999999.0
    fii_store2 = FIIDIIFlowStore(db_path=tmp_path / "fii_test2.sqlite")
    fii_store2.upsert_flows(fii_rows_neg)
    fe2 = FeatureEngineer(fii_dii_store=fii_store2)
    feats_neg = fe2.build_features(enr)
    assert np.isclose(
        float(feats_full["fii_net_zscore_5d"].iloc[-1]),
        float(feats_neg["fii_net_zscore_5d"].iloc[-1]),
        atol=1e-9,
    )


def test_cross_sectional_ranks_zero_leakage_and_parity(tmp_path):
    tech = TechnicalAnalysisEngine()
    fii_store = FIIDIIFlowStore(db_path=tmp_path / "fii_cs.sqlite")
    fe = FeatureEngineer(fii_dii_store=fii_store)

    panel = {}
    sectors = {"AAA": "IT", "BBB": "IT", "CCC": "Banking", "DDD": "Banking"}
    for i, sym in enumerate(sectors):
        panel[sym] = tech.compute_dataframe(_make_daily_ohlcv(80, seed=20 + i, with_delivery=True))

    cs_full = fe.enrich_cross_sectional_panel(panel, sectors)
    feats_aaa = fe.build_features(cs_full["AAA"])

    # Perturb future bars after index 60 for all symbols; bar 60 must be unchanged
    panel_mut = {}
    for sym, df in panel.items():
        d2 = df.copy()
        d2.iloc[61:, d2.columns.get_loc("close")] *= 0.6
        panel_mut[sym] = d2
    cs_mut = fe.enrich_cross_sectional_panel(panel_mut, sectors)
    feats_aaa_mut = fe.build_features(cs_mut["AAA"])

    for col in ("cross_sectional_mom_rank", "rel_vol_rank", "rel_ret_20d_vs_sector", "rel_ret_5d_vs_nifty"):
        assert np.isclose(float(feats_aaa[col].iloc[60]), float(feats_aaa_mut[col].iloc[60]), atol=1e-9), col

    # Training vs inference parity on CLEAN_FEATURE_COLUMNS
    X_train, _, _, _, X_latest = fe.prepare_supervised_dataset(
        cs_full["AAA"], horizon="short_term", feature_columns=CLEAN_FEATURE_COLUMNS
    )
    assert list(X_train.columns) == CLEAN_FEATURE_COLUMNS
    assert not X_train.isna().any().any()
    assert not X_latest.isna().any().any()
    assert np.allclose(
        X_latest[CLEAN_FEATURE_COLUMNS].to_numpy(dtype=float),
        feats_aaa[CLEAN_FEATURE_COLUMNS].iloc[[-1]].ffill().fillna(0.0).to_numpy(dtype=float),
        atol=1e-9,
    )


def test_intraday_and_missing_sources_graceful_fallback(tmp_path):
    idx_5m = pd.date_range("2026-12-15 09:15", periods=80, freq="5min", tz="Asia/Kolkata")
    df_5m = _make_daily_ohlcv(80, seed=5, with_delivery=True)
    df_5m.index = idx_5m
    enr_5m = TechnicalAnalysisEngine().compute_dataframe(df_5m)

    fii_store = FIIDIIFlowStore(db_path=tmp_path / "fii_empty.sqlite")
    fe = FeatureEngineer(fii_dii_store=fii_store)
    feats = fe.build_features(enr_5m)

    assert not feats.iloc[20:][CLEAN_FEATURE_COLUMNS].isna().any().any()
    assert not feats.iloc[20:][FEATURE_COLUMNS].isna().any().any()
    assert float(feats["delivery_pct"].abs().max()) == 0.0
    assert float(feats["fii_net_zscore_5d"].abs().max()) == 0.0
    assert float(feats["cross_sectional_mom_rank"].iloc[-1]) == 0.5
    assert float(feats["rel_vol_rank"].iloc[-1]) == 0.5


def test_feature_column_lists_have_no_duplicates_and_clean_drops_causal():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS))
    assert len(CLEAN_FEATURE_COLUMNS) == len(set(CLEAN_FEATURE_COLUMNS))
    assert not any(col.startswith("causal_") for col in CLEAN_FEATURE_COLUMNS)
    assert any(col.startswith("causal_") for col in FEATURE_COLUMNS)
