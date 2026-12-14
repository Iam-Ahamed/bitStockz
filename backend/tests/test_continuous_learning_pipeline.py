"""Focused tests for the durable continuous-learning pipeline, mature labels & challenger gates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.engines.ml.model_manager import ModelManager, POOLED_SYMBOL
from app.engines.ml.predictor import MLPredictionEngine
from app.services.mlops_prediction_store import (
    MLOpsPredictionStore,
    compute_feature_ref,
    filter_completed_future_bars,
)
from app.services.mlops_service import (
    ContinuousLearningService,
    evaluate_challenger_gates,
)


def _make_ohlcv(start: str, periods: int = 20, seed: int = 7, drift: float = 0.001) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=periods, freq="B", tz="UTC")
    rets = rng.normal(loc=drift, scale=0.012, size=periods)
    closes = 1000.0 * np.cumprod(1.0 + rets)
    opens = closes * (1.0 + rng.normal(0.0, 0.002, size=periods))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.006, 0.002, size=periods)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.006, 0.002, size=periods)))
    vols = rng.integers(500_000, 3_000_000, size=periods)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=idx,
    )


def _make_store(tmp_path: Path) -> MLOpsPredictionStore:
    db_file = tmp_path / "mlops_test.db"
    return MLOpsPredictionStore(database_url=f"sqlite:///{db_file}", auto_create_schema=True)


def test_idempotent_opportunity_logging_includes_idea_wait_and_unavailable(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    feat = {"rsi_14": 54.2, "adx_14": 22.1, "rel_volume": 1.3}

    rec1, created1 = store.record_opportunity(
        symbol="INFY",
        exchange="NSE",
        horizon="short_term",
        bar_timestamp_iso="2026-11-02T09:30:00+00:00",
        entry_price=1500.0,
        bullish_prob=None,  # unavailable model must NOT fabricate 0.5
        model_version="unavailable",
        model_scope="unavailable",
        regime="SIDEWAYS_MARKET",
        sector="IT",
        decision_tier="WAIT",
        action="WAIT",
        gate_results={"rr_gate": {"passed": False, "reason": "R:R too low"}},
        feature_snapshot=feat,
    )
    assert created1 is True
    assert rec1 is not None
    assert rec1["bullish_prob"] is None
    assert rec1["predicted_direction"] == "UNAVAILABLE"
    assert rec1["action"] == "WAIT"
    assert rec1["feature_ref"] == compute_feature_ref(feat)

    # Duplicate write for identical key must be idempotent
    rec2, created2 = store.record_opportunity(
        symbol="INFY",
        exchange="NSE",
        horizon="short_term",
        bar_timestamp_iso="2026-11-02T09:30:00+00:00",
        entry_price=1500.0,
        bullish_prob=None,
        model_version="unavailable",
        model_scope="unavailable",
        regime="SIDEWAYS_MARKET",
        sector="IT",
        decision_tier="WAIT",
        action="WAIT",
        feature_snapshot=feat,
    )
    assert created2 is False
    assert rec2 is not None and rec2["prediction_id"] == rec1["prediction_id"]

    # IDEA row with valid probability
    rec3, created3 = store.record_opportunity(
        symbol="TCS",
        exchange="NSE",
        horizon="short_term",
        bar_timestamp_iso="2026-11-02T09:30:00+00:00",
        entry_price=3800.0,
        bullish_prob=0.61,
        base_rate=0.52,
        model_version="v1",
        model_scope="pooled",
        regime="WEAK_BULLISH_TREND",
        sector="IT",
        decision_tier="IDEA",
        action="WAIT",
    )
    assert created3 is True
    assert rec3 is not None and rec3["decision_tier"] == "IDEA"

    summary = store.get_coverage_and_breakdowns()
    assert summary["coverage"]["total_predictions"] == 2
    assert summary["coverage"]["unique_symbols"] == 2
    assert summary["coverage"]["pending_count"] == 2
    assert summary["coverage"]["unavailable_model_count"] == 1
    assert summary["coverage"]["idea_or_wait_count"] == 2
    store.dispose()


def test_mature_label_prevents_premature_leakage_duplicates_and_applies_indian_costs(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    pred_ts = "2026-11-02T00:00:00+00:00"
    store.record_opportunity(
        symbol="RELIANCE",
        horizon="short_term",  # 5 trading bars required
        bar_timestamp_iso=pred_ts,
        entry_price=100.0,
        bullish_prob=0.65,
        model_version="v1",
        model_scope="pooled",
        stop_loss=95.0,
        target_1=108.0,
        action="BUY",
        decision_tier="BUY",
    )

    # Only 3 future bars -> MUST remain pending (no premature label)
    idx_short = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"], utc=True)
    df_short = pd.DataFrame(
        {"open": [100, 101, 102, 103], "high": [101, 102, 103, 104], "low": [99, 100, 101, 102], "close": [100, 101, 102, 103], "volume": [1000] * 4},
        index=idx_short,
    )
    res_immature = store.label_mature_predictions(
        df_by_symbol={"RELIANCE": df_short},
        now_utc=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc),
    )
    assert res_immature["newly_labeled"] == 0
    assert res_immature["pending_incomplete_horizon"] == 1

    # 6 future bars including an incomplete "today" bar -> still verify strictly completed bars;
    # bar 2 touches BOTH stop (94) and target (109), so conservative ordering must pick STOP_LOSS.
    idx_full = pd.to_datetime(
        ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"],
        utc=True,
    )
    df_full = pd.DataFrame(
        {
            "open": [100, 100, 100, 100, 100, 100, 100],
            "high": [120, 101, 109, 102, 102, 102, 102],  # bar 0 (same bar) has high=120 -> MUST be ignored!
            "low": [80, 99, 94, 99, 99, 99, 99],        # bar 2 hits both stop=95 and target=108
            "close": [100, 101, 101, 101, 101, 101, 101],
            "volume": [10000] * 7,
        },
        index=idx_full,
    )
    res_mature = store.label_mature_predictions(
        df_by_symbol={"RELIANCE": df_full},
        now_utc=datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc),
    )
    assert res_mature["newly_labeled"] == 1

    rows = store.list_predictions(symbol="RELIANCE")
    assert len(rows) == 1
    r = rows[0]
    assert r["status"] == "MATURE"
    assert r["outcome_status"] == "STOP_LOSS"
    assert r["gross_return_pct"] == pytest.approx(-5.0, abs=0.01)
    assert r["cost_bps"] > 0.0
    assert r["net_return_pct"] < r["gross_return_pct"]

    # Re-running labeling must NOT duplicate or overwrite mature label
    res_again = store.label_mature_predictions(
        df_by_symbol={"RELIANCE": df_full},
        now_utc=datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc),
    )
    assert res_again["newly_labeled"] == 0
    assert res_again["total_mature"] == 1

    # Incomplete current-session daily bar is filtered out (at 10:00 IST on 2026-11-10)
    future_only = filter_completed_future_bars(
        df_full,
        datetime(2026, 11, 2, 0, 0, tzinfo=timezone.utc),
        "1d",
        datetime(2026, 11, 10, 4, 30, tzinfo=timezone.utc),  # 10:00 IST, before 15:35 close
    )
    assert pd.Timestamp("2026-11-10", tz="UTC") not in future_only.index
    store.dispose()


def test_challenger_gates_reject_and_promote_cleanly() -> None:
    # Weak challenger fails multiple explicit gates
    weak = {
        "samples": 60,
        "validation_roc_auc": 0.49,
        "brier_score": 0.29,
        "expected_calibration_error": 0.22,
        "net_expectancy_pct": -0.35,
        "max_drawdown_pct": 32.0,
    }
    weak_res = evaluate_challenger_gates(weak)
    assert weak_res["passed"] is False
    assert set(weak_res["failed_gates"]) == {
        "min_samples",
        "min_oof_auc",
        "max_brier",
        "max_ece",
        "min_net_expectancy_pct",
        "max_drawdown_pct",
    }

    # Strong challenger beating champion passes all gates
    strong = {
        "samples": 240,
        "validation_roc_auc": 0.58,
        "brier_score": 0.23,
        "expected_calibration_error": 0.06,
        "net_expectancy_pct": 0.42,
        "max_drawdown_pct": 9.5,
    }
    champion = {
        "samples": 200,
        "validation_roc_auc": 0.55,
        "brier_score": 0.24,
        "expected_calibration_error": 0.08,
        "net_expectancy_pct": 0.20,
        "max_drawdown_pct": 12.0,
    }
    pass_res = evaluate_challenger_gates(strong, champion)
    assert pass_res["passed"] is True
    assert pass_res["failed_gates"] == []


def test_model_manager_no_auto_promote_and_rollback_to_previous(tmp_path: Path) -> None:
    mm = ModelManager(artifacts_root=tmp_path)
    dummy_df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})

    # Unready model with auto_promote_if_empty=False must NOT become active
    mm.save_and_track(
        symbol=POOLED_SYMBOL,
        horizon="short_term",
        model_bundle={"models": {}},
        metrics={"validation_roc_auc": 0.48, "brier_score": 0.28},
        feature_importance={},
        baseline_features=dummy_df,
        params={},
        production_ready=False,
        auto_promote_if_empty=False,
    )
    assert mm.list_versions(POOLED_SYMBOL, "short_term")["active_version"] is None

    # Save v2 & promote, then save v3 & promote -> rollback_to_previous restores v2
    v2 = mm.save_and_track(
        symbol=POOLED_SYMBOL,
        horizon="short_term",
        model_bundle={"models": {"m": 1}},
        metrics={"validation_roc_auc": 0.55, "brier_score": 0.24},
        feature_importance={},
        baseline_features=dummy_df,
        params={},
        production_ready=True,
        auto_promote_if_empty=False,
    )
    v3 = mm.save_and_track(
        symbol=POOLED_SYMBOL,
        horizon="short_term",
        model_bundle={"models": {"m": 2}},
        metrics={"validation_roc_auc": 0.58, "brier_score": 0.23},
        feature_importance={},
        baseline_features=dummy_df,
        params={},
        production_ready=True,
        auto_promote_if_empty=False,
    )
    listing = mm.list_versions(POOLED_SYMBOL, "short_term")
    assert listing["active_version"] == v3["version"]
    assert listing["previous_active_version"] == v2["version"]

    rb = mm.rollback_to_previous(POOLED_SYMBOL, "short_term")
    assert rb["rolled_back_to"] == v2["version"]
    assert mm.list_versions(POOLED_SYMBOL, "short_term")["active_version"] == v2["version"]


def test_scan_time_inference_never_trains_and_uses_unavailable_fallback(tmp_path: Path) -> None:
    df = _make_ohlcv("2025-01-01", periods=160, seed=11)
    mm = ModelManager(artifacts_root=tmp_path)
    engine = MLPredictionEngine(model_manager=mm)

    out = engine.predict_next(
        enriched_df=engine.feature_engineer.build_features(df).join(df, how="inner") if False else df,
        horizon="short_term",
        symbol="UNSEEN_SYM",
        use_saved_model=True,
        fast_screener_mode=True,
    )
    assert out["status"] == "inference_unavailable"
    assert out["inference_source"] == "unavailable"
    assert out["model_version"] == "unavailable"
    assert out["model_scope"] == "unavailable"
    assert out["bullish_probability"] is None


def test_universe_resolution_replaces_hardcoded_four_symbols_and_insufficient_data_safe(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    svc = ContinuousLearningService(
        state_path=tmp_path / "mlops_state.json",
        artifacts_root=tmp_path,
        prediction_store=store,
    )
    universe = svc.resolve_universe_symbols(universe="NIFTY50", max_symbols=25)
    assert len(universe) > 4

    # Insufficient data skips cleanly without promoting or crashing
    tiny_res = svc.train_and_evaluate_pooled_horizon(
        horizon="short_term",
        symbols=["SYM1", "SYM2", "SYM3"],
        df_by_symbol={"SYM1": _make_ohlcv("2026-01-01", periods=20, seed=1)},
    )
    assert tiny_res["deployed"] is False
    assert tiny_res["status"].startswith("SKIPPED_")
    store.dispose()
