"""Tests for the remaining documented gaps: delivered-signal measurement from the
decision ledger, bounded Optuna search with a parameter-stability gate, and a real
return-correlation limit in the tiered scanner.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.engines.optimization.optimizer import SEARCH_SPACE, StrategyOptimizationEngine
from app.engines.screener.portfolio_constraints import apply_portfolio_constraints
from app.schemas.signal import HorizonType, RiskPlanOut, SignalAction, SignalOut
from app.services.decision_ledger import SignalDecisionLedgerService


# ------------------------------------------------------------------ helpers


def _signal(
    signal_id: str,
    action: SignalAction,
    *,
    reasons_pass=None,
    reasons_block=None,
    stage_trace=None,
    lifecycle_state=None,
) -> SignalOut:
    return SignalOut(
        signal_id=signal_id,
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=action,
        strategy_id="EMA_PULLBACK_PRO",
        strategy_name="EMA_PULLBACK_PRO",
        entry_type="PULLBACK",
        entry_quality_gates=[],
        blocking_reasons=list(reasons_block or []),
        confidence_score=72.0,
        composite_score=61.0,
        ml_probability=0.64,
        regime="STRONG_BULLISH_TREND",
        risk_plan=RiskPlanOut(
            approved=action == SignalAction.BUY,
            risk_reasons=list(reasons_block or []),
            risk_warnings=[],
            position_size_multiplier=1.0,
            strategy_id="EMA_PULLBACK_PRO",
            entry_price=1400.0,
            stop_loss=1350.0,
            target_1=1500.0,
            target_2=1550.0,
            risk_reward_ratio=2.0,
            expected_return_pct=7.14,
            suggested_quantity=20,
        ),
        rationale=["Test signal"],
        component_scores={"technical": 70.0},
        shap_drivers={},
        last_data_update="2026-12-01T15:30:00+05:30",
        is_delayed_data=False,
        data_freshness_label="LIVE",
        generated_at="2026-12-07T10:00:00+05:30",
        reasons_pass=list(reasons_pass or []),
        reasons_block=list(reasons_block or []),
        stage_trace=list(stage_trace or []),
        lifecycle_state=lifecycle_state,
    )


def _trend_df(bars: int = 160, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-06-01", periods=bars, freq="B", tz="UTC")
    closes = 1000.0 * np.cumprod(1.0 + rng.normal(0.0014, 0.011, size=bars))
    opens = closes * (1.0 + rng.normal(0.0, 0.003, size=bars))
    highs = np.maximum(opens, closes) * (1.0 + np.abs(rng.normal(0.004, 0.002, size=bars)))
    lows = np.minimum(opens, closes) * (1.0 - np.abs(rng.normal(0.004, 0.002, size=bars)))
    vols = rng.integers(800_000, 3_000_000, size=bars)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx
    )


def _item(symbol: str, sector: str, action: SignalAction = SignalAction.BUY) -> SimpleNamespace:
    return SimpleNamespace(symbol=symbol, sector=sector, action=action, ranking_score=50.0)


# ------------------------------------------------------------------ decision ledger


def test_ledger_records_arbitration_audit_and_aggregates_blocks(tmp_path: Path) -> None:
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")

    passed = _signal(
        "SIG-PASS",
        SignalAction.BUY,
        reasons_pass=["DATA_QUALITY: Freshness=LIVE; bars validated.", "HTF_BIAS: HTF bias BULLISH agrees with BULLISH."],
        stage_trace=[
            {"stage": "DATA_QUALITY", "passed": True, "skipped": False, "detail": "Freshness=LIVE"},
            {"stage": "HTF_BIAS", "passed": True, "skipped": False, "detail": "BULLISH agrees"},
        ],
        lifecycle_state="NEW",
    )
    blocked = _signal(
        "SIG-BLOCK",
        SignalAction.WAIT,
        reasons_block=["HTF_BIAS: HTF bias BEARISH does not confirm BULLISH."],
        stage_trace=[
            {"stage": "DATA_QUALITY", "passed": True, "skipped": False, "detail": "Freshness=LIVE"},
            {"stage": "HTF_BIAS", "passed": False, "skipped": False, "detail": "BEARISH does not confirm"},
            {"stage": "SETUP", "passed": False, "skipped": True, "detail": "Not evaluated: blocked at HTF_BIAS."},
        ],
        lifecycle_state="INVALIDATED",
    )
    ledger.record_decision(passed)
    ledger.record_decision(blocked)

    rows = {r["signal_id"]: r for r in ledger.list_entries(limit=10)}
    assert rows["SIG-PASS"]["arbitration"]["blocked_stage"] is None
    assert rows["SIG-PASS"]["arbitration"]["lifecycle_state"] == "NEW"
    assert rows["SIG-PASS"]["arbitration"]["disclaimer"]
    # The first non-skipped failing stage is the blocker, not a skipped stage below it.
    assert rows["SIG-BLOCK"]["arbitration"]["blocked_stage"] == "HTF_BIAS"
    assert rows["SIG-BLOCK"]["arbitration"]["stage_trace"][2]["skipped"] is True

    summary = ledger.get_arbitration_summary()
    assert summary["total_decisions"] == 2
    assert summary["delivered_directional"] == 1
    assert summary["wait_decisions"] == 1
    assert summary["delivery_rate_pct"] == 50.0
    assert summary["blocked_by_stage"] == {"HTF_BIAS": 1}
    assert summary["block_reason_counts"]["HTF_BIAS"] == 1
    assert summary["entries_with_arbitration_audit"] == 2
    assert ledger.get_health_summary()["arbitration"]["total_decisions"] == 2


# ------------------------------------------------------------------ optimizer limits


def test_optimizer_caps_trials_and_reports_parameter_stability(monkeypatch) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "OPTUNA_MAX_TRIALS", 4, raising=False)

    res = StrategyOptimizationEngine().optimize(_trend_df(160), n_trials=50, timeout_seconds=60)

    assert res["status"] == "completed"
    assert res["n_trials_requested"] == 50
    assert res["n_trials_capped"] == 4
    assert res["n_trials"] <= 4
    assert set(res["search_space"]) == set(SEARCH_SPACE)
    assert res["holdout"]["used_for_selection"] is False
    assert res["parameter_stability"]["evaluated"] is True
    assert "stable" in res["parameter_stability"]
    assert res["stability_passed"] == res["parameter_stability"]["stable"]


def test_optimizer_reports_insufficient_data_without_running_trials() -> None:
    res = StrategyOptimizationEngine().optimize(_trend_df(40), n_trials=5)
    assert res["status"] == "insufficient_data"
    assert res["parameter_stability"]["evaluated"] is False
    assert res["search_space"] == SEARCH_SPACE


# ------------------------------------------------------------------ correlation guard


def _closes(returns: np.ndarray, start: float = 100.0) -> pd.Series:
    idx = pd.date_range("2025-01-01", periods=len(returns), freq="B", tz="UTC")
    return pd.Series(start * np.cumprod(1.0 + returns), index=idx)


def test_correlation_guard_blocks_duplicate_exposure() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0005, 0.01, 80)
    twin = base + rng.normal(0.0, 0.0002, 80)  # near-identical returns
    independent = rng.normal(0.0005, 0.01, 80)

    items = [_item("AAA", "Banking"), _item("BBB", "IT"), _item("CCC", "Auto")]
    closes = {"AAA": _closes(base), "BBB": _closes(twin), "CCC": _closes(independent)}

    out = apply_portfolio_constraints(
        items,
        max_concurrent=10,
        max_per_sector=10,
        max_capital_at_risk_pct=100.0,
        risk_per_trade_pct=1.0,
        closes_by_symbol=closes,
        max_correlation=0.80,
    )
    kept = [i.symbol for i in out]
    assert "AAA" in kept
    assert "BBB" not in kept  # ~1.0 correlation with AAA
    assert "CCC" in kept


def test_correlation_guard_is_skipped_without_close_series() -> None:
    items = [_item("AAA", "Banking"), _item("BBB", "IT")]
    out = apply_portfolio_constraints(
        items, max_concurrent=10, max_per_sector=10, max_capital_at_risk_pct=100.0
    )
    assert [i.symbol for i in out] == ["AAA", "BBB"]
