"""Unit tests for RiskManagementEngine capital protection and sizing rules."""

from app.engines.risk.manager import RiskManagementEngine
from app.schemas.signal import HorizonType, SignalAction


def test_risk_plan_approves_valid_short_term_buy() -> None:
    engine = RiskManagementEngine()
    plan = engine.build_risk_plan(
        action=SignalAction.BUY,
        entry_price=2500.0,
        atr_14=32.0,
        horizon=HorizonType.SHORT_TERM,
        nearest_support=2440.0,
        nearest_resistance=2620.0,
        capital_inr=1_000_000.0,
    )

    assert plan.approved is True
    assert plan.stop_loss is not None and plan.stop_loss < 2500.0
    assert plan.target_1 is not None and plan.target_1 > 2500.0
    assert plan.risk_reward_ratio is not None and plan.risk_reward_ratio >= 1.5
    assert plan.suggested_quantity > 0
    assert plan.max_loss_inr <= 10_000.0  # 1% max risk of 10L capital


def test_risk_plan_preserves_capital_on_wait() -> None:
    engine = RiskManagementEngine()
    plan = engine.build_risk_plan(
        action=SignalAction.WAIT,
        entry_price=2500.0,
        atr_14=32.0,
        horizon=HorizonType.SHORT_TERM,
    )
    assert plan.approved is False
    assert plan.suggested_quantity == 0
