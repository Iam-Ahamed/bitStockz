from datetime import datetime, timezone

from app.schemas.common import HorizonType, SignalAction
from app.schemas.screener import ScreenerItem
from app.schemas.signal import RiskPlanOut, SignalOut
from app.services.decision_ledger import SignalDecisionLedgerService


def test_signal_out_and_screener_item_accept_evidence_context_fields() -> None:
    rp = RiskPlanOut(
        entry_price=100.0,
        stop_loss=95.0,
        target_1=108.0,
        target_2=112.0,
        target_3=116.0,
        risk_reward_ratio=1.6,
        expected_return_pct=8.0,
        suggested_quantity=10,
        capital_allocation_inr=1000.0,
        max_loss_inr=50.0,
        approved=True,
    )
    sig = SignalOut(
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        confidence_score=65.0,
        composite_score=40.0,
        evidence_sample_size=24,
        evidence_ci_low_pct=38.2,
        evidence_ci_high_pct=74.9,
        regime="SIDEWAYS_MARKET",
        risk_plan=rp,
        rationale=["test"],
        component_scores={"technical": 50.0},
        shap_drivers={},
        generated_at=datetime.now(timezone.utc),
    )
    assert sig.evidence_sample_size == 24
    assert sig.evidence_ci_low_pct == 38.2
    assert sig.evidence_ci_high_pct == 74.9

    item = ScreenerItem(
        signal_id="sig-1",
        symbol="RELIANCE",
        name="Reliance Industries",
        exchange="NSE",
        last_price=100.0,
        change_pct=1.0,
        action=SignalAction.BUY,
        horizon=HorizonType.SHORT_TERM,
        strategy_name="ST_TEST",
        quality_level="High-quality setup",
        ranking_score=70.0,
        confidence_score=65.0,
        composite_score=40.0,
        entry_price=100.0,
        expected_holding_period="2-5 days",
        evidence_sample_size=24,
        evidence_ci_low_pct=38.2,
        evidence_ci_high_pct=74.9,
        regime="SIDEWAYS_MARKET",
        mtf_alignment_summary="Aligned",
        primary_driver="test",
        created_at="2026-01-01T00:00:00Z",
        last_data_update="2026-01-01T00:00:00Z",
        expires_at="2026-01-02T00:00:00Z",
        invalidation_condition="Close < 95",
    )
    assert item.evidence_sample_size == 24


def test_decision_ledger_evidence_context_returns_wilson_ci(tmp_path) -> None:
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    ledger._save(
        {
            "entries": [],
            "rolling_outcome_analytics": {
                "windows": {
                    "60d": {
                        "by_strategy_regime": [
                            {
                                "horizon": "short_term",
                                "strategy_name": "ST_TEST",
                                "regime": "SIDEWAYS_MARKET",
                                "resolved_trades": 20,
                                "win_rate_pct": 55.0,
                            }
                        ]
                    }
                }
            },
        }
    )
    n, lo, hi = ledger.get_strategy_evidence_context("short_term", "ST_TEST", "SIDEWAYS_MARKET")
    assert n == 20
    assert lo is not None and hi is not None
    assert 0.0 <= lo < 55.0 < hi <= 100.0
