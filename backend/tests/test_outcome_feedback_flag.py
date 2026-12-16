from app.core.config import get_settings
from app.services.decision_ledger import SignalDecisionLedgerService


def _seed_ledger(tmp_path, resolved_trades: int):
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    ledger._save(
        {
            "entries": [],
            "rolling_outcome_analytics": {
                "windows": {
                    "30d": {
                        "by_strategy_regime": [
                            {
                                "horizon": "short_term",
                                "strategy_name": "ST_TEST",
                                "regime": "SIDEWAYS_MARKET",
                                "resolved_trades": resolved_trades,
                                "win_rate_pct": 25.0,
                                "expectancy_pct": -1.5,
                            }
                        ]
                    }
                }
            },
        }
    )
    return ledger


def test_outcome_feedback_multiplier_disabled_by_default(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OUTCOME_FEEDBACK_MULTIPLIER_ENABLED", raising=False)
    get_settings.cache_clear()
    ledger = _seed_ledger(tmp_path, resolved_trades=50)

    mult, reason = ledger.get_strategy_feedback_multiplier("short_term", "ST_TEST", "SIDEWAYS_MARKET")
    assert mult == 1.0
    assert reason == "disabled"


def test_outcome_feedback_multiplier_respects_min_samples_when_enabled(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OUTCOME_FEEDBACK_MULTIPLIER_ENABLED", "true")
    monkeypatch.setenv("OUTCOME_FEEDBACK_MIN_SAMPLES", "20")
    get_settings.cache_clear()

    ledger_small = _seed_ledger(tmp_path / "small", resolved_trades=10)
    mult_small, reason_small = ledger_small.get_strategy_feedback_multiplier(
        "short_term", "ST_TEST", "SIDEWAYS_MARKET"
    )
    assert mult_small == 1.0
    assert reason_small == "neutral"

    ledger_large = _seed_ledger(tmp_path / "large", resolved_trades=25)
    mult_large, _ = ledger_large.get_strategy_feedback_multiplier(
        "short_term", "ST_TEST", "SIDEWAYS_MARKET"
    )
    assert mult_large == 0.70
