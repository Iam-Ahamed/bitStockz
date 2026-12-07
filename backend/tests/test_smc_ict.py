"""Unit tests for SMC and ICT Strategy structural detection engines."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine


def test_smc_and_price_action_outputs(synthetic_uptrend_df: pd.DataFrame) -> None:
    pa = PriceActionEngine().analyze(synthetic_uptrend_df)
    smc = SmartMoneyConceptsEngine().analyze(synthetic_uptrend_df)

    assert "market_structure" in pa
    assert pa["nearest_support"] <= pa["nearest_resistance"]
    assert -100.0 <= pa["price_action_score"] <= 100.0

    assert "choch_detected" in smc
    assert -100.0 <= smc["smc_score"] <= 100.0


def test_ict_ist_killzone_windows() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    morning = datetime(2026, 12, 4, 10, 0, tzinfo=ist)  # Friday 10:00 IST
    closing = datetime(2026, 12, 4, 14, 15, tzinfo=ist)
    weekend = datetime(2026, 12, 5, 10, 0, tzinfo=ist)  # Saturday

    assert ICTStrategyEngine.detect_ist_killzone(morning) == "IST_MORNING_KILLZONE"
    assert ICTStrategyEngine.detect_ist_killzone(closing) == "IST_CLOSING_KILLZONE"
    assert ICTStrategyEngine.detect_ist_killzone(weekend) == "WEEKEND_INACTIVE"
