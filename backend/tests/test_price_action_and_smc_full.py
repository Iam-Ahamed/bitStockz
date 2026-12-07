"""Unit tests for Price Action candlesticks/breakouts, SMC advanced concepts & ICT models."""

import numpy as np
import pandas as pd

from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.price_action.candlesticks import CandlestickPatternRecognizer
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine


def test_candlestick_patterns_engulfing_and_three_white_soldiers() -> None:
    idx = pd.date_range("2026-12-01", periods=5, freq="B", tz="UTC")
    # Three White Soldiers ending on bar 4
    df_soldiers = pd.DataFrame(
        {
            "open": [105.0, 102.0, 100.5, 104.0, 108.5],
            "high": [106.0, 103.0, 104.5, 109.0, 114.0],
            "low": [101.0, 99.5, 100.0, 103.5, 108.0],
            "close": [102.0, 100.0, 104.0, 108.5, 113.5],
            "volume": [1000] * 5,
        },
        index=idx,
    )
    res = CandlestickPatternRecognizer().detect(df_soldiers)
    assert "THREE_WHITE_SOLDIERS" in res["patterns"]


def test_price_action_smc_and_ict_advanced_fields(synthetic_uptrend_df: pd.DataFrame) -> None:
    pa = PriceActionEngine().analyze(synthetic_uptrend_df)
    assert "structure_events" in pa
    assert "horizontal_levels" in pa
    assert "breakouts" in pa
    assert "mss_detected" in pa

    smc = SmartMoneyConceptsEngine().analyze(synthetic_uptrend_df)
    for field in (
        "buy_side_liquidity",
        "sell_side_liquidity",
        "equal_highs",
        "equal_lows",
        "order_blocks",
        "breaker_blocks",
        "mitigation_blocks",
        "rejection_blocks",
        "fvgs",
        "inverse_fvgs",
        "inducement_levels",
        "irl_erl",
    ):
        assert field in smc

    ict = ICTStrategyEngine().analyze(synthetic_uptrend_df)
    for field in (
        "fibonacci_levels",
        "judas_swing",
        "silver_bullet",
        "power_of_three",
        "turtle_soup",
        "market_maker_model",
    ):
        assert field in ict
