"""Tests for all 10 combination strategies, StrategyRegistry plugin extensibility & reproducibility."""

from typing import Optional

import pandas as pd

from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.strategies.base import BaseStrategy, StrategyContext, StrategySetup
from app.engines.strategies.registry import StrategyRegistry
from app.engines.technical.indicators import TechnicalAnalysisEngine


def _build_ctx(df: pd.DataFrame) -> StrategyContext:
    tech_eng = TechnicalAnalysisEngine()
    enriched = tech_eng.compute_dataframe(df, benchmark_df=df)
    return StrategyContext(
        symbol="RELIANCE",
        timeframe="1d",
        enriched_df=enriched,
        technical=tech_eng.summarize(enriched),
        price_action=PriceActionEngine().analyze(enriched),
        smc=SmartMoneyConceptsEngine().analyze(enriched),
        ict=ICTStrategyEngine().analyze(enriched),
        htf_bias="BULLISH",
    )


def test_ten_strategies_registered_and_reproducible(synthetic_uptrend_df: pd.DataFrame) -> None:
    registry = StrategyRegistry()
    assert len(registry.list_strategy_names(horizon="general")) == 10
    assert len(registry.list_strategy_names()) == 52

    ctx1 = _build_ctx(synthetic_uptrend_df)
    ctx2 = _build_ctx(synthetic_uptrend_df)

    out1 = registry.evaluate_all(ctx1, horizon="general")
    out2 = registry.evaluate_all(ctx2, horizon="general")

    # Exact deterministic reproducibility on identical historical data
    assert [s.__dict__ for s in out1["confirmed"]] == [s.__dict__ for s in out2["confirmed"]]
    assert [s.__dict__ for s in out1["unconfirmed"]] == [s.__dict__ for s in out2["unconfirmed"]]

    for setup in out1["confirmed"]:
        assert setup.confirmed is True
        assert setup.detection_timestamp
        assert setup.stop_loss_reference > 0
        assert setup.target_reference > 0
        assert "win_rate_pct" in setup.historical_performance


def test_strategy_registry_accepts_custom_plugin(synthetic_uptrend_df: pd.DataFrame) -> None:
    class CustomDummyStrategy(BaseStrategy):
        strategy_name = "CUSTOM_TEST_PLUGIN"

        def signal_series(self, ctx: StrategyContext) -> pd.Series:
            return pd.Series(1, index=ctx.enriched_df.index)

        def evaluate(self, ctx: StrategyContext) -> Optional[StrategySetup]:
            return StrategySetup(
                strategy_name=self.strategy_name,
                detection_timestamp=ctx.enriched_df.index[-1].isoformat(),
                timeframe=ctx.timeframe,
                direction="BULLISH",
                confirmed=True,
                confidence_score=80.0,
                entry_condition="Custom rule",
                entry_price=float(ctx.technical["close"]),
                invalidating_condition="Custom stop",
                stop_loss_reference=900.0,
                target_reference=1500.0,
                target_2_reference=1600.0,
                volume_confirmation=True,
                higher_timeframe_confirmation=True,
                historical_performance={"trades": 5, "win_rate_pct": 60.0, "avg_return_pct": 2.1, "profit_factor": 1.8},
            )

    registry = StrategyRegistry()
    registry.register(CustomDummyStrategy())
    assert "CUSTOM_TEST_PLUGIN" in registry.list_strategy_names()
    res = registry.evaluate_all(_build_ctx(synthetic_uptrend_df))
    assert any(s.strategy_name == "CUSTOM_TEST_PLUGIN" for s in res["confirmed"])
