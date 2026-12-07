"""Unit tests for SignalGenerationEngine and BacktestingEngine."""

import pandas as pd

from app.engines.backtesting.engine import BacktestingEngine
from app.engines.ict.ict_strategy import ICTStrategyEngine
from app.engines.ml.predictor import MLPredictionEngine
from app.engines.mtf.analyzer import MultiTimeframeEngine
from app.engines.price_action.detector import PriceActionEngine
from app.engines.signals.generator import SignalGenerationEngine
from app.engines.smc.smart_money import SmartMoneyConceptsEngine
from app.engines.technical.indicators import TechnicalAnalysisEngine
from app.schemas.signal import HorizonType, SignalAction


def test_end_to_end_signal_and_backtest_pipeline(synthetic_uptrend_df: pd.DataFrame) -> None:
    tech_engine = TechnicalAnalysisEngine()
    enriched = tech_engine.compute_dataframe(synthetic_uptrend_df)
    tech = tech_engine.summarize(enriched)
    pa = PriceActionEngine().analyze(enriched)
    smc = SmartMoneyConceptsEngine().analyze(enriched)
    ict = ICTStrategyEngine().analyze(enriched)
    mtf = MultiTimeframeEngine(tech_engine).evaluate({"1d": synthetic_uptrend_df})
    ml = MLPredictionEngine().predict_next(enriched, horizon="short_term")

    sig = SignalGenerationEngine().generate(
        symbol="RELIANCE",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        regime="BULL_TRENDING",
        technical=tech,
        price_action=pa,
        smc=smc,
        ict=ict,
        mtf=mtf,
        ml=ml,
    )

    assert sig.action in (SignalAction.BUY, SignalAction.SELL, SignalAction.WAIT)
    assert 0.0 <= sig.confidence_score <= 100.0
    assert len(sig.rationale) >= 3

    bt = BacktestingEngine(tech_engine).run_ema_momentum_backtest(synthetic_uptrend_df)
    assert bt["bars_evaluated"] == len(synthetic_uptrend_df)
    assert bt["max_drawdown_pct"] >= 0.0
