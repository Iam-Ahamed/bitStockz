"""Market Intelligence Engine uniting HMM/GMM/Kalman/GARCH/ChangePoint regime classification."""

from typing import Any, Dict

import pandas as pd

from app.engines.market_intelligence.regime_models import QuantitativeRegimeDetector


class MarketIntelligenceEngine:
    """Classifies broad & stock-level Indian equity market regime and risk appetite."""

    def __init__(self) -> None:
        self.regime_detector = QuantitativeRegimeDetector()

    def classify_regime(self, benchmark_enriched_df: pd.DataFrame) -> Dict[str, Any]:
        """Classify market regime via HMM, GMM, Kalman Filter, Change Points & GARCH(1,1)."""
        res = self.regime_detector.detect(benchmark_enriched_df)
        latest = benchmark_enriched_df.iloc[-1] if benchmark_enriched_df is not None and not benchmark_enriched_df.empty else None
        adx = float(latest.get("adx_14", 18.0)) if latest is not None else 0.0
        return {
            "regime": res["regime"],
            "volatility_annualized_pct": res["volatility_annualized_pct"],
            "trend_strength_adx": round(adx, 2),
            "risk_appetite_score": res["regime_score"],
            "garch_forecast": res["garch_forecast"],
            "kalman": res["kalman"],
            "hmm_gmm": res["hmm_gmm"],
            "changepoints": res["changepoints"],
            "priors": res.get("priors", {"tree": 1.0, "linear": 1.0, "sequence": 1.0}),
            "notes": res["notes"],
        }
