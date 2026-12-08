"""Dynamic Strategy Selector choosing the highest-fit validated strategy per stock & regime."""

from typing import Any, Dict, List, Optional, Tuple

from app.core.config import get_settings
from app.engines.strategies.base import StrategyContext, StrategySetup


class DynamicStrategySelector:
    """Selects optimal validated strategy given regime, volatility, sector, MTF, liquidity & history."""

    TREND_KEYWORDS = ("TREND", "EMA", "SUPERTREND", "BOS", "MINERVINI", "CANSLIM", "52W", "RELATIVE_STRENGTH", "PULLBACK")
    BREAKOUT_KEYWORDS = ("BREAKOUT", "ORB", "VCP", "DARVAS", "CUP", "NR7", "SQUEEZE", "CPR")
    REVERSAL_SWEEP_KEYWORDS = ("SWEEP", "REVERSAL", "SPRING", "DIVERGENCE", "SILVER_BULLET", "RECLAIM", "FVG", "ORDER_BLOCK")

    @classmethod
    def _regime_fit(cls, strategy_name: str, regime: str, direction: str) -> float:
        name = strategy_name.upper()
        is_trend = any(k in name for k in cls.TREND_KEYWORDS)
        is_breakout = any(k in name for k in cls.BREAKOUT_KEYWORDS)
        is_rev = any(k in name for k in cls.REVERSAL_SWEEP_KEYWORDS)

        if regime in ("STRONG_BULLISH_TREND", "STRONG_BEARISH_TREND"):
            if (regime.startswith("STRONG_BULLISH") and direction == "BULLISH") or (
                regime.startswith("STRONG_BEARISH") and direction == "BEARISH"
            ):
                return 16.0 if is_trend else (12.0 if is_breakout else 6.0)
            return -12.0
        if regime in ("WEAK_BULLISH_TREND", "WEAK_BEARISH_TREND"):
            return 10.0 if (is_trend or is_rev) else 6.0
        if regime in ("SIDEWAYS_MARKET", "LOW_VOLATILITY_MARKET"):
            if is_rev:
                return 14.0
            if "NR7" in name or "SQUEEZE" in name or "VCP" in name:
                return 12.0
            return -4.0 if is_trend else 4.0
        if regime in ("HIGH_VOLATILITY_MARKET", "UNUSUAL_MARKET_CONDITIONS"):
            return -10.0 if is_breakout else (6.0 if "SWEEP" in name else 0.0)
        return 4.0

    def score_and_select(
        self,
        confirmed_setups: List[StrategySetup],
        ctx: StrategyContext,
        mtf_score: float = 0.0,
    ) -> Tuple[Optional[StrategySetup], List[StrategySetup], List[str]]:
        """Score confirmed setups across 7 dynamic criteria and return (best, ranked, rationale)."""
        if not confirmed_setups:
            return (
                None,
                [],
                [f"No validated {ctx.horizon} setups passed regime, liquidity, and risk confirmation filters."],
            )

        atr_pct = float(ctx.technical.get("atr_pct", 1.5))
        scored: List[StrategySetup] = []

        for s in confirmed_setups:
            # 1. Base reliability & volume confirmation
            score = s.confidence_score * 0.45
            if s.volume_confirmation:
                score += 8.0
            if s.higher_timeframe_confirmation:
                score += 10.0

            # 2. Regime fit
            score += self._regime_fit(s.strategy_name, ctx.market_regime, s.direction)

            # 3. Volatility fit
            if atr_pct <= 4.5:
                score += 6.0
            else:
                score -= 6.0

            # 4. Sector strength & MTF weighted alignment
            if s.direction == "BULLISH" and ctx.sector_momentum_pct > 0:
                score += min(8.0, ctx.sector_momentum_pct * 2.0)
            elif s.direction == "BEARISH" and ctx.sector_momentum_pct < 0:
                score += min(8.0, abs(ctx.sector_momentum_pct) * 2.0)

            if (s.direction == "BULLISH" and mtf_score > 15) or (s.direction == "BEARISH" and mtf_score < -15):
                score += 8.0

            # 5. Historical strategy performance
            hp = s.historical_performance or {}
            trades = int(hp.get("trades", 0))
            win_rate = float(hp.get("win_rate_pct", 0.0))
            pf = float(hp.get("profit_factor", 0.0))
            if trades >= 3:
                score += (win_rate - 45.0) * 0.35
                score += min(10.0, max(-5.0, (pf - 1.0) * 6.0))

            # 6. Risk/reward & liquidity / execution feasibility
            score += min(10.0, max(0.0, (s.risk_reward_ratio - 1.4) * 8.0))
            if s.execution_feasibility and s.execution_feasibility.get("feasible"):
                score += 6.0
            if s.short_term_evaluation and s.short_term_evaluation.get("validated"):
                score += 8.0

            s.selection_score = round(score, 2)
            scored.append(s)

        ranked = sorted(scored, key=lambda x: x.selection_score, reverse=True)
        best = ranked[0]
        hp_best = best.historical_performance or {}
        best_trades = int(hp_best.get("trades", 0) or 0)
        min_tr = int(get_settings().MIN_STRATEGY_TRADES)
        if best_trades >= min_tr:
            edge_line = (
                f"Historical edge: {hp_best.get('win_rate_pct', 0)}% win "
                f"(95% Wilson {hp_best.get('wilson_lower_pct', 0)}%–{hp_best.get('wilson_upper_pct', 0)}%) "
                f"across {best_trades} causal trades (PF={hp_best.get('profit_factor', 0)})."
            )
        else:
            edge_line = f"Historical sample: {best_trades} trades (< {min_tr} minimum; win-rate hidden)."

        rationale = [
            f"Selected {best.strategy_name} ({best.direction}, horizon={best.horizon}) with selection score {best.selection_score:.1f}.",
            f"Regime={ctx.market_regime} | ATR%={atr_pct:.2f}% | Sector Mom={ctx.sector_momentum_pct:+.2f}% | MTF Weighted={mtf_score:+.1f}.",
            edge_line,
        ]
        if best.short_term_evaluation:
            rationale.append(
                f"Short-term validation: Target +{best.short_term_evaluation['potential_return_pct']}% | P(target)={best.short_term_evaluation['target_probability']:.1%} | Turnover ₹{best.short_term_evaluation['avg_daily_turnover_cr']}Cr."
            )
        if best.execution_feasibility:
            rationale.append(
                f"Scalping execution: Friction={best.execution_feasibility['total_friction_bps']}bps | Net edge={best.execution_feasibility['net_edge_bps']}bps."
            )

        return best, ranked, rationale
