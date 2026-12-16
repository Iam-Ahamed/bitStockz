"""Universe Selection & Hard Stock Eligibility Filter for Automated Scanning."""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from app.engines.data_ingestion.universe import InstrumentMasterRegistry, UniverseInstrument
from app.engines.data_ingestion.validator import ValidationReport
from app.engines.strategies.scalping import ScalpingExecutionAnalyzer


@dataclass
class EligibilityResult:
    eligible: bool
    reason: Optional[str] = None
    avg_daily_turnover_cr: float = 0.0
    estimated_spread_bps: float = 0.0


class StockEligibilityFilter:
    """Filters out illiquid, wide-spread, insufficient-history, suspended, or circuit-locked stocks."""

    RESTRICTED_SURVEILLANCE = {"GSM_STAGE_2", "GSM_STAGE_3", "GSM_STAGE_4", "ASM_STAGE_4", "SUSPENDED"}

    @staticmethod
    def select_universe(
        registry: InstrumentMasterRegistry,
        universe_preset: str = "ALL",
        custom_symbols: Optional[List[str]] = None,
    ) -> List[UniverseInstrument]:
        """Select eligible equity instruments by preset (NIFTY50..500, MIDCAP, SMALLCAP, BSE) or custom watchlist."""
        if custom_symbols:
            return [registry.get(s.strip(), "NSE") for s in custom_symbols if s.strip()]

        preset = universe_preset.upper()
        equities = [u for u in registry.list_all() if u.instrument_type == "EQUITY"]

        if preset in ("NIFTY50", "NIFTY100", "NIFTY200", "NIFTY500"):
            return [u for u in equities if preset in u.index_memberships]
        if preset == "NIFTY300":
            nifty200 = [u for u in equities if "NIFTY200" in u.index_memberships]
            seen = {u.symbol for u in nifty200}
            nifty500_extra = [
                u for u in equities if "NIFTY500" in u.index_memberships and u.symbol not in seen
            ]
            return (nifty200 + nifty500_extra)[:300]
        if preset == "MIDCAP":
            return [u for u in equities if u.market_cap_tier == "MID_CAP" or "NIFTYMIDCAP150" in u.index_memberships]
        if preset == "SMALLCAP":
            return [u for u in equities if u.market_cap_tier == "SMALL_CAP" or "NIFTYSMALLCAP250" in u.index_memberships]
        if preset == "BSE":
            return [u for u in equities if u.exchange.upper() == "BSE"]
        return equities

    @classmethod
    def check_eligibility(
        cls,
        inst: UniverseInstrument,
        report: ValidationReport,
        horizon: str = "short_term",
        min_bars: int = 30,
        min_turnover_cr: float = 1.0,
        max_spread_bps: float = 35.0,
    ) -> EligibilityResult:
        """Apply strict pre-ranking liquidity, data, restriction, circuit & execution checks."""
        if inst.is_suspended:
            return EligibilityResult(False, "Suspended security.")
        if inst.surveillance_tier.upper() in cls.RESTRICTED_SURVEILLANCE:
            return EligibilityResult(False, f"Restricted surveillance tier: {inst.surveillance_tier}.")
        if inst.circuit_limit_pct is not None and inst.circuit_limit_pct <= 2.0:
            return EligibilityResult(False, f"Tight {inst.circuit_limit_pct}% circuit band.")

        if not report.passed or report.cleaned_df.empty or len(report.cleaned_df) < min_bars:
            return EligibilityResult(False, f"Inadequate validated historical data (<{min_bars} bars).")
        if report.is_stale:
            return EligibilityResult(False, f"Stale market data: {report.stale_reason or 'stale feed'}.")

        df = report.cleaned_df
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        vols = df["volume"].to_numpy(dtype=float)

        last_close = float(closes[-1])
        avg_turnover_cr = float(np.mean(closes[-20:] * vols[-20:])) / 1e7
        if avg_turnover_cr < min_turnover_cr and np.mean(vols[-20:]) < 25_000:
            return EligibilityResult(
                False,
                f"Illiquid equity (avg turnover ₹{avg_turnover_cr:.2f} Cr < ₹{min_turnover_cr:.2f} Cr).",
                avg_daily_turnover_cr=round(avg_turnover_cr, 2),
            )

        # Problematic circuit lock check on latest bar (zero range + >= 4.5% gap/move)
        if len(closes) >= 2:
            pct_chg = abs((closes[-1] / max(closes[-2], 1e-6)) - 1.0) * 100.0
            bar_rng = highs[-1] - lows[-1]
            if bar_rng <= inst.tick_size and pct_chg >= 4.5:
                return EligibilityResult(
                    False,
                    f"Problematic circuit-lock condition (zero range on {pct_chg:.1f}% move).",
                    avg_daily_turnover_cr=round(avg_turnover_cr, 2),
                )

        # Spread proxy from tick_size & high-low microstructure
        tick_bps = (inst.tick_size / max(last_close, 1.0)) * 10_000.0
        avg_hl_bps = float(np.mean((highs[-10:] - lows[-10:]) / np.maximum(closes[-10:], 1e-6))) * 10_000.0
        est_spread_bps = max(tick_bps, avg_hl_bps * 0.05)
        if est_spread_bps > max_spread_bps:
            return EligibilityResult(
                False,
                f"Extremely wide estimated spread ({est_spread_bps:.1f} bps > {max_spread_bps} bps).",
                avg_daily_turnover_cr=round(avg_turnover_cr, 2),
                estimated_spread_bps=round(est_spread_bps, 2),
            )

        if horizon == "scalping":
            avg_bar_turnover = float(np.mean(vols[-20:])) * last_close
            if avg_bar_turnover < 500_000:
                return EligibilityResult(
                    False,
                    "Scalping execution unfeasible (low intraday bar turnover).",
                    avg_daily_turnover_cr=round(avg_turnover_cr, 2),
                    estimated_spread_bps=round(est_spread_bps, 2),
                )

        return EligibilityResult(
            True,
            avg_daily_turnover_cr=round(avg_turnover_cr, 2),
            estimated_spread_bps=round(est_spread_bps, 2),
        )
