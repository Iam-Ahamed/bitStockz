"""SMC Liquidity Detection: BSL/SSL, Equal Highs/Lows, PDH/PWH Sweeps, Inducement, IRL/ERL."""

from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


class LiquidityAnalyzer:
    """Algorithmic detection of institutional liquidity pools, sweeps, and inducement."""

    def analyze(self, df: pd.DataFrame, lookback: int = 80) -> Dict[str, Any]:
        window = df.tail(lookback)
        n = len(window)
        if n < 15:
            return {
                "buy_side_liquidity": [],
                "sell_side_liquidity": [],
                "equal_highs": [],
                "equal_lows": [],
                "previous_day_sweep": "NONE",
                "previous_week_sweep": "NONE",
                "sweep_with_displacement": "NONE",
                "liquidity_sweep": "NONE",
                "inducement_levels": [],
                "irl_erl": {},
                "liquidity_score": 0.0,
            }

        highs = window["high"].to_numpy(dtype=float)
        lows = window["low"].to_numpy(dtype=float)
        opens = window["open"].to_numpy(dtype=float)
        closes = window["close"].to_numpy(dtype=float)
        avg_range = float(np.mean(highs - lows)) if n else 1.0
        last_close = float(closes[-1])

        # 1. Swing highs/lows for BSL / SSL & Equal Highs / Equal Lows
        piv_highs: List[Dict[str, Any]] = []
        piv_lows: List[Dict[str, Any]] = []
        for i in range(2, n - 2):
            if highs[i] == np.max(highs[i - 2 : i + 3]):
                piv_highs.append({"idx": i, "price": round(float(highs[i]), 2), "time": int(window.index[i].timestamp())})
            if lows[i] == np.min(lows[i - 2 : i + 3]):
                piv_lows.append({"idx": i, "price": round(float(lows[i]), 2), "time": int(window.index[i].timestamp())})

        eq_tol = max(0.35 * avg_range, last_close * 0.002)
        equal_highs: List[Dict[str, Any]] = []
        equal_lows: List[Dict[str, Any]] = []

        for i in range(1, len(piv_highs)):
            if abs(piv_highs[i]["price"] - piv_highs[i - 1]["price"]) <= eq_tol:
                equal_highs.append(
                    {
                        "price": round((piv_highs[i]["price"] + piv_highs[i - 1]["price"]) / 2.0, 2),
                        "time": piv_highs[i]["time"],
                        "label": "EQH",
                        "confirmed": True,
                    }
                )
        for i in range(1, len(piv_lows)):
            if abs(piv_lows[i]["price"] - piv_lows[i - 1]["price"]) <= eq_tol:
                equal_lows.append(
                    {
                        "price": round((piv_lows[i]["price"] + piv_lows[i - 1]["price"]) / 2.0, 2),
                        "time": piv_lows[i]["time"],
                        "label": "EQL",
                        "confirmed": True,
                    }
                )

        bsl_pools = [{"price": p["price"], "time": p["time"], "label": "BSL", "confirmed": True} for p in piv_highs[-4:] if p["price"] > last_close]
        ssl_pools = [{"price": p["price"], "time": p["time"], "label": "SSL", "confirmed": True} for p in piv_lows[-4:] if p["price"] < last_close]

        # 2. Previous-day & Previous-week liquidity sweeps (wick beyond level, close back inside)
        ist_idx = window.index.tz_convert(IST) if window.index.tz is not None else window.index.tz_localize("UTC").tz_convert(IST)
        dates = ist_idx.date
        unique_dates = sorted(set(dates))

        pd_sweep = "NONE"
        if len(unique_dates) >= 2:
            prev_mask = dates == unique_dates[-2]
            pdh = float(np.max(highs[prev_mask]))
            pdl = float(np.min(lows[prev_mask]))
            if float(np.max(highs[-3:])) > pdh and last_close < pdh:
                pd_sweep = "PDH_BSL_SWEEP"
            elif float(np.min(lows[-3:])) < pdl and last_close > pdl:
                pd_sweep = "PDL_SSL_SWEEP"

        pw_sweep = "NONE"
        if n >= 10:
            pwh = float(np.max(highs[-10:-5]))
            pwl = float(np.min(lows[-10:-5]))
            if float(np.max(highs[-5:])) > pwh and last_close < pwh:
                pw_sweep = "PWH_BSL_SWEEP"
            elif float(np.min(lows[-5:])) < pwl and last_close > pwl:
                pw_sweep = "PWL_SSL_SWEEP"

        # 3. General Liquidity Sweep & Sweep + Displacement
        prior_high = float(np.max(highs[:-5]))
        prior_low = float(np.min(lows[:-5]))
        recent_high = float(np.max(highs[-5:]))
        recent_low = float(np.min(lows[-5:]))

        liquidity_sweep = "NONE"
        sweep_disp = "NONE"
        score = 0.0
        last_body = float(closes[-1] - opens[-1])
        has_bull_disp = last_body > 1.3 * avg_range
        has_bear_disp = last_body < -1.3 * avg_range

        if recent_low < prior_low and last_close > prior_low:
            liquidity_sweep = "SELL_SIDE_LIQUIDITY_SWEEP"
            score += 30.0
            if has_bull_disp:
                sweep_disp = "BULLISH_SWEEP_DISPLACEMENT"
                score += 20.0
        elif recent_high > prior_high and last_close < prior_high:
            liquidity_sweep = "BUY_SIDE_LIQUIDITY_SWEEP"
            score -= 30.0
            if has_bear_disp:
                sweep_disp = "BEARISH_SWEEP_DISPLACEMENT"
                score -= 20.0

        if pd_sweep == "PDL_SSL_SWEEP" or pw_sweep == "PWL_SSL_SWEEP":
            score += 15.0
        elif pd_sweep == "PDH_BSL_SWEEP" or pw_sweep == "PWH_BSL_SWEEP":
            score -= 15.0

        # 4. Inducement (internal swing low/high inside external dealing range) & IRL/ERL
        ext_high = float(np.max(highs))
        ext_low = float(np.min(lows))
        inducement: List[Dict[str, Any]] = []
        if piv_lows and piv_lows[-1]["price"] > ext_low:
            inducement.append({"type": "BULL_IDM", "price": piv_lows[-1]["price"], "time": piv_lows[-1]["time"], "confirmed": True})
        if piv_highs and piv_highs[-1]["price"] < ext_high:
            inducement.append({"type": "BEAR_IDM", "price": piv_highs[-1]["price"], "time": piv_highs[-1]["time"], "confirmed": True})

        irl_erl = {
            "external_high_bsl": round(ext_high, 2),
            "external_low_ssl": round(ext_low, 2),
            "nearest_internal_bsl": bsl_pools[0]["price"] if bsl_pools else round(ext_high, 2),
            "nearest_internal_ssl": ssl_pools[-1]["price"] if ssl_pools else round(ext_low, 2),
        }

        return {
            "buy_side_liquidity": bsl_pools,
            "sell_side_liquidity": ssl_pools,
            "equal_highs": equal_highs[-3:],
            "equal_lows": equal_lows[-3:],
            "previous_day_sweep": pd_sweep,
            "previous_week_sweep": pw_sweep,
            "sweep_with_displacement": sweep_disp,
            "liquidity_sweep": liquidity_sweep,
            "inducement_levels": inducement,
            "irl_erl": irl_erl,
            "liquidity_score": round(float(np.clip(score, -100.0, 100.0)), 2),
        }
