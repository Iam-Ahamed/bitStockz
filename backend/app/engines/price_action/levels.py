"""Support/Resistance clustering, Supply/Demand zones, Role Reversal & Breakouts."""

from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


class SupportResistanceAndBreakoutAnalyzer:
    """Detects horizontal/dynamic S/R, multi-touch levels, supply/demand, and breakouts."""

    def analyze(self, df: pd.DataFrame, swing_highs: List[Dict[str, Any]], swing_lows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(df)
        if n < 20:
            return {
                "nearest_support": 0.0,
                "nearest_resistance": 0.0,
                "horizontal_levels": [],
                "supply_zones": [],
                "demand_zones": [],
                "role_reversals": [],
                "breakouts": [],
                "breakout_and_retest": None,
                "pdh": None,
                "pdl": None,
                "pwh": None,
                "pwl": None,
                "level_score": 0.0,
            }

        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        opens = df["open"].to_numpy(dtype=float)
        vols = df["volume"].to_numpy(dtype=float)
        last_close = float(closes[-1])
        prev_close = float(closes[-2])
        avg_vol = float(np.mean(vols[-21:-1])) if n >= 21 else float(np.mean(vols))
        rel_vol = float(vols[-1] / max(avg_vol, 1.0))

        # 1. Cluster swing points into horizontal multiple-touch levels (0.6% tolerance)
        raw_pivots = [(s["price"], "RESISTANCE") for s in swing_highs] + [
            (s["price"], "SUPPORT") for s in swing_lows
        ]
        clusters: List[Dict[str, Any]] = []
        for price, ltype in sorted(raw_pivots, key=lambda x: x[0]):
            placed = False
            for cl in clusters:
                if abs(price - cl["price"]) / max(cl["price"], 1.0) <= 0.006:
                    cl["touches"] += 1
                    cl["price"] = round((cl["price"] * (cl["touches"] - 1) + price) / cl["touches"], 2)
                    if cl["initial_type"] != ltype:
                        cl["role_reversal"] = True
                    placed = True
                    break
            if not placed:
                clusters.append(
                    {
                        "price": round(float(price), 2),
                        "initial_type": ltype,
                        "level_type": "SUPPORT" if price <= last_close else "RESISTANCE",
                        "touches": 1,
                        "role_reversal": False,
                        "confirmed": True,
                    }
                )

        # Keep strongest levels (touches >= 2 prioritized)
        clusters_sorted = sorted(clusters, key=lambda c: (c["touches"], c["role_reversal"]), reverse=True)[:10]

        supports = [c["price"] for c in clusters_sorted if c["price"] <= last_close]
        resistances = [c["price"] for c in clusters_sorted if c["price"] >= last_close]
        nearest_support = max(supports) if supports else round(float(np.min(lows[-20:])), 2)
        nearest_resistance = min(resistances) if resistances else round(float(np.max(highs[-20:])), 2)

        role_reversals = [c for c in clusters_sorted if c["role_reversal"]]

        # 2. Supply & Demand Zones (base candle prior to >1.6x range displacement)
        ranges = highs - lows
        avg_range = float(np.mean(ranges[-30:])) if n >= 30 else float(np.mean(ranges))
        supply_zones: List[Dict[str, Any]] = []
        demand_zones: List[Dict[str, Any]] = []

        for i in range(max(1, n - 45), n - 1):
            body_next = closes[i + 1] - opens[i + 1]
            if body_next > 1.6 * avg_range and abs(closes[i] - opens[i]) <= 0.8 * avg_range:
                demand_zones.append(
                    {
                        "low": round(float(lows[i]), 2),
                        "high": round(float(max(opens[i], closes[i])), 2),
                        "time": int(df.index[i].timestamp()),
                        "confirmed": True,
                    }
                )
            elif body_next < -1.6 * avg_range and abs(closes[i] - opens[i]) <= 0.8 * avg_range:
                supply_zones.append(
                    {
                        "low": round(float(min(opens[i], closes[i])), 2),
                        "high": round(float(highs[i]), 2),
                        "time": int(df.index[i].timestamp()),
                        "confirmed": True,
                    }
                )

        # 3. Previous Day High/Low & Previous Week High/Low
        ist_idx = df.index.tz_convert(IST) if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert(IST)
        dates = ist_idx.date
        unique_dates = sorted(set(dates))
        pdh = pdl = pwh = pwl = None
        if len(unique_dates) >= 2:
            prev_day = unique_dates[-2]
            mask = dates == prev_day
            pdh = round(float(np.max(highs[mask])), 2)
            pdl = round(float(np.min(lows[mask])), 2)
        if n >= 10:
            # Previous 5-bar / prior week window excluding latest session
            wk_slice = slice(max(0, n - 10), max(1, n - 5))
            pwh = round(float(np.max(highs[wk_slice])), 2)
            pwl = round(float(np.min(lows[wk_slice])), 2)

        # 4. Breakouts Suite (20d, 50d, PDH/PDL, PWH/PWL, Range, ORB, Volume & Volatility Contraction)
        breakouts: List[str] = []
        score = 0.0
        vol_ok = rel_vol >= 1.35

        if n >= 21:
            high_20 = float(np.max(highs[-21:-1]))
            low_20 = float(np.min(lows[-21:-1]))
            if last_close > high_20 and prev_close <= high_20:
                breakouts.append("20D_HIGH_BREAKOUT")
                score += 25.0
            elif last_close < low_20 and prev_close >= low_20:
                breakouts.append("20D_LOW_BREAKDOWN")
                score -= 25.0

            # Range compression breakout (last 10-bar width < 0.65 * prior 20-bar width)
            if n >= 31:
                comp_width = float(np.max(highs[-11:-1]) - np.min(lows[-11:-1]))
                prior_width = float(np.max(highs[-31:-11]) - np.min(lows[-31:-11]))
                if prior_width > 0 and comp_width < 0.65 * prior_width:
                    if last_close > float(np.max(highs[-11:-1])):
                        breakouts.append("VOLATILITY_CONTRACTION_BULL_BREAKOUT")
                        score += 20.0
                    elif last_close < float(np.min(lows[-11:-1])):
                        breakouts.append("VOLATILITY_CONTRACTION_BEAR_BREAKOUT")
                        score -= 20.0

        if n >= 51:
            high_50 = float(np.max(highs[-51:-1]))
            low_50 = float(np.min(lows[-51:-1]))
            if last_close > high_50:
                breakouts.append("50D_HIGH_BREAKOUT")
                score += 20.0
            elif last_close < low_50:
                breakouts.append("50D_LOW_BREAKDOWN")
                score -= 20.0

        if pdh is not None and last_close > pdh and prev_close <= pdh:
            breakouts.append("PDH_BREAKOUT")
            score += 15.0
        if pdl is not None and last_close < pdl and prev_close >= pdl:
            breakouts.append("PDL_BREAKDOWN")
            score -= 15.0

        if pwh is not None and last_close > pwh and prev_close <= pwh:
            breakouts.append("PWH_BREAKOUT")
            score += 15.0
        if pwl is not None and last_close < pwl and prev_close >= pwl:
            breakouts.append("PWL_BREAKDOWN")
            score -= 15.0

        # Intraday Opening Range Breakout (first bar of today's IST session)
        today_mask = dates == unique_dates[-1]
        if int(np.sum(today_mask)) >= 3:
            orb_high = float(highs[today_mask][0])
            orb_low = float(lows[today_mask][0])
            if last_close > orb_high and prev_close <= orb_high:
                breakouts.append("ORB_BULL_BREAKOUT")
                score += 15.0
            elif last_close < orb_low and prev_close >= orb_low:
                breakouts.append("ORB_BEAR_BREAKDOWN")
                score -= 15.0

        if breakouts and vol_ok:
            breakouts.append("VOLUME_CONFIRMED_BREAKOUT")
            score += 10.0 if score >= 0 else -10.0

        # Breakout and retest check on nearest S/R
        breakout_retest = None
        if n >= 6:
            for cl in clusters_sorted:
                lvl = cl["price"]
                if closes[-3] > lvl and lows[-2] <= lvl * 1.004 and last_close > lvl:
                    breakout_retest = {"direction": "BULLISH_RETEST", "level": lvl, "confirmed": True}
                    score += 15.0
                    break
                if closes[-3] < lvl and highs[-2] >= lvl * 0.996 and last_close < lvl:
                    breakout_retest = {"direction": "BEARISH_RETEST", "level": lvl, "confirmed": True}
                    score -= 15.0
                    break

        return {
            "nearest_support": round(float(nearest_support), 2),
            "nearest_resistance": round(float(nearest_resistance), 2),
            "horizontal_levels": clusters_sorted,
            "supply_zones": supply_zones[-3:],
            "demand_zones": demand_zones[-3:],
            "role_reversals": role_reversals[:4],
            "breakouts": breakouts,
            "breakout_and_retest": breakout_retest,
            "pdh": pdh,
            "pdl": pdl,
            "pwh": pwh,
            "pwl": pwl,
            "level_score": round(float(np.clip(score, -100.0, 100.0)), 2),
        }
