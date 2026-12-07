"""SMC Blocks & Imbalances: Order Blocks, Breakers, Mitigation, Rejection, Propulsion & FVGs."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


class BlocksAndGapsAnalyzer:
    """Algorithmic detection of institutional order blocks and fair value gaps."""

    def analyze(self, df: pd.DataFrame, lookback: int = 80) -> Dict[str, Any]:
        window = df.tail(lookback)
        n = len(window)
        if n < 15:
            return {
                "order_blocks": [],
                "breaker_blocks": [],
                "mitigation_blocks": [],
                "rejection_blocks": [],
                "propulsion_blocks": [],
                "ob_retests": [],
                "fvgs": [],
                "inverse_fvgs": [],
                "liquidity_voids": [],
                "active_bullish_ob": None,
                "active_bearish_ob": None,
                "unfilled_bullish_fvg_count": 0,
                "unfilled_bearish_fvg_count": 0,
                "latest_bullish_fvg": None,
                "latest_bearish_fvg": None,
                "blocks_score": 0.0,
            }

        highs = window["high"].to_numpy(dtype=float)
        lows = window["low"].to_numpy(dtype=float)
        opens = window["open"].to_numpy(dtype=float)
        closes = window["close"].to_numpy(dtype=float)
        avg_range = float(np.mean(highs - lows)) if n else 1.0
        last_close = float(closes[-1])

        order_blocks: List[Dict[str, Any]] = []
        breaker_blocks: List[Dict[str, Any]] = []
        mitigation_blocks: List[Dict[str, Any]] = []
        rejection_blocks: List[Dict[str, Any]] = []
        propulsion_blocks: List[Dict[str, Any]] = []
        ob_retests: List[Dict[str, Any]] = []

        # 1. Bullish & Bearish Order Blocks + Breakers / Mitigation / Retests / Propulsion
        for i in range(1, n - 2):
            # Bullish OB: down candle followed by strong bullish displacement
            if closes[i] < opens[i] and (closes[i + 1] - opens[i + 1]) > 1.3 * avg_range:
                ob_low = round(float(lows[i]), 2)
                ob_high = round(float(highs[i]), 2)
                subsequent_closes = closes[i + 2 :]
                broken = bool(np.any(subsequent_closes < ob_low))
                retested = bool(np.any((lows[i + 2 :] <= ob_high) & (closes[i + 2 :] >= ob_low)))
                if not broken:
                    ob = {
                        "direction": "BULLISH",
                        "block_type": "ORDER_BLOCK",
                        "zone_low": ob_low,
                        "zone_high": ob_high,
                        "time": int(window.index[i].timestamp()),
                        "retested": retested,
                        "confirmed": True,
                    }
                    order_blocks.append(ob)
                    if retested and ob_low <= last_close <= ob_high * 1.015:
                        ob_retests.append(ob)
                    # Propulsion block: next candle dips into OB then launches up
                    if i + 2 < n and lows[i + 2] <= ob_high and (closes[i + 2] - opens[i + 2]) > 1.2 * avg_range:
                        propulsion_blocks.append(
                            {**ob, "block_type": "PROPULSION_BLOCK", "time": int(window.index[i + 2].timestamp())}
                        )
                else:
                    # Broken bullish OB flips to Bearish Breaker / Mitigation Block
                    had_sweep = float(np.max(highs[i + 1 :])) > float(highs[max(0, i - 3) : i + 1].max())
                    blk = {
                        "direction": "BEARISH",
                        "block_type": "BREAKER_BLOCK" if had_sweep else "MITIGATION_BLOCK",
                        "zone_low": ob_low,
                        "zone_high": ob_high,
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                    if had_sweep:
                        breaker_blocks.append(blk)
                    else:
                        mitigation_blocks.append(blk)

            # Bearish OB: up candle followed by strong bearish displacement
            if closes[i] > opens[i] and (opens[i + 1] - closes[i + 1]) > 1.3 * avg_range:
                ob_low = round(float(lows[i]), 2)
                ob_high = round(float(highs[i]), 2)
                subsequent_closes = closes[i + 2 :]
                broken = bool(np.any(subsequent_closes > ob_high))
                retested = bool(np.any((highs[i + 2 :] >= ob_low) & (closes[i + 2 :] <= ob_high)))
                if not broken:
                    ob = {
                        "direction": "BEARISH",
                        "block_type": "ORDER_BLOCK",
                        "zone_low": ob_low,
                        "zone_high": ob_high,
                        "time": int(window.index[i].timestamp()),
                        "retested": retested,
                        "confirmed": True,
                    }
                    order_blocks.append(ob)
                    if retested and ob_low * 0.985 <= last_close <= ob_high:
                        ob_retests.append(ob)
                else:
                    had_sweep = float(np.min(lows[i + 1 :])) < float(lows[max(0, i - 3) : i + 1].min())
                    blk = {
                        "direction": "BULLISH",
                        "block_type": "BREAKER_BLOCK" if had_sweep else "MITIGATION_BLOCK",
                        "zone_low": ob_low,
                        "zone_high": ob_high,
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                    if had_sweep:
                        breaker_blocks.append(blk)
                    else:
                        mitigation_blocks.append(blk)

            # Rejection Blocks: extreme wick (>55% of candle range) rejecting price
            rng = max(highs[i] - lows[i], 1e-9)
            lw = min(opens[i], closes[i]) - lows[i]
            uw = highs[i] - max(opens[i], closes[i])
            if lw > 0.55 * rng and rng > 1.1 * avg_range:
                rejection_blocks.append(
                    {
                        "direction": "BULLISH",
                        "block_type": "REJECTION_BLOCK",
                        "zone_low": round(float(lows[i]), 2),
                        "zone_high": round(float(min(opens[i], closes[i])), 2),
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                )
            elif uw > 0.55 * rng and rng > 1.1 * avg_range:
                rejection_blocks.append(
                    {
                        "direction": "BEARISH",
                        "block_type": "REJECTION_BLOCK",
                        "zone_low": round(float(max(opens[i], closes[i])), 2),
                        "zone_high": round(float(highs[i]), 2),
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                )

        # 2. Fair Value Gaps, Consequent Encroachment (50%), Mitigation, Inverse FVG & BOS confirmation
        fvgs: List[Dict[str, Any]] = []
        inverse_fvgs: List[Dict[str, Any]] = []
        for i in range(2, n):
            # Bullish FVG
            if lows[i] > highs[i - 2]:
                f_low = round(float(highs[i - 2]), 2)
                f_high = round(float(lows[i]), 2)
                ce = round((f_low + f_high) / 2.0, 2)
                subseq_lows = lows[i + 1 :] if i + 1 < n else np.array([lows[i]])
                subseq_closes = closes[i + 1 :] if i + 1 < n else np.array([closes[i]])
                mitigated = bool(np.any(subseq_lows <= ce))
                violated = bool(np.any(subseq_closes < f_low))
                bos_confirm = closes[i] > float(np.max(highs[max(0, i - 8) : i]))
                entry = {
                    "direction": "BULLISH",
                    "low": f_low,
                    "high": f_high,
                    "consequent_encroachment": ce,
                    "time": int(window.index[i].timestamp()),
                    "mitigated": mitigated,
                    "bos_confirmed": bool(bos_confirm),
                    "confirmed": True,
                }
                if violated:
                    inverse_fvgs.append({**entry, "direction": "BEARISH_INVERSE_FVG"})
                else:
                    fvgs.append(entry)

            # Bearish FVG
            if highs[i] < lows[i - 2]:
                f_low = round(float(highs[i]), 2)
                f_high = round(float(lows[i - 2]), 2)
                ce = round((f_low + f_high) / 2.0, 2)
                subseq_highs = highs[i + 1 :] if i + 1 < n else np.array([highs[i]])
                subseq_closes = closes[i + 1 :] if i + 1 < n else np.array([closes[i]])
                mitigated = bool(np.any(subseq_highs >= ce))
                violated = bool(np.any(subseq_closes > f_high))
                bos_confirm = closes[i] < float(np.min(lows[max(0, i - 8) : i]))
                entry = {
                    "direction": "BEARISH",
                    "low": f_low,
                    "high": f_high,
                    "consequent_encroachment": ce,
                    "time": int(window.index[i].timestamp()),
                    "mitigated": mitigated,
                    "bos_confirmed": bool(bos_confirm),
                    "confirmed": True,
                }
                if violated:
                    inverse_fvgs.append({**entry, "direction": "BULLISH_INVERSE_FVG"})
                else:
                    fvgs.append(entry)

        # 3. Liquidity Voids (3+ consecutive strong bodies in same direction > 1.3x avg range)
        liquidity_voids: List[Dict[str, Any]] = []
        for i in range(2, n):
            b0 = closes[i - 2] - opens[i - 2]
            b1 = closes[i - 1] - opens[i - 1]
            b2 = closes[i] - opens[i]
            if b0 > avg_range and b1 > avg_range and b2 > avg_range:
                liquidity_voids.append(
                    {
                        "direction": "BULLISH_VOID",
                        "low": round(float(opens[i - 2]), 2),
                        "high": round(float(closes[i]), 2),
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                )
            elif b0 < -avg_range and b1 < -avg_range and b2 < -avg_range:
                liquidity_voids.append(
                    {
                        "direction": "BEARISH_VOID",
                        "low": round(float(closes[i]), 2),
                        "high": round(float(opens[i - 2]), 2),
                        "time": int(window.index[i].timestamp()),
                        "confirmed": True,
                    }
                )

        bull_obs = [o for o in order_blocks if o["direction"] == "BULLISH"]
        bear_obs = [o for o in order_blocks if o["direction"] == "BEARISH"]
        bull_fvgs = [f for f in fvgs if f["direction"] == "BULLISH" and not f["mitigated"]]
        bear_fvgs = [f for f in fvgs if f["direction"] == "BEARISH" and not f["mitigated"]]

        active_bull_ob = (
            {"zone_low": bull_obs[-1]["zone_low"], "zone_high": bull_obs[-1]["zone_high"]}
            if bull_obs
            else None
        )
        active_bear_ob = (
            {"zone_low": bear_obs[-1]["zone_low"], "zone_high": bear_obs[-1]["zone_high"]}
            if bear_obs
            else None
        )

        score = 0.0
        if len(bull_fvgs) > len(bear_fvgs):
            score += 20.0
        elif len(bear_fvgs) > len(bull_fvgs):
            score -= 20.0
        if active_bull_ob and active_bull_ob["zone_low"] <= last_close <= active_bull_ob["zone_high"] * 1.015:
            score += 20.0
        if active_bear_ob and active_bear_ob["zone_low"] * 0.985 <= last_close <= active_bear_ob["zone_high"]:
            score -= 20.0
        for retest in ob_retests[-2:]:
            score += 15.0 if retest["direction"] == "BULLISH" else -15.0

        return {
            "order_blocks": order_blocks[-6:],
            "breaker_blocks": breaker_blocks[-4:],
            "mitigation_blocks": mitigation_blocks[-4:],
            "rejection_blocks": rejection_blocks[-4:],
            "propulsion_blocks": propulsion_blocks[-3:],
            "ob_retests": ob_retests[-3:],
            "fvgs": fvgs[-8:],
            "inverse_fvgs": inverse_fvgs[-4:],
            "liquidity_voids": liquidity_voids[-3:],
            "active_bullish_ob": active_bull_ob,
            "active_bearish_ob": active_bear_ob,
            "unfilled_bullish_fvg_count": len(bull_fvgs),
            "unfilled_bearish_fvg_count": len(bear_fvgs),
            "latest_bullish_fvg": {"low": bull_fvgs[-1]["low"], "high": bull_fvgs[-1]["high"]} if bull_fvgs else None,
            "latest_bearish_fvg": {"low": bear_fvgs[-1]["low"], "high": bear_fvgs[-1]["high"]} if bear_fvgs else None,
            "blocks_score": round(float(np.clip(score, -100.0, 100.0)), 2),
        }
