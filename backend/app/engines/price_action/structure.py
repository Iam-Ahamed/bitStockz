"""Price Action Market Structure Engine: Internal/External swings, BOS, CHoCH, MSS, Trends."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd


class MarketStructureAnalyzer:
    """Deterministic detection of HH/HL/LH/LL, internal & external BOS, CHoCH, and MSS."""

    def __init__(self, internal_window: int = 2, external_window: int = 5) -> None:
        self.internal_window = internal_window
        self.external_window = external_window

    @staticmethod
    def _detect_pivots(df: pd.DataFrame, window: int) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        n = len(df)
        swing_highs: List[Dict[str, Any]] = []
        swing_lows: List[Dict[str, Any]] = []

        for i in range(window, n - window):
            if highs[i] == np.max(highs[i - window : i + window + 1]):
                swing_highs.append(
                    {
                        "index": i,
                        "time": int(df.index[i].timestamp()),
                        "timestamp_iso": df.index[i].isoformat(),
                        "price": round(float(highs[i]), 2),
                    }
                )
            if lows[i] == np.min(lows[i - window : i + window + 1]):
                swing_lows.append(
                    {
                        "index": i,
                        "time": int(df.index[i].timestamp()),
                        "timestamp_iso": df.index[i].isoformat(),
                        "price": round(float(lows[i]), 2),
                    }
                )
        return swing_highs, swing_lows

    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute internal & external structure events with confirmation status."""
        n = len(df)
        if n < 15:
            return {
                "market_structure": "INSUFFICIENT_DATA",
                "trend_direction": "NEUTRAL",
                "trend_continuation": False,
                "trend_reversal": False,
                "hh_hl_sequence": False,
                "lh_ll_sequence": False,
                "external_swing_highs": [],
                "external_swing_lows": [],
                "internal_swing_highs": [],
                "internal_swing_lows": [],
                "structure_events": [],
                "mss_detected": "NONE",
                "structure_score": 0.0,
            }

        ext_highs, ext_lows = self._detect_pivots(df, self.external_window)
        int_highs, int_lows = self._detect_pivots(df, self.internal_window)

        closes = df["close"].to_numpy(dtype=float)
        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        avg_body = float(np.mean(np.abs(closes - opens))) if n else 1.0

        hh_hl = False
        lh_ll = False
        trend_dir = "NEUTRAL"
        structure_label = "CONSOLIDATION"
        score = 0.0

        if len(ext_highs) >= 2 and len(ext_lows) >= 2:
            hh = ext_highs[-1]["price"] > ext_highs[-2]["price"]
            hl = ext_lows[-1]["price"] > ext_lows[-2]["price"]
            lh = ext_highs[-1]["price"] < ext_highs[-2]["price"]
            ll = ext_lows[-1]["price"] < ext_lows[-2]["price"]

            if hh and hl:
                hh_hl = True
                trend_dir = "BULLISH"
                structure_label = "UPTREND_HH_HL"
                score += 50.0
            elif lh and ll:
                lh_ll = True
                trend_dir = "BEARISH"
                structure_label = "DOWNTREND_LH_LL"
                score -= 50.0
            elif hh and ll:
                structure_label = "EXPANSION_BROADENING"
            else:
                structure_label = "COMPRESSION_RANGE"
        elif len(int_highs) >= 2 and len(int_lows) >= 2:
            if int_highs[-1]["price"] > int_highs[-2]["price"] and int_lows[-1]["price"] > int_lows[-2]["price"]:
                hh_hl = True
                trend_dir = "BULLISH"
                structure_label = "INTERNAL_UPTREND"
                score += 30.0
            elif int_highs[-1]["price"] < int_highs[-2]["price"] and int_lows[-1]["price"] < int_lows[-2]["price"]:
                lh_ll = True
                trend_dir = "BEARISH"
                structure_label = "INTERNAL_DOWNTREND"
                score -= 30.0

        # Sequential confirmed BOS / CHoCH / MSS events across external & internal swings
        events: List[Dict[str, Any]] = []
        prior_trend = trend_dir

        def _scan_breaks(sw_highs: List[Dict[str, Any]], sw_lows: List[Dict[str, Any]], scope: str) -> None:
            if sw_highs:
                ref_h = sw_highs[-1]
                for i in range(ref_h["index"] + 1, n):
                    if closes[i] > ref_h["price"]:
                        is_displacement = (closes[i] - opens[i]) > 1.5 * avg_body
                        ev_type = "CHoCH" if prior_trend == "BEARISH" else "BOS"
                        events.append(
                            {
                                "type": ev_type,
                                "scope": scope,
                                "direction": "BULLISH",
                                "price": ref_h["price"],
                                "time": int(df.index[i].timestamp()),
                                "timestamp_iso": df.index[i].isoformat(),
                                "displacement": bool(is_displacement),
                                "confirmed": True,
                            }
                        )
                        if ev_type == "CHoCH" and is_displacement:
                            events.append(
                                {
                                    "type": "MSS",
                                    "scope": scope,
                                    "direction": "BULLISH",
                                    "price": ref_h["price"],
                                    "time": int(df.index[i].timestamp()),
                                    "timestamp_iso": df.index[i].isoformat(),
                                    "displacement": True,
                                    "confirmed": True,
                                }
                            )
                        break

            if sw_lows:
                ref_l = sw_lows[-1]
                for i in range(ref_l["index"] + 1, n):
                    if closes[i] < ref_l["price"]:
                        is_displacement = (opens[i] - closes[i]) > 1.5 * avg_body
                        ev_type = "CHoCH" if prior_trend == "BULLISH" else "BOS"
                        events.append(
                            {
                                "type": ev_type,
                                "scope": scope,
                                "direction": "BEARISH",
                                "price": ref_l["price"],
                                "time": int(df.index[i].timestamp()),
                                "timestamp_iso": df.index[i].isoformat(),
                                "displacement": bool(is_displacement),
                                "confirmed": True,
                            }
                        )
                        if ev_type == "CHoCH" and is_displacement:
                            events.append(
                                {
                                    "type": "MSS",
                                    "scope": scope,
                                    "direction": "BEARISH",
                                    "price": ref_l["price"],
                                    "time": int(df.index[i].timestamp()),
                                    "timestamp_iso": df.index[i].isoformat(),
                                    "displacement": True,
                                    "confirmed": True,
                                }
                            )
                        break

        _scan_breaks(ext_highs, ext_lows, "EXTERNAL")
        _scan_breaks(int_highs, int_lows, "INTERNAL")

        mss_detected = "NONE"
        trend_cont = False
        trend_rev = False
        for ev in events:
            if ev["type"] == "BOS":
                trend_cont = True
                score += 18.0 if ev["direction"] == "BULLISH" else -18.0
            elif ev["type"] == "CHoCH":
                trend_rev = True
                score += 22.0 if ev["direction"] == "BULLISH" else -22.0
            elif ev["type"] == "MSS":
                mss_detected = f"{ev['direction']}_MSS"
                trend_rev = True
                score += 15.0 if ev["direction"] == "BULLISH" else -15.0

        return {
            "market_structure": structure_label,
            "trend_direction": trend_dir,
            "trend_continuation": trend_cont,
            "trend_reversal": trend_rev,
            "hh_hl_sequence": hh_hl,
            "lh_ll_sequence": lh_ll,
            "external_swing_highs": ext_highs[-4:],
            "external_swing_lows": ext_lows[-4:],
            "internal_swing_highs": int_highs[-4:],
            "internal_swing_lows": int_lows[-4:],
            "structure_events": events,
            "mss_detected": mss_detected,
            "structure_score": round(float(np.clip(score, -100.0, 100.0)), 2),
        }
