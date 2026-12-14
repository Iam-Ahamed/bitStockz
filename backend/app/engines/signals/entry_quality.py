"""Phase 2 Entry-Quality Gates: Premium/Discount, Overextension, HTF Supply R:R, Structure & Beta Alpha."""

from typing import Any, Dict, List, Optional

import numpy as np

from app.core.config import get_settings
from app.schemas.signal import SignalAction


class EntryQualityEvaluator:
    """Evaluates all 6 configurable entry-quality gates and determines BREAKOUT vs PULLBACK vs WATCH."""

    @staticmethod
    def evaluate(
        proposed_action: SignalAction,
        technical: Dict[str, Any],
        price_action: Dict[str, Any],
        smc: Dict[str, Any],
        ict: Dict[str, Any],
        mtf: Dict[str, Any],
        risk_per_share: float,
        market_breadth_pct: float = 50.0,
    ) -> Dict[str, Any]:
        """Run all 6 configurable entry-quality gates and return logged pass/fail audit + entry_type."""
        settings = get_settings()
        close = float(technical.get("close", 0.0))
        ema_9 = float(technical.get("ema_9", close))
        ema_20 = float(technical.get("ema_20", technical.get("ema_21", close)))
        ema_50 = float(technical.get("ema_50", close))
        vwap = float(technical.get("vwap", close))
        atr_14 = max(float(technical.get("atr_14", close * 0.015)), close * 0.004, 1e-6)
        rel_vol = float(technical.get("relative_volume", 1.0))
        daily_rsi = float(technical.get("rsi_14", 50.0))
        ema50_slope = float(technical.get("ema_50_slope_pct", 0.0))
        dist_ema20_atr = float(
            technical.get("dist_ema20_atr")
            if technical.get("dist_ema20_atr") is not None
            else (close - ema_20) / atr_14
        )
        beta_vs_nifty = float(technical.get("beta_vs_nifty", 1.0))
        beta_alpha_pct = float(technical.get("beta_adjusted_alpha_10_pct", 0.0))

        breakouts = [str(b) for b in (price_action.get("breakouts") or [])]
        supply_zones = list(price_action.get("supply_zones") or [])
        demand_zones = list(price_action.get("demand_zones") or [])
        struct_events = list(price_action.get("structure_events") or [])
        bos_events = [str(b) for b in (smc.get("bos_events") or [])]
        ict_zone = str(ict.get("zone", "EQUILIBRIUM")).upper()
        dealing_high = float(ict.get("dealing_range_high", 0.0) or 0.0)
        dealing_low = float(ict.get("dealing_range_low", 0.0) or 0.0)

        mtf_items = list(mtf.get("all_items") or mtf.get("items") or [])
        rsi_by_tf = {
            str(item.get("timeframe")): float(item["rsi_14"])
            for item in mtf_items
            if item.get("rsi_14") is not None
        }
        htf_res_levels = [
            float(item["nearest_resistance"])
            for item in mtf_items
            if item.get("timeframe") in ("1d", "1wk") and item.get("nearest_resistance")
        ]
        htf_sup_levels = [
            float(item["nearest_support"])
            for item in mtf_items
            if item.get("timeframe") in ("1d", "1wk") and item.get("nearest_support")
        ]

        gates: List[Dict[str, Any]] = []
        blocking: List[str] = []

        if proposed_action == SignalAction.WAIT:
            return {
                "all_passed": False,
                "gates": gates,
                "blocking_reasons": [],
                "entry_type": "WATCH",
                "limit_entry_price": None,
                "nearest_barrier": None,
                "in_supply_zone": False,
                "rs_is_beta_explained": False,
                "beta_adjusted_alpha_pct": round(beta_alpha_pct, 2),
                "market_beta": round(beta_vs_nifty, 2),
            }

        is_buy = proposed_action == SignalAction.BUY
        req_rel_vol = float(settings.ENTRY_BREAKOUT_REL_VOL_MIN)
        has_bull_breakout = (
            (
                any(b in breakouts for b in ("20D_HIGH_BREAKOUT", "50D_HIGH_BREAKOUT", "RANGE_BREAKOUT", "PDH_BREAKOUT"))
                or (dealing_high > 0 and close > dealing_high * 0.998)
            )
            and rel_vol >= req_rel_vol
        )
        has_bear_breakdown = (
            (
                any(b in breakouts for b in ("20D_LOW_BREAKDOWN", "50D_LOW_BREAKDOWN", "RANGE_BREAKDOWN", "PDL_BREAKDOWN"))
                or (dealing_low > 0 and close < dealing_low * 1.002)
            )
            and rel_vol >= req_rel_vol
        )

        # Gate 1: Premium / Discount is a warning; actual supply/demand overlap is
        # handled as a hard block by the proximity gate below.
        if is_buy:
            g1_pass = True
            g1_reason = (
                f"SMC zone is {ict_zone}" + (" with confirmed high-volume breakout" if (ict_zone == "PREMIUM" and g1_pass) else "")
                if ict_zone != "PREMIUM" or has_bull_breakout
                else f"Warning: long entry is in SMC PREMIUM ({ict.get('dealing_position_pct', '')}% of range) without a high-volume breakout (RelVol={rel_vol:.2f}x)."
            )
        else:
            g1_pass = True
            g1_reason = (
                f"SMC zone is {ict_zone}"
                if ict_zone != "DISCOUNT" or has_bear_breakdown
                else f"Warning: short entry is in SMC DISCOUNT without a high-volume breakdown (RelVol={rel_vol:.2f}x)."
            )
        gates.append(
            {
                "gate": "PREMIUM_DISCOUNT",
                "passed": g1_pass,
                "warning": (is_buy and ict_zone == "PREMIUM" and not has_bull_breakout)
                or (not is_buy and ict_zone == "DISCOUNT" and not has_bear_breakdown),
                "reason": g1_reason,
            }
        )

        # Gate 2: Overextension ((close - EMA20)/ATR > 2.0 OR RSI overbought across the MTF ladder)
        max_ext = float(settings.ENTRY_MAX_EMA20_ATR_EXTENSION)
        rsi_th = float(settings.ENTRY_MTF_RSI_OVERBOUGHT)
        min_tfs = max(2, int(settings.ENTRY_MTF_RSI_MIN_TIMEFRAMES))
        # Every supplied MTF item that carries an RSI participates in the ladder check, so the
        # gate stays live on the canonical timeframe set instead of silently never firing.
        rsi_ladder = {tf: rsi for tf, rsi in rsi_by_tf.items() if rsi is not None}
        evaluable = len(rsi_ladder) >= min_tfs
        if is_buy:
            overbought_tfs = sorted(tf for tf, rsi in rsi_ladder.items() if rsi > rsi_th)
        else:
            overbought_tfs = sorted(tf for tf, rsi in rsi_ladder.items() if rsi < (100.0 - rsi_th))
        ob_count = len(overbought_tfs)
        ladder_overbought = evaluable and ob_count >= min_tfs
        if evaluable:
            ladder_txt = (
                f"MTF RSI ladder overbought on {ob_count}/{len(rsi_ladder)} timeframes "
                f"({', '.join(overbought_tfs) or 'none'}"
                f"{'>' if is_buy else '<'} {rsi_th:.0f})."
            )
        else:
            ladder_txt = (
                f"MTF RSI ladder not evaluable: only {len(rsi_ladder)} timeframe(s) carry RSI "
                f"(need {min_tfs}); the cross-timeframe overbought check was skipped."
            )
        if is_buy:
            ext_fail = dist_ema20_atr > max_ext
            g2_pass = True
            if ext_fail:
                g2_reason = (
                    f"Warning: overextended above EMA20: (close - EMA20)/ATR = {dist_ema20_atr:.2f} > {max_ext:.1f}. {ladder_txt}"
                )
            elif ladder_overbought:
                g2_reason = (
                    f"Warning: multi-timeframe overbought: RSI(14) > {rsi_th:.0f} on {', '.join(overbought_tfs)}. {ladder_txt}"
                )
            else:
                g2_reason = (
                    f"Extension normal ((close - EMA20)/ATR = {dist_ema20_atr:.2f}, daily RSI={daily_rsi:.1f}). {ladder_txt}"
                )
        else:
            ext_fail = dist_ema20_atr < -max_ext
            g2_pass = True
            g2_reason = (
                f"Warning: overextended below EMA20 ({dist_ema20_atr:.2f} ATR) or multi-timeframe oversold. {ladder_txt}"
                if ext_fail or ladder_overbought
                else f"Short extension normal ({dist_ema20_atr:.2f} ATR). {ladder_txt}"
            )
        gates.append(
            {
                "gate": "OVEREXTENSION",
                "passed": g2_pass,
                "warning": ext_fail or ladder_overbought,
                "reason": g2_reason,
                "mtf_rsi_evaluable": evaluable,
                "mtf_rsi_timeframes_evaluated": len(rsi_ladder),
                "mtf_rsi_overbought_timeframes": ob_count,
            }
        )
        if not g2_pass:
            blocking.append(g2_reason)

        # Gate 3: Supply / Resistance Proximity & Immediate Supply Block
        min_htf_rr = float(settings.ENTRY_MIN_HTF_RR)
        in_supply = any(
            float(sz.get("low", 0.0)) <= close <= float(sz.get("high", 0.0))
            for sz in supply_zones
            if sz.get("low") is not None and sz.get("high") is not None
        )
        in_demand = any(
            float(dz.get("low", 0.0)) <= close <= float(dz.get("high", 0.0))
            for dz in demand_zones
            if dz.get("low") is not None and dz.get("high") is not None
        )
        nearest_barrier: Optional[float] = None
        if is_buy:
            cand_barriers = [
                float(r)
                for r in [
                    price_action.get("nearest_resistance"),
                    *htf_res_levels,
                    *[sz.get("low") for sz in supply_zones],
                ]
                if r is not None and float(r) > close * 1.002
            ]
            if cand_barriers:
                nearest_barrier = round(min(cand_barriers), 2)
                barrier_rr = (nearest_barrier - close) / max(risk_per_share, 0.01)
            else:
                barrier_rr = 9.9
            if in_supply and not has_bull_breakout:
                g3_pass = False
                g3_reason = "Price inside overhead Supply Zone without confirmed high-volume breakout; immediate BUY prohibited."
            elif nearest_barrier is not None and barrier_rr < min_htf_rr:
                g3_pass = False
                g3_reason = f"Reward to nearest HTF resistance/supply ₹{nearest_barrier:.2f} gives R:R 1:{barrier_rr:.2f} < 1:{min_htf_rr:.2f}."
            else:
                g3_pass = True
                g3_reason = (
                    f"R:R to HTF resistance ₹{nearest_barrier:.2f} is 1:{barrier_rr:.2f} >= 1:{min_htf_rr:.2f}."
                    if nearest_barrier is not None
                    else "Clear overhead path with no nearby supply barrier."
                )
        else:
            cand_barriers = [
                float(s)
                for s in [
                    price_action.get("nearest_support"),
                    *htf_sup_levels,
                    *[dz.get("high") for dz in demand_zones],
                ]
                if s is not None and 0 < float(s) < close * 0.998
            ]
            if cand_barriers:
                nearest_barrier = round(max(cand_barriers), 2)
                barrier_rr = (close - nearest_barrier) / max(risk_per_share, 0.01)
            else:
                barrier_rr = 9.9
            if in_demand and not has_bear_breakdown:
                g3_pass = False
                g3_reason = "Price inside Demand Zone without confirmed breakdown; immediate SELL prohibited."
            elif nearest_barrier is not None and barrier_rr < min_htf_rr:
                g3_pass = False
                g3_reason = f"Reward to nearest HTF support/demand ₹{nearest_barrier:.2f} gives R:R 1:{barrier_rr:.2f} < 1:{min_htf_rr:.2f}."
            else:
                g3_pass = True
                g3_reason = "Clear downside path to HTF support."
        gates.append({"gate": "SUPPLY_RESISTANCE_PROXIMITY", "passed": g3_pass, "reason": g3_reason})
        if not g3_pass:
            blocking.append(g3_reason)

        # Gate 4: Higher-Timeframe Structure
        has_bull_bos = "BULLISH_BOS" in bos_events or any(
            e.get("type") == "BOS" and e.get("direction") == "BULLISH" for e in struct_events
        )
        has_bear_bos = "BEARISH_BOS" in bos_events or any(
            e.get("type") == "BOS" and e.get("direction") == "BEARISH" for e in struct_events
        )
        if is_buy:
            ema_struct_ok = ema_20 > ema_50 and ema50_slope > 0
            struct_ok = ema_struct_ok or has_bull_bos
            g4_reason = (
                "HTF bullish structure confirmed (EMA20>EMA50 & rising EMA50 or daily Bullish BOS)."
                if struct_ok
                else f"Warning: HTF structure unconfirmed (EMA20={ema_20:.2f} vs EMA50={ema_50:.2f}, slope={ema50_slope:+.2f}%, no daily BOS)."
            )
        else:
            ema_struct_ok = ema_20 < ema_50 and ema50_slope < 0
            struct_ok = ema_struct_ok or has_bear_bos
            g4_reason = (
                "HTF bearish structure confirmed."
                if struct_ok
                else "Warning: HTF bearish structure unconfirmed."
            )
        # Structure is advisory: the hard blocks live in supply proximity, event risk and
        # the minimum reward-to-risk floor, not in a duplicate trend filter.
        g4_pass = True
        gates.append(
            {"gate": "HTF_STRUCTURE", "passed": g4_pass, "warning": not struct_ok, "reason": g4_reason}
        )

        # Gate 5: Market-Beta Adjustment under High Breadth (>75% advancing)
        breadth_th = float(settings.ENTRY_HIGH_BREADTH_PCT)
        min_alpha = float(settings.ENTRY_MIN_BETA_ALPHA_PCT)
        rs_is_beta_explained = False
        beta_warning = False
        if market_breadth_pct > breadth_th:
            if is_buy and beta_alpha_pct < min_alpha:
                beta_warning = True
                rs_is_beta_explained = True
                g5_reason = (
                    f"Warning: high market breadth ({market_breadth_pct:.1f}% > {breadth_th:.0f}%): stock move lacks beta-adjusted alpha "
                    f"({beta_alpha_pct:+.2f}% < +{min_alpha:.2f}%, beta={beta_vs_nifty:.2f}); move explained by market rally."
                )
            elif not is_buy and beta_alpha_pct > -min_alpha:
                beta_warning = True
                rs_is_beta_explained = True
                g5_reason = f"Warning: high market breadth ({market_breadth_pct:.1f}%): short lacks negative beta-adjusted alpha ({beta_alpha_pct:+.2f}%)."
            else:
                g5_reason = f"Positive beta-adjusted alpha {beta_alpha_pct:+.2f}% (beta={beta_vs_nifty:.2f}) even under {market_breadth_pct:.1f}% breadth."
        else:
            g5_reason = f"Normal breadth ({market_breadth_pct:.1f}% <= {breadth_th:.0f}%); beta-adjusted alpha={beta_alpha_pct:+.2f}%."
        # Beta-adjusted alpha stays a ranking input and a warning; it no longer vetoes a trade.
        g5_pass = True
        gates.append(
            {"gate": "MARKET_BETA_ALPHA", "passed": g5_pass, "warning": beta_warning, "reason": g5_reason}
        )

        # Gate 6: Entry Type (BREAKOUT vs PULLBACK vs WATCH — never buy now inside supply)
        bull_fvgs = [f for f in (smc.get("fvgs") or []) if f.get("direction") == "BULLISH" and not f.get("mitigated") and float(f.get("high", 0)) < close]
        bear_fvgs = [f for f in (smc.get("fvgs") or []) if f.get("direction") == "BEARISH" and not f.get("mitigated") and float(f.get("low", 0)) > close]
        limit_entry_price: Optional[float] = None
        if is_buy:
            if in_supply and not has_bull_breakout:
                entry_type = "WATCH"
                g6_reason = "Inside supply zone without breakout; deferred to WATCH."
            elif has_bull_breakout:
                entry_type = "BREAKOUT"
                trig = round(max(close, dealing_high or close), 2)
                limit_entry_price = trig
                g6_reason = f"BREAKOUT trigger above ₹{trig:.2f} with {rel_vol:.2f}x relative volume."
            else:
                candidates_pb = [p for p in (ema_9, vwap) if 0 < p < close and (close - p) <= 2.5 * atr_14]
                if bull_fvgs:
                    top_fvg = max(bull_fvgs, key=lambda f: float(f["high"]))
                    fvg_mid = float(top_fvg.get("consequent_encroachment") or ((float(top_fvg["low"]) + float(top_fvg["high"])) / 2.0))
                    if 0 < fvg_mid < close:
                        candidates_pb.append(fvg_mid)
                if candidates_pb:
                    limit_entry_price = round(float(np.mean(candidates_pb)), 2)
                    entry_type = "PULLBACK"
                    g6_reason = f"PULLBACK limit entry near ₹{limit_entry_price:.2f} (FVG/EMA9/VWAP confluence)."
                else:
                    entry_type = "WATCH"
                    g6_reason = "No confirmed breakout or nearby FVG/EMA9/VWAP pullback confluence."
        else:
            if in_demand and not has_bear_breakdown:
                entry_type = "WATCH"
                g6_reason = "Inside demand zone without breakdown; deferred to WATCH."
            elif has_bear_breakdown:
                entry_type = "BREAKOUT"
                trig = round(min(close, dealing_low or close), 2)
                limit_entry_price = trig
                g6_reason = f"Breakdown trigger below ₹{trig:.2f} with {rel_vol:.2f}x relative volume."
            else:
                candidates_pb = [p for p in (ema_9, vwap) if p > close and (p - close) <= 2.5 * atr_14]
                if bear_fvgs:
                    low_fvg = min(bear_fvgs, key=lambda f: float(f["low"]))
                    fvg_mid = float(low_fvg.get("consequent_encroachment") or ((float(low_fvg["low"]) + float(low_fvg["high"])) / 2.0))
                    if fvg_mid > close:
                        candidates_pb.append(fvg_mid)
                if candidates_pb:
                    limit_entry_price = round(float(np.mean(candidates_pb)), 2)
                    entry_type = "PULLBACK"
                    g6_reason = f"PULLBACK short limit near ₹{limit_entry_price:.2f}."
                else:
                    entry_type = "WATCH"
                    g6_reason = "No confirmed breakdown or rally pullback confluence."

        g6_pass = not in_supply if is_buy else not in_demand
        g6_reason = (
            f"Hard block: {g6_reason}"
            if not g6_pass
            else (g6_reason if entry_type in ("BREAKOUT", "PULLBACK") else f"Warning: {g6_reason}")
        )
        gates.append(
            {
                "gate": "ENTRY_TYPE_CLASSIFIER",
                "passed": g6_pass,
                "warning": entry_type not in ("BREAKOUT", "PULLBACK") and g6_pass,
                "reason": g6_reason,
            }
        )
        if not g6_pass:
            blocking.append(g6_reason)

        return {
            "all_passed": len(blocking) == 0,
            "gates": gates,
            "blocking_reasons": blocking,
            "entry_type": entry_type,
            "limit_entry_price": limit_entry_price,
            "nearest_barrier": nearest_barrier,
            "in_supply_zone": in_supply,
            "rs_is_beta_explained": rs_is_beta_explained,
            "beta_adjusted_alpha_pct": round(beta_alpha_pct, 2),
            "market_beta": round(beta_vs_nifty, 2),
        }
