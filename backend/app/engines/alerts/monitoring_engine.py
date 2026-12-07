"""Automatic Signal Monitoring Engine detecting 12 structural, lifecycle & regime events."""

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from app.schemas.screener import ScreenerItem
from app.schemas.signal import SignalAction
from app.schemas.terminal import PaperTradeOut


class MonitoringEventType(str, Enum):
    NEW_BULLISH_SETUP = "NEW_BULLISH_SETUP"
    NEW_BEARISH_SETUP = "NEW_BEARISH_SETUP"
    BREAKOUT = "BREAKOUT"
    LIQUIDITY_SWEEP = "LIQUIDITY_SWEEP"
    ORDER_BLOCK_RETEST = "ORDER_BLOCK_RETEST"
    FVG_RETEST = "FVG_RETEST"
    VWAP_RECLAIM = "VWAP_RECLAIM"
    STOP_LOSS_HIT = "STOP_LOSS_HIT"
    TARGET_ACHIEVED = "TARGET_ACHIEVED"
    SIGNAL_INVALIDATION = "SIGNAL_INVALIDATION"
    REGIME_CHANGE = "REGIME_CHANGE"
    UNUSUAL_VOLATILITY = "UNUSUAL_VOLATILITY"


class SignalMonitoringEngine:
    """Evaluates live market scans, open paper trades, invalidations & regime shifts."""

    def __init__(self) -> None:
        self._last_regime: Optional[str] = None
        self._emitted_keys: set[str] = set()

    def _make_event(
        self,
        event_type: MonitoringEventType,
        symbol: str,
        title: str,
        message: str,
        severity: str = "INFO",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "alert_id": f"AL-{uuid.uuid4().hex[:8].upper()}",
            "event_type": event_type.value,
            "symbol": symbol,
            "title": title,
            "message": message,
            "severity": severity,
            "acknowledged": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }

    def evaluate_cycle(
        self,
        screener_items: List[ScreenerItem],
        current_regime: str,
        closed_paper_trades: Optional[List[PaperTradeOut]] = None,
        tracked_invalidations: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Detect new actionable events without flooding duplicates."""
        events: List[Dict[str, Any]] = []

        # 1. Market Regime Change & Unusual Volatility
        if self._last_regime is not None and current_regime != self._last_regime:
            events.append(
                self._make_event(
                    MonitoringEventType.REGIME_CHANGE,
                    "NIFTY50",
                    f"Market Regime Shift: {current_regime}",
                    f"Broad market regime transitioned from {self._last_regime} to {current_regime}.",
                    severity="WARNING",
                    metadata={"previous_regime": self._last_regime, "new_regime": current_regime},
                )
            )
        self._last_regime = current_regime

        if current_regime == "UNUSUAL_MARKET_CONDITIONS":
            uv_key = f"UNUSUAL:{datetime.now(timezone.utc).strftime('%Y%m%d%H')}"
            if uv_key not in self._emitted_keys:
                self._emitted_keys.add(uv_key)
                events.append(
                    self._make_event(
                        MonitoringEventType.UNUSUAL_VOLATILITY,
                        "INDIAVIX",
                        "Unusual Volatility Detected",
                        "Unusual market volatility / shock detected; tighten sizing & avoid wide-stop chasing.",
                        severity="CRITICAL",
                    )
                )

        # 2. Screener-driven structural & setup events
        for item in screener_items:
            hour_bucket = datetime.now(timezone.utc).strftime("%Y%m%d%H")
            if item.action == SignalAction.BUY and not item.is_duplicate:
                k = f"BULL:{item.signal_id}"
                if k not in self._emitted_keys:
                    self._emitted_keys.add(k)
                    events.append(
                        self._make_event(
                            MonitoringEventType.NEW_BULLISH_SETUP,
                            item.symbol,
                            f"New Bullish Setup: {item.symbol}",
                            f"{item.strategy_name} | Entry ₹{item.entry_price:.2f} | SL ₹{item.stop_loss or 0:.2f} | T1 ₹{item.target_1 or 0:.2f}",
                            severity="INFO",
                            metadata={"ranking_score": item.ranking_score, "quality_level": item.quality_level},
                        )
                    )
            elif item.action == SignalAction.SELL and not item.is_duplicate:
                k = f"BEAR:{item.signal_id}"
                if k not in self._emitted_keys:
                    self._emitted_keys.add(k)
                    events.append(
                        self._make_event(
                            MonitoringEventType.NEW_BEARISH_SETUP,
                            item.symbol,
                            f"New Bearish Setup: {item.symbol}",
                            f"{item.strategy_name} | Entry ₹{item.entry_price:.2f} | SL ₹{item.stop_loss or 0:.2f}",
                            severity="INFO",
                            metadata={"ranking_score": item.ranking_score, "quality_level": item.quality_level},
                        )
                    )

            cats = set(item.categories)
            strat_up = (item.strategy_name or "").upper()
            driver_up = (item.primary_driver or "").upper()

            if ("TWENTY_DAY_BREAKOUT" in cats or "INTRADAY_BREAKOUTS" in cats or "BREAKOUT" in strat_up) and f"BK:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                self._emitted_keys.add(f"BK:{item.symbol}:{hour_bucket}")
                events.append(
                    self._make_event(
                        MonitoringEventType.BREAKOUT,
                        item.symbol,
                        f"Breakout Detected: {item.symbol}",
                        f"{item.strategy_name} triggered at ₹{item.last_price:.2f} (RelVol {item.relative_volume:.2f}x).",
                    )
                )
            if "LIQUIDITY_SWEEP_WATCH" in cats and f"LS:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                self._emitted_keys.add(f"LS:{item.symbol}:{hour_bucket}")
                events.append(
                    self._make_event(
                        MonitoringEventType.LIQUIDITY_SWEEP,
                        item.symbol,
                        f"Liquidity Sweep: {item.symbol}",
                        f"Institutional liquidity sweep detected on {item.symbol} at ₹{item.last_price:.2f}.",
                    )
                )
            if ("ORDER_BLOCK" in strat_up or "SMC_BULLISH" in cats) and f"OB:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                self._emitted_keys.add(f"OB:{item.symbol}:{hour_bucket}")
                events.append(
                    self._make_event(
                        MonitoringEventType.ORDER_BLOCK_RETEST,
                        item.symbol,
                        f"Order Block Retest: {item.symbol}",
                        f"{item.symbol} reacting inside institutional order block zone.",
                    )
                )
            if "FVG_RETEST_WATCH" in cats and f"FVG:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                self._emitted_keys.add(f"FVG:{item.symbol}:{hour_bucket}")
                events.append(
                    self._make_event(
                        MonitoringEventType.FVG_RETEST,
                        item.symbol,
                        f"Fair Value Gap Watch: {item.symbol}",
                        f"Active unfilled FVG imbalance tracked on {item.symbol}.",
                    )
                )
            if "VWAP" in strat_up or "VWAP" in driver_up:
                if f"VWAP:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                    self._emitted_keys.add(f"VWAP:{item.symbol}:{hour_bucket}")
                    events.append(
                        self._make_event(
                            MonitoringEventType.VWAP_RECLAIM,
                            item.symbol,
                            f"VWAP Reclaim / Continuation: {item.symbol}",
                            f"{item.symbol} VWAP setup active ({item.strategy_name}).",
                        )
                    )
            if "HIGH_VOLATILITY_WARNING" in cats and f"HV:{item.symbol}:{hour_bucket}" not in self._emitted_keys:
                self._emitted_keys.add(f"HV:{item.symbol}:{hour_bucket}")
                events.append(
                    self._make_event(
                        MonitoringEventType.UNUSUAL_VOLATILITY,
                        item.symbol,
                        f"High Volatility Warning: {item.symbol}",
                        f"Elevated ATR/volatility regime on {item.symbol}.",
                        severity="WARNING",
                    )
                )

        # 3. Open paper trade Stop-Loss & Target hits
        for pt in closed_paper_trades or []:
            k = f"PT:{pt.trade_id}:{pt.exit_reason}"
            if k in self._emitted_keys:
                continue
            self._emitted_keys.add(k)
            if pt.exit_reason in ("STOP_LOSS", "GAP_THROUGH_STOP"):
                events.append(
                    self._make_event(
                        MonitoringEventType.STOP_LOSS_HIT,
                        pt.symbol,
                        f"Stop-Loss Triggered ({pt.exit_reason}): {pt.symbol}",
                        f"Paper trade {pt.trade_id} exited at ₹{pt.exit_price or 0:.2f} | Net P&L ₹{pt.realized_pnl_inr or 0:.2f}",
                        severity="CRITICAL",
                    )
                )
            elif pt.exit_reason == "TARGET_HIT":
                events.append(
                    self._make_event(
                        MonitoringEventType.TARGET_ACHIEVED,
                        pt.symbol,
                        f"Target Achieved: {pt.symbol}",
                        f"Paper trade {pt.trade_id} hit Target 1 at ₹{pt.exit_price or 0:.2f} | Net P&L ₹{pt.realized_pnl_inr or 0:.2f}",
                        severity="INFO",
                    )
                )

        # 4. Signal Invalidations
        for inv in tracked_invalidations or []:
            sig_id = inv.get("signal_id", "")
            k = f"INV:{sig_id}"
            if k not in self._emitted_keys:
                self._emitted_keys.add(k)
                events.append(
                    self._make_event(
                        MonitoringEventType.SIGNAL_INVALIDATION,
                        str(inv.get("symbol", "")),
                        f"Signal Invalidated: {inv.get('symbol')}",
                        f"{sig_id} invalidated ({inv.get('invalidation_condition', 'Stop/structure breach')}).",
                        severity="WARNING",
                    )
                )

        return events
