"""Real Backend Persistence Service for Watchlists, Saved Screeners, Paper Portfolio & Performance."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.engines.backtesting.costs import ExecutionCostCalculator, ExecutionCostConfig
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine, get_shared_data_engine
from app.services.state_store import get_state_store
from app.schemas.terminal import (
    MonthlyPerfRow,
    PaperTradeCloseRequest,
    PaperTradeOpenRequest,
    PaperTradeOut,
    PerformanceMetricsBlock,
    PortfolioExposureOut,
    RegimePerfRow,
    SavedScreenerCreateRequest,
    SavedScreenerOut,
    StrategyPerfRow,
    WatchlistOut,
    WatchlistStockItem,
)

DEFAULT_STATE_PATH = Path(__file__).resolve().parents[2] / "data" / "terminal_state.json"


class PortfolioStateService:
    """Persists personal watchlists, saved screeners, and honest paper trading ledger in JSON."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        data_engine: Optional[IndianStockDataEngine] = None,
        initial_capital_inr: float = 1_000_000.0,
    ) -> None:
        self.state_path = state_path or DEFAULT_STATE_PATH
        self._store = get_state_store("terminal_state", self.state_path)
        self.data_engine = data_engine or get_shared_data_engine()
        self.initial_capital_inr = initial_capital_inr
        self.cost_calc = ExecutionCostCalculator()

    def _default_state(self) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        return {
            "initial_capital_inr": self.initial_capital_inr,
            "watchlists": [{"id": "default", "name": "Core Watchlist", "stocks": [], "created_at": now_iso}],
            "saved_stocks": [],
            "saved_screeners": [],
            "paper_trades": [],
        }

    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            return self._default_state()
        data.setdefault("initial_capital_inr", self.initial_capital_inr)
        data.setdefault("watchlists", [])
        data.setdefault("saved_stocks", [])
        data.setdefault("saved_screeners", [])
        data.setdefault("paper_trades", [])
        return data

    def _save(self, state: Dict[str, Any]) -> None:
        self._store.write(state)

    def _prefetch_quote_map(self, pairs: List[tuple[str, str]]) -> Dict[tuple[str, str], Dict[str, Any]]:
        unique = list(dict.fromkeys((s.strip().upper(), e.strip().upper()) for s, e in pairs if s))
        if not unique:
            return {}
        reports = self.data_engine.fetch_batch_ohlcv(unique, timeframe="1d", period="1mo", min_bars=1, max_workers=6)
        out: Dict[tuple[str, str], Dict[str, Any]] = {}
        for sym, exch in unique:
            meta = self.data_engine.get_instrument_meta(sym, exch)
            rep = reports.get((sym, exch))
            price: Optional[float] = None
            chg_pct: Optional[float] = None
            if rep and rep.passed and len(rep.cleaned_df) >= 1:
                closes = rep.cleaned_df["close"]
                price = round(float(closes.iloc[-1]), 2)
                if len(closes) >= 2 and float(closes.iloc[-2]) > 0:
                    chg_pct = round(((float(closes.iloc[-1]) / float(closes.iloc[-2])) - 1.0) * 100.0, 2)
            out[(sym, exch)] = {
                "symbol": meta.symbol,
                "exchange": meta.exchange,
                "name": meta.name,
                "sector": meta.sector,
                "last_price": price,
                "change_pct": chg_pct,
            }
        return out

    def _quote_snapshot(self, symbol: str, exchange: str) -> Dict[str, Any]:
        meta = self.data_engine.get_instrument_meta(symbol, exchange)
        price: Optional[float] = None
        chg_pct: Optional[float] = None
        try:
            rep = self.data_engine.fetch_ohlcv(symbol=symbol, timeframe="1d", exchange=exchange, period="1mo", min_bars=2)
            if rep.passed and len(rep.cleaned_df) >= 1:
                closes = rep.cleaned_df["close"]
                price = round(float(closes.iloc[-1]), 2)
                if len(closes) >= 2 and float(closes.iloc[-2]) > 0:
                    chg_pct = round(((float(closes.iloc[-1]) / float(closes.iloc[-2])) - 1.0) * 100.0, 2)
        except Exception:
            pass
        return {
            "symbol": meta.symbol,
            "exchange": meta.exchange,
            "name": meta.name,
            "sector": meta.sector,
            "last_price": price,
            "change_pct": chg_pct,
        }

    # --- Watchlists & Saved Stocks ---

    def create_watchlist(self, name: str) -> WatchlistOut:
        state = self._load()
        wl_id = f"wl-{uuid.uuid4().hex[:8]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        record = {"id": wl_id, "name": name.strip(), "stocks": [], "created_at": now_iso}
        state["watchlists"].append(record)
        self._save(state)
        return WatchlistOut(**record)

    def add_stock_to_watchlist(self, watchlist_id: str, symbol: str, exchange: str = "NSE") -> List[WatchlistOut]:
        state = self._load()
        sym = symbol.strip().upper()
        exch = exchange.strip().upper()
        now_iso = datetime.now(timezone.utc).isoformat()

        target_wl = next((w for w in state["watchlists"] if w["id"] == watchlist_id), None)
        if target_wl is None:
            if state["watchlists"]:
                target_wl = state["watchlists"][0]
            else:
                target_wl = {"id": "default", "name": "Core Watchlist", "stocks": [], "created_at": now_iso}
                state["watchlists"].append(target_wl)

        if not any(s["symbol"] == sym and s["exchange"] == exch for s in target_wl["stocks"]):
            target_wl["stocks"].append({"symbol": sym, "exchange": exch, "added_at": now_iso})

        if not any(s["symbol"] == sym and s["exchange"] == exch for s in state["saved_stocks"]):
            state["saved_stocks"].append({"symbol": sym, "exchange": exch, "added_at": now_iso})

        self._save(state)
        return self.list_watchlists()

    def delete_watchlist(self, watchlist_id: str) -> List[WatchlistOut]:
        state = self._load()
        if watchlist_id == "default":
            raise ValueError("Cannot delete default watchlist.")
        state["watchlists"] = [w for w in state["watchlists"] if w["id"] != watchlist_id]
        self._save(state)
        return self.list_watchlists()

    def remove_stock_from_watchlist(self, watchlist_id: str, symbol: str, exchange: str = "NSE") -> List[WatchlistOut]:
        state = self._load()
        sym = symbol.strip().upper()
        exch = exchange.strip().upper()
        for wl in state["watchlists"]:
            if wl["id"] == watchlist_id or watchlist_id == "ALL":
                wl["stocks"] = [s for s in wl["stocks"] if not (s["symbol"] == sym and s["exchange"] == exch)]
        still_referenced = any(
            s["symbol"] == sym and s.get("exchange", "NSE") == exch
            for wl in state["watchlists"]
            for s in wl.get("stocks", [])
        )
        if not still_referenced or watchlist_id == "ALL":
            state["saved_stocks"] = [
                s for s in state["saved_stocks"] if not (s["symbol"] == sym and s.get("exchange", "NSE") == exch)
            ]
        self._save(state)
        return self.list_watchlists()

    def list_watchlists(self, quote_map: Optional[Dict[tuple[str, str], Dict[str, Any]]] = None) -> List[WatchlistOut]:
        state = self._load()
        qmap = quote_map
        if qmap is None:
            pairs = [
                (st["symbol"], st.get("exchange", "NSE"))
                for wl in state["watchlists"]
                for st in wl.get("stocks", [])
            ]
            qmap = self._prefetch_quote_map(pairs)
        out: List[WatchlistOut] = []
        for wl in state["watchlists"]:
            enriched_stocks: List[WatchlistStockItem] = []
            for st in wl.get("stocks", []):
                key = (st["symbol"].strip().upper(), st.get("exchange", "NSE").strip().upper())
                snap = qmap.get(key) or self._quote_snapshot(*key)
                enriched_stocks.append(WatchlistStockItem(**snap, added_at=st["added_at"]))
            out.append(
                WatchlistOut(
                    id=wl["id"],
                    name=wl["name"],
                    stocks=enriched_stocks,
                    created_at=wl["created_at"],
                )
            )
        return out

    def list_saved_stocks(self, quote_map: Optional[Dict[tuple[str, str], Dict[str, Any]]] = None) -> List[WatchlistStockItem]:
        state = self._load()
        stocks = state.get("saved_stocks", [])
        qmap = quote_map
        if qmap is None:
            pairs = [(st["symbol"], st.get("exchange", "NSE")) for st in stocks]
            qmap = self._prefetch_quote_map(pairs)
        res: List[WatchlistStockItem] = []
        for st in stocks:
            key = (st["symbol"].strip().upper(), st.get("exchange", "NSE").strip().upper())
            snap = qmap.get(key) or self._quote_snapshot(*key)
            res.append(WatchlistStockItem(**snap, added_at=st["added_at"]))
        return res

    def is_watched(self, symbol: str, exchange: str = "NSE") -> bool:
        """Check saved/watchlist membership without fetching quotes."""
        state = self._load()
        key = (symbol.strip().upper(), exchange.strip().upper())
        return any(
            (str(stock.get("symbol", "")).upper(), str(stock.get("exchange", "NSE")).upper()) == key
            for stock in state.get("saved_stocks", [])
        ) or any(
            (str(stock.get("symbol", "")).upper(), str(stock.get("exchange", "NSE")).upper()) == key
            for watchlist in state.get("watchlists", [])
            for stock in watchlist.get("stocks", [])
        )

    # --- Saved Screeners ---

    def list_saved_screeners(self) -> List[SavedScreenerOut]:
        state = self._load()
        return [SavedScreenerOut(**item) for item in state.get("saved_screeners", [])]

    def save_screener(self, req: SavedScreenerCreateRequest) -> SavedScreenerOut:
        state = self._load()
        rec = {
            "id": f"scr-{uuid.uuid4().hex[:8]}",
            "name": req.name.strip(),
            "filters": req.filters,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        state["saved_screeners"].append(rec)
        self._save(state)
        return SavedScreenerOut(**rec)

    def delete_saved_screener(self, screener_id: str) -> List[SavedScreenerOut]:
        state = self._load()
        state["saved_screeners"] = [s for s in state.get("saved_screeners", []) if s["id"] != screener_id]
        self._save(state)
        return self.list_saved_screeners()

    # --- Paper Trading Ledger & Exposure ---

    def open_paper_trade(self, req: PaperTradeOpenRequest, regime: str = "UNKNOWN") -> PaperTradeOut:
        state = self._load()
        side = req.side.upper()
        if req.stop_loss is not None:
            if side == "BUY" and req.stop_loss >= req.entry_price:
                raise ValueError("For BUY paper trades, stop_loss must be strictly below entry_price.")
            if side == "SELL" and req.stop_loss <= req.entry_price:
                raise ValueError("For SELL paper trades, stop_loss must be strictly above entry_price.")
        if req.target_1 is not None:
            if side == "BUY" and req.target_1 <= req.entry_price:
                raise ValueError("For BUY paper trades, target_1 must be above entry_price.")
            if side == "SELL" and req.target_1 >= req.entry_price:
                raise ValueError("For SELL paper trades, target_1 must be below entry_price.")

        now_iso = datetime.now(timezone.utc).isoformat()
        allocated = round(req.entry_price * req.quantity, 2)
        risk_per_share = abs(req.entry_price - req.stop_loss) if req.stop_loss else req.entry_price * 0.02
        risk_inr = round(risk_per_share * req.quantity, 2)
        mode = "INTRADAY" if req.horizon.value in ("scalping", "intraday") else "DELIVERY"
        leg_in = self.cost_calc.calculate_leg(
            side=side,
            gross_price=req.entry_price,
            quantity=req.quantity,
            is_opening=True,
            mode=mode,
        )

        # Check available paper capital before opening new position
        init_cap = float(state.get("initial_capital_inr", self.initial_capital_inr))
        open_invested = sum(float(t.get("allocated_capital_inr", 0.0)) for t in state.get("paper_trades", []) if t.get("status") == "OPEN")
        closed_realized = 0.0
        for t in state.get("paper_trades", []):
            if t.get("status") == "CLOSED" and t.get("exit_price") is not None:
                ht = self._hydrate_trade(t)
                closed_realized += float(ht.realized_pnl_inr or 0.0)
        avail_cash = (init_cap + closed_realized) - open_invested
        if (allocated + leg_in.total_cost_inr) > avail_cash:
            raise ValueError(
                f"Insufficient available paper capital (₹{avail_cash:,.2f} available vs ₹{allocated + leg_in.total_cost_inr:,.2f} required)."
            )

        rec = {
            "trade_id": f"PT-{uuid.uuid4().hex[:8].upper()}",
            "symbol": req.symbol.strip().upper(),
            "exchange": req.exchange.strip().upper(),
            "side": req.side,
            "horizon": req.horizon.value,
            "strategy_name": req.strategy_name,
            "signal_id": req.signal_id,
            "regime_at_entry": regime,
            "entry_price": round(req.entry_price, 2),
            "exit_price": None,
            "quantity": req.quantity,
            "stop_loss": round(req.stop_loss, 2) if req.stop_loss else None,
            "target_1": round(req.target_1, 2) if req.target_1 else None,
            "allocated_capital_inr": allocated,
            "risk_to_stop_inr": risk_inr,
            "entry_cost_inr": leg_in.total_cost_inr,
            "exit_cost_inr": 0.0,
            "total_execution_cost_inr": leg_in.total_cost_inr,
            "status": "OPEN",
            "exit_reason": None,
            "opened_at": now_iso,
            "closed_at": None,
            "notes": req.notes,
        }
        state["paper_trades"].append(rec)
        self._save(state)
        return self._hydrate_trade(rec)

    def close_paper_trade(self, trade_id: str, req: PaperTradeCloseRequest) -> PaperTradeOut:
        state = self._load()
        rec = next((t for t in state["paper_trades"] if t["trade_id"] == trade_id), None)
        if rec is None:
            raise ValueError(f"Paper trade {trade_id} not found")
        if rec["status"] == "CLOSED":
            return self._hydrate_trade(rec)

        exit_px = req.exit_price
        if exit_px is None:
            snap = self._quote_snapshot(rec["symbol"], rec["exchange"])
            exit_px = snap["last_price"] or rec["entry_price"]

        mode = "INTRADAY" if rec.get("horizon", "short_term") in ("scalping", "intraday") else "DELIVERY"
        exit_side = "SELL" if rec["side"] == "BUY" else "BUY"
        leg_out = self.cost_calc.calculate_leg(
            side=exit_side,
            gross_price=float(exit_px),
            quantity=int(rec["quantity"]),
            is_opening=False,
            mode=mode,
        )
        entry_cost = float(rec.get("entry_cost_inr", 0.0))

        rec["exit_price"] = round(float(exit_px), 2)
        rec["exit_cost_inr"] = leg_out.total_cost_inr
        rec["total_execution_cost_inr"] = round(entry_cost + leg_out.total_cost_inr, 2)
        rec["status"] = "CLOSED"
        rec["exit_reason"] = req.exit_reason
        rec["closed_at"] = datetime.now(timezone.utc).isoformat()
        self._save(state)
        return self._hydrate_trade(rec)

    def evaluate_open_trades_against_market(self) -> List[PaperTradeOut]:
        """Check open paper trades against latest bars for stop-loss, gap-through-stop & target hits."""
        state = self._load()
        updated: List[PaperTradeOut] = []
        changed = False
        for rec in state.get("paper_trades", []):
            if rec.get("status") != "OPEN":
                continue
            try:
                rep = self.data_engine.fetch_ohlcv(rec["symbol"], timeframe="1d", exchange=rec.get("exchange", "NSE"), period="1mo", min_bars=2)
                if not rep.passed or rep.cleaned_df.empty:
                    continue
                bar = rep.cleaned_df.iloc[-1]
                bar_open = float(bar["open"])
                bar_high = float(bar["high"])
                bar_low = float(bar["low"])
            except Exception:
                continue

            stop_px = rec.get("stop_loss")
            tgt_px = rec.get("target_1")
            side = rec["side"]
            hit_price = None
            hit_reason = None

            if side == "BUY":
                if stop_px and bar_open <= stop_px:
                    hit_price, hit_reason = bar_open, "GAP_THROUGH_STOP"
                elif stop_px and bar_low <= stop_px:
                    hit_price, hit_reason = stop_px, "STOP_LOSS"
                elif tgt_px and bar_high >= tgt_px:
                    hit_price, hit_reason = tgt_px, "TARGET_HIT"
            else:
                if stop_px and bar_open >= stop_px:
                    hit_price, hit_reason = bar_open, "GAP_THROUGH_STOP"
                elif stop_px and bar_high >= stop_px:
                    hit_price, hit_reason = stop_px, "STOP_LOSS"
                elif tgt_px and bar_low <= tgt_px:
                    hit_price, hit_reason = tgt_px, "TARGET_HIT"

            if hit_price is not None and hit_reason is not None:
                mode = "INTRADAY" if rec.get("horizon", "short_term") in ("scalping", "intraday") else "DELIVERY"
                exit_side = "SELL" if side == "BUY" else "BUY"
                leg_out = self.cost_calc.calculate_leg(
                    side=exit_side,
                    gross_price=float(hit_price),
                    quantity=int(rec["quantity"]),
                    is_opening=False,
                    mode=mode,
                )
                rec["exit_price"] = round(float(hit_price), 2)
                rec["exit_cost_inr"] = leg_out.total_cost_inr
                rec["total_execution_cost_inr"] = round(float(rec.get("entry_cost_inr", 0.0)) + leg_out.total_cost_inr, 2)
                rec["status"] = "CLOSED"
                rec["exit_reason"] = hit_reason
                rec["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                updated.append(self._hydrate_trade(rec))

        if changed:
            self._save(state)
        return updated

    def _hydrate_trade(
        self, rec: Dict[str, Any], quote_map: Optional[Dict[tuple[str, str], Dict[str, Any]]] = None
    ) -> PaperTradeOut:
        entry = float(rec["entry_price"])
        qty = int(rec["quantity"])
        side = rec["side"]
        sign = 1.0 if side == "BUY" else -1.0
        entry_cost = float(rec.get("entry_cost_inr", 0.0))
        exit_cost = float(rec.get("exit_cost_inr", 0.0))
        total_cost = float(rec.get("total_execution_cost_inr", entry_cost + exit_cost))

        if rec["status"] == "CLOSED" and rec["exit_price"] is not None:
            exit_p = float(rec["exit_price"])
            gross = round((exit_p - entry) * qty * sign, 2)
            net_realized = round(gross - total_cost, 2)
            ret_pct = round((net_realized / max(entry * qty, 1.0)) * 100.0, 2) if entry else 0.0
            payload = dict(rec)
            payload.pop("entry_cost_inr", None)
            payload.pop("exit_cost_inr", None)
            payload.pop("total_execution_cost_inr", None)
            return PaperTradeOut(
                **payload,
                entry_cost_inr=entry_cost,
                exit_cost_inr=exit_cost,
                total_execution_cost_inr=total_cost,
                gross_pnl_inr=gross,
                current_price=exit_p,
                unrealized_pnl_inr=0.0,
                realized_pnl_inr=net_realized,
                return_pct=ret_pct,
            )

        key = (rec["symbol"].strip().upper(), rec.get("exchange", "NSE").strip().upper())
        snap = (quote_map.get(key) if quote_map is not None else None) or self._quote_snapshot(*key)
        cur = snap["last_price"]
        gross_un = None
        unrealized = None
        ret_pct = None
        if cur is not None:
            gross_un = round((cur - entry) * qty * sign, 2)
            unrealized = round(gross_un - entry_cost, 2)
            ret_pct = round((unrealized / max(entry * qty, 1.0)) * 100.0, 2) if entry else 0.0

        payload = dict(rec)
        payload.pop("entry_cost_inr", None)
        payload.pop("exit_cost_inr", None)
        payload.pop("total_execution_cost_inr", None)
        return PaperTradeOut(
            **payload,
            entry_cost_inr=entry_cost,
            exit_cost_inr=exit_cost,
            total_execution_cost_inr=total_cost,
            gross_pnl_inr=gross_un,
            current_price=cur,
            unrealized_pnl_inr=unrealized,
            realized_pnl_inr=None,
            return_pct=ret_pct,
        )

    def get_portfolio_view(self) -> Dict[str, Any]:
        state = self._load()
        pairs: List[tuple[str, str]] = [
            (t["symbol"], t.get("exchange", "NSE"))
            for t in state.get("paper_trades", [])
            if t.get("status") == "OPEN"
        ]
        pairs.extend((st["symbol"], st.get("exchange", "NSE")) for st in state.get("saved_stocks", []))
        for wl in state.get("watchlists", []):
            pairs.extend((st["symbol"], st.get("exchange", "NSE")) for st in wl.get("stocks", []))
        quote_map = self._prefetch_quote_map(pairs)

        hydrated = [self._hydrate_trade(t, quote_map=quote_map) for t in state.get("paper_trades", [])]
        open_trades = [t for t in hydrated if t.status == "OPEN"]
        closed_trades = [t for t in hydrated if t.status == "CLOSED"]

        init_cap = float(state.get("initial_capital_inr", self.initial_capital_inr))
        invested = round(sum(t.allocated_capital_inr for t in open_trades), 2)
        risk_sum = round(sum(t.risk_to_stop_inr for t in open_trades), 2)
        unrealized = round(sum(t.unrealized_pnl_inr or 0.0 for t in open_trades), 2)
        realized = round(sum(t.realized_pnl_inr or 0.0 for t in closed_trades), 2)

        equity = max(init_cap + realized, 1.0)
        avail_cash = round(equity - invested, 2)
        exposure_pct = round((invested / equity) * 100.0, 2)
        risk_alloc_pct = round((risk_sum / equity) * 100.0, 2)

        sector_exp: Dict[str, float] = {}
        for t in open_trades:
            meta = self.data_engine.get_instrument_meta(t.symbol, t.exchange)
            sec = meta.sector or "Other"
            sector_exp[sec] = round(sector_exp.get(sec, 0.0) + t.allocated_capital_inr, 2)

        exposure = PortfolioExposureOut(
            initial_capital_inr=init_cap,
            available_cash_inr=avail_cash,
            invested_capital_inr=invested,
            exposure_pct=exposure_pct,
            total_risk_to_stops_inr=risk_sum,
            risk_allocation_pct=risk_alloc_pct,
            open_positions_count=len(open_trades),
            closed_trades_count=len(closed_trades),
            unrealized_pnl_inr=unrealized,
            realized_pnl_inr=realized,
            sector_exposure=sector_exp,
        )

        return {
            "watchlists": self.list_watchlists(quote_map=quote_map),
            "saved_stocks": self.list_saved_stocks(quote_map=quote_map),
            "open_trades": sorted(open_trades, key=lambda x: x.opened_at, reverse=True),
            "closed_trades": sorted(closed_trades, key=lambda x: x.closed_at or x.opened_at, reverse=True),
            "exposure": exposure,
        }

    def compute_paper_performance(self) -> PerformanceMetricsBlock:
        """Compute performance metrics strictly from actual closed paper trades (never fabricated)."""
        state = self._load()
        init_cap = float(state.get("initial_capital_inr", self.initial_capital_inr))
        closed = [self._hydrate_trade(t) for t in state.get("paper_trades", []) if t.get("status") == "CLOSED"]

        if not closed:
            return PerformanceMetricsBlock(
                source_label="Live Paper Trading Ledger",
                note="No closed paper trades recorded yet. Open and close paper trades from live signals to track real execution performance.",
            )

        closed_sorted = sorted(closed, key=lambda t: t.closed_at or t.opened_at)
        pnls = [float(t.realized_pnl_inr or 0.0) for t in closed_sorted]
        rets = [float(t.return_pct or 0.0) for t in closed_sorted]

        wins = [p for p in pnls if p > 0]
        losses = [abs(p) for p in pnls if p < 0]
        win_rets = [r for r in rets if r > 0]
        loss_rets = [abs(r) for r in rets if r < 0]

        n_trades = len(closed_sorted)
        win_rate = round(len(wins) / n_trades * 100.0, 2)
        pf = round(sum(wins) / sum(losses), 2) if losses else (99.99 if wins else 0.0)
        avg_ret = round(float(np.mean(rets)), 2)
        avg_loss = round(float(np.mean(loss_rets)), 2) if loss_rets else 0.0
        p_w = len(wins) / n_trades
        avg_w_ret = float(np.mean(win_rets)) if win_rets else 0.0
        expectancy = round(p_w * avg_w_ret - (1.0 - p_w) * avg_loss, 2)

        # Equity curve & drawdown
        cap = init_cap
        eq = [cap]
        for p in pnls:
            cap += p
            eq.append(cap)
        eq_arr = np.asarray(eq, dtype=float)
        run_max = np.maximum.accumulate(eq_arr)
        max_dd = round(float(np.max(((run_max - eq_arr) / np.where(run_max > 0, run_max, 1.0)) * 100.0)), 2)
        total_ret = round(((cap / init_cap) - 1.0) * 100.0, 2)

        ret_series = pd.Series(eq_arr).pct_change().dropna()
        sharpe = 0.0
        sortino = 0.0
        if len(ret_series) >= 2 and ret_series.std(ddof=1) > 0:
            sharpe = round(float((ret_series.mean() / ret_series.std(ddof=1)) * np.sqrt(252)), 2)
        down = ret_series[ret_series < 0]
        if len(down) >= 2 and down.std(ddof=1) > 0:
            sortino = round(float((ret_series.mean() / down.std(ddof=1)) * np.sqrt(252)), 2)

        # Monthly, strategy, and regime breakdown
        monthly_map: Dict[str, List[PaperTradeOut]] = {}
        strat_map: Dict[str, List[PaperTradeOut]] = {}
        regime_map: Dict[str, List[PaperTradeOut]] = {}
        for t in closed_sorted:
            m_key = (t.closed_at or t.opened_at)[:7]
            monthly_map.setdefault(m_key, []).append(t)
            strat_map.setdefault(t.strategy_name, []).append(t)
            regime_map.setdefault(t.regime_at_entry, []).append(t)

        monthly_rows = [
            MonthlyPerfRow(
                month=m,
                trades=len(ts),
                win_rate_pct=round(sum(1 for t in ts if (t.realized_pnl_inr or 0) > 0) / len(ts) * 100.0, 2),
                return_pct=round(sum(t.return_pct or 0.0 for t in ts), 2),
                pnl=round(sum(t.realized_pnl_inr or 0.0 for t in ts), 2),
            )
            for m, ts in sorted(monthly_map.items())
        ]
        strat_rows = []
        for s_name, ts in strat_map.items():
            s_wins = [float(t.realized_pnl_inr or 0.0) for t in ts if (t.realized_pnl_inr or 0.0) > 0]
            s_loss = [abs(float(t.realized_pnl_inr or 0.0)) for t in ts if (t.realized_pnl_inr or 0.0) < 0]
            s_pf = round(sum(s_wins) / sum(s_loss), 2) if s_loss else (99.99 if s_wins else 0.0)
            strat_rows.append(
                StrategyPerfRow(
                    strategy_name=s_name,
                    trades=len(ts),
                    win_rate_pct=round(len(s_wins) / len(ts) * 100.0, 2),
                    avg_return_pct=round(float(np.mean([t.return_pct or 0.0 for t in ts])), 2),
                    profit_factor=s_pf,
                    total_pnl=round(sum(t.realized_pnl_inr or 0.0 for t in ts), 2),
                )
            )
        regime_rows = [
            RegimePerfRow(
                regime=r,
                trades=len(ts),
                win_rate_pct=round(sum(1 for t in ts if (t.realized_pnl_inr or 0) > 0) / len(ts) * 100.0, 2),
                avg_return_pct=round(float(np.mean([t.return_pct or 0.0 for t in ts])), 2),
                pnl=round(sum(t.realized_pnl_inr or 0.0 for t in ts), 2),
            )
            for r, ts in regime_map.items()
        ]

        max_consec = 0
        cur_streak = 0
        for p in pnls:
            if p < 0:
                cur_streak += 1
                max_consec = max(max_consec, cur_streak)
            else:
                cur_streak = 0

        gross_sum = sum(float(t.gross_pnl_inr or 0.0) for t in closed_sorted)
        cost_sum = sum(float(t.total_execution_cost_inr or 0.0) for t in closed_sorted)
        gross_ret_pct = round((gross_sum / init_cap) * 100.0, 2) if init_cap > 0 else 0.0
        calmar = round(total_ret / max_dd, 2) if max_dd > 0 else 0.0
        avg_win_pct = round(avg_w_ret, 2)

        return PerformanceMetricsBlock(
            source_label="Live Paper Trading Ledger",
            bars_evaluated=0,
            total_trades=n_trades,
            independent_trades=n_trades,
            win_rate_pct=win_rate,
            profit_factor=pf,
            expectancy_pct=expectancy,
            max_drawdown_pct=max_dd,
            avg_return_pct=avg_ret,
            avg_winning_trade_pct=avg_win_pct,
            avg_loss_pct=avg_loss,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            calmar_ratio=calmar,
            max_consecutive_losses=max_consec,
            gross_return_pct=gross_ret_pct,
            total_execution_costs_inr=round(cost_sum, 2),
            total_return_pct=total_ret,
            monthly_performance=monthly_rows,
            strategy_performance=strat_rows,
            regime_performance=regime_rows,
            note="Computed strictly from recorded paper trading executions after Indian execution costs.",
        )

    def compare_live_vs_backtest(self, backtested: PerformanceMetricsBlock) -> Dict[str, Any]:
        """Compare live paper-trading statistics against backtest expectations."""
        paper = self.compute_paper_performance()
        if paper.total_trades == 0:
            return {
                "status": "NO_LIVE_PAPER_TRADES",
                "live_trades": 0,
                "backtest_win_rate_pct": backtested.win_rate_pct,
                "backtest_expectancy_pct": backtested.expectancy_pct,
                "live_win_rate_pct": None,
                "live_expectancy_pct": None,
                "win_rate_diff_pct": None,
                "expectancy_diff_pct": None,
                "note": "No closed paper trades yet to compare against backtest expectations.",
            }
        wr_diff = round(paper.win_rate_pct - backtested.win_rate_pct, 2)
        exp_diff = round(paper.expectancy_pct - backtested.expectancy_pct, 2)
        aligned = paper.expectancy_pct >= 0 and exp_diff >= -1.5
        return {
            "status": "ALIGNED" if aligned else "DIVERGENT",
            "live_trades": paper.total_trades,
            "backtest_win_rate_pct": backtested.win_rate_pct,
            "backtest_expectancy_pct": backtested.expectancy_pct,
            "live_win_rate_pct": paper.win_rate_pct,
            "live_expectancy_pct": paper.expectancy_pct,
            "win_rate_diff_pct": wr_diff,
            "expectancy_diff_pct": exp_diff,
            "note": (
                "Live paper-trading expectancy aligns with backtest expectations."
                if aligned
                else "Live paper performance diverges negatively from backtested expectancy; review execution costs and regime fit."
            ),
        }


_SHARED_PORTFOLIO_SERVICE: Optional[PortfolioStateService] = None


def get_shared_portfolio_service() -> PortfolioStateService:
    global _SHARED_PORTFOLIO_SERVICE
    if _SHARED_PORTFOLIO_SERVICE is None:
        _SHARED_PORTFOLIO_SERVICE = PortfolioStateService()
    return _SHARED_PORTFOLIO_SERVICE
