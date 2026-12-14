"use client";

import { useState } from "react";
import type { PaperTradeItem, PortfolioSummaryResponse } from "@/types/market";

interface PortfolioWatchlistViewProps {
  portfolio: PortfolioSummaryResponse | null;
  loading: boolean;
  onSelectStock: (symbol: string, exchange: string) => void;
  onCreateWatchlist: (name: string) => Promise<void> | void;
  onDeleteWatchlist?: (watchlistId: string) => Promise<void> | void;
  onAddStock: (watchlistId: string, symbol: string, exchange: string) => Promise<void> | void;
  onRemoveStock: (watchlistId: string, symbol: string, exchange: string) => Promise<void> | void;
  onClosePaperTrade: (tradeId: string) => Promise<void> | void;
  onEvaluateOpenTrades?: () => Promise<void> | void;
  onOpenManualTrade: (payload: {
    symbol: string;
    exchange: string;
    side: "BUY" | "SELL";
    entry_price: number;
    quantity: number;
    stop_loss: number | null;
    target_1: number | null;
  }) => Promise<void> | void;
}

function formatINR(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `₹${val.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

export function PortfolioWatchlistView({
  portfolio,
  loading,
  onSelectStock,
  onCreateWatchlist,
  onDeleteWatchlist,
  onAddStock,
  onRemoveStock,
  onClosePaperTrade,
  onEvaluateOpenTrades,
  onOpenManualTrade,
}: PortfolioWatchlistViewProps) {
  const [newWatchlistName, setNewWatchlistName] = useState("");
  const [addSymbol, setAddSymbol] = useState("");
  const [addExchange, setAddExchange] = useState<"NSE" | "BSE">("NSE");
  const [selectedWlId, setSelectedWlId] = useState("default");
  const [busyAction, setBusyAction] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const [tradeSym, setTradeSym] = useState("RELIANCE");
  const [tradeExchange, setTradeExchange] = useState<"NSE" | "BSE">("NSE");
  const [tradeSide, setTradeSide] = useState<"BUY" | "SELL">("BUY");
  const [tradeEntry, setTradeEntry] = useState("1500");
  const [tradeQty, setTradeQty] = useState("10");
  const [tradeStop, setTradeStop] = useState("1470");
  const [tradeTarget, setTradeTarget] = useState("1545");

  if (loading && !portfolio) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-400">
        Loading personal watchlists, paper trading ledger &amp; portfolio exposure...
      </div>
    );
  }

  if (!portfolio) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-500">
        Portfolio endpoint unavailable. Verify backend server status.
      </div>
    );
  }

  const exp = portfolio.exposure;
  const activeWlId =
    portfolio.watchlists.find((w) => w.id === selectedWlId)?.id ??
    portfolio.watchlists[0]?.id ??
    "default";

  return (
    <div className="space-y-3">
      {/* Portfolio Exposure & Risk Allocation Strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Initial Capital</div>
          <div className="mt-1 font-mono text-sm font-semibold text-slate-100">
            {formatINR(exp.initial_capital_inr)}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Available Cash</div>
          <div className="mt-1 font-mono text-sm font-semibold text-sky-300">
            {formatINR(exp.available_cash_inr)}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Portfolio Exposure</div>
          <div className="mt-1 font-mono text-sm font-semibold text-slate-100">
            {formatINR(exp.invested_capital_inr)} ({exp.exposure_pct.toFixed(1)}%)
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Risk Allocation (to SL)</div>
          <div className="mt-1 font-mono text-sm font-semibold text-amber-300">
            {formatINR(exp.total_risk_to_stops_inr)} ({exp.risk_allocation_pct.toFixed(2)}%)
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Open Unrealized P&amp;L</div>
          <div
            className={`mt-1 font-mono text-sm font-semibold ${
              exp.unrealized_pnl_inr >= 0 ? "text-emerald-400" : "text-rose-400"
            }`}
          >
            {formatINR(exp.unrealized_pnl_inr)}
          </div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3">
          <div className="text-[10px] uppercase text-slate-500">Closed Realized P&amp;L</div>
          <div
            className={`mt-1 font-mono text-sm font-semibold ${
              exp.realized_pnl_inr >= 0 ? "text-emerald-400" : "text-rose-400"
            }`}
          >
            {formatINR(exp.realized_pnl_inr)}
          </div>
        </div>
      </div>

      {/* Personal Watchlists + Saved Stocks + Paper Order Entry */}
      <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-3">
        {/* Watchlists */}
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3.5">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Personal Watchlists &amp; Saved Stocks
            </h3>
            <span className="font-mono text-[10px] text-slate-400">
              {portfolio.saved_stocks.length} Saved
            </span>
          </div>

          <div className="mb-2 flex gap-1.5">
            <input
              type="text"
              value={newWatchlistName}
              onChange={(e) => setNewWatchlistName(e.target.value)}
              placeholder="New watchlist name..."
              className="flex-1 rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 text-xs text-slate-200"
            />
            <button
              type="button"
              disabled={!newWatchlistName.trim() || busyAction}
              onClick={async () => {
                if (!newWatchlistName.trim()) return;
                setBusyAction(true);
                try {
                  await onCreateWatchlist(newWatchlistName.trim());
                  setNewWatchlistName("");
                } finally {
                  setBusyAction(false);
                }
              }}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-xs text-sky-300 disabled:opacity-40"
            >
              Create
            </button>
          </div>

          <div className="mb-2 flex flex-wrap gap-1.5">
            <select
              value={activeWlId}
              onChange={(e) => setSelectedWlId(e.target.value)}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 text-xs text-slate-200"
            >
              {portfolio.watchlists.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.name} ({w.stocks.length})
                </option>
              ))}
            </select>
            {onDeleteWatchlist && activeWlId !== "default" && (
              <button
                type="button"
                disabled={busyAction}
                onClick={async () => {
                  setBusyAction(true);
                  try {
                    await onDeleteWatchlist(activeWlId);
                    setSelectedWlId("default");
                  } finally {
                    setBusyAction(false);
                  }
                }}
                title="Delete selected watchlist"
                className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-xs text-rose-300 hover:bg-rose-500/20 disabled:opacity-40"
              >
                Delete WL
              </button>
            )}
            <select
              value={addExchange}
              onChange={(e) => setAddExchange(e.target.value as "NSE" | "BSE")}
              className="rounded border border-slate-700 bg-[#0b0f17] px-1.5 py-1 font-mono text-xs text-slate-200"
            >
              <option value="NSE">NSE</option>
              <option value="BSE">BSE</option>
            </select>
            <input
              type="text"
              value={addSymbol}
              onChange={(e) => setAddSymbol(e.target.value.toUpperCase())}
              placeholder="Symbol e.g. TCS"
              className="min-w-[80px] flex-1 rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
            />
            <button
              type="button"
              disabled={!addSymbol.trim() || busyAction}
              onClick={async () => {
                if (!addSymbol.trim()) return;
                setBusyAction(true);
                try {
                  await onAddStock(activeWlId, addSymbol.trim(), addExchange);
                  setAddSymbol("");
                } finally {
                  setBusyAction(false);
                }
              }}
              className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-xs text-emerald-300 disabled:opacity-40"
            >
              Add
            </button>
          </div>

          <div className="divide-y divide-slate-800/60">
            {(portfolio.watchlists.find((w) => w.id === activeWlId)?.stocks ?? []).length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500">
                No equities in this watchlist yet. Click +WL on any stock or add a symbol above.
              </div>
            ) : (
              (portfolio.watchlists.find((w) => w.id === activeWlId)?.stocks ?? []).map((st) => {
                const up = (st.change_pct ?? 0) >= 0;
                return (
                  <div key={`${st.exchange}-${st.symbol}`} className="flex items-center justify-between py-2 text-xs">
                    <button
                      type="button"
                      onClick={() => onSelectStock(st.symbol, st.exchange)}
                      className="text-left hover:text-sky-300"
                    >
                      <div className="font-mono font-semibold text-slate-100">{st.symbol}</div>
                      <div className="text-[10px] text-slate-500">{st.sector || st.name}</div>
                    </button>
                    <div className="flex items-center gap-3 font-mono tabular-nums">
                      <div className="text-right">
                        <div className="text-slate-200">{formatINR(st.last_price)}</div>
                        {st.change_pct !== null && st.change_pct !== undefined && (
                          <div className={`text-[10px] ${up ? "text-emerald-400" : "text-rose-400"}`}>
                            {up ? "+" : ""}
                            {st.change_pct.toFixed(2)}%
                          </div>
                        )}
                      </div>
                      <button
                        type="button"
                        onClick={() => onRemoveStock(activeWlId, st.symbol, st.exchange)}
                        className="text-slate-500 hover:text-rose-400"
                      >
                        ×
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Sector Exposure Breakdown + Signal History */}
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3.5">
          <div className="mb-2 border-b border-slate-800 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Sector Exposure &amp; Risk Allocation
            </h3>
          </div>
          {Object.keys(exp.sector_exposure).length === 0 ? (
            <div className="py-5 text-center text-xs text-slate-500">
              No active open paper positions. Capital is 100% in cash.
            </div>
          ) : (
            <div className="space-y-2 font-mono text-xs">
              {Object.entries(exp.sector_exposure).map(([sec, val]) => {
                const pct = exp.invested_capital_inr > 0 ? (val / exp.invested_capital_inr) * 100 : 0;
                return (
                  <div key={sec}>
                    <div className="flex justify-between text-[11px]">
                      <span className="font-sans text-slate-300">{sec}</span>
                      <span className="text-slate-200">
                        {formatINR(val)} ({pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full rounded bg-slate-800">
                      <div className="h-full rounded bg-sky-500" style={{ width: `${Math.min(100, pct)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          <div className="mt-4 border-t border-slate-800 pt-3">
            <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              Recent Signal History ({portfolio.signal_history.length})
            </div>
            <div className="max-h-48 space-y-1.5 overflow-y-auto font-mono text-[11px]">
              {portfolio.signal_history.length === 0 ? (
                <div className="text-center font-sans text-xs text-slate-500">
                  No historical signals recorded yet.
                </div>
              ) : (
                portfolio.signal_history.slice(0, 10).map((sig, i) => (
                  <button
                    key={`${sig.signal_id || sig.symbol}-${i}`}
                    type="button"
                    onClick={() => onSelectStock(sig.symbol, sig.exchange)}
                    className="flex w-full items-center justify-between rounded bg-[#0b0f17] px-2 py-1 text-left hover:bg-slate-800/40"
                  >
                    <div>
                      <span className="font-semibold text-slate-100">{sig.symbol}</span>{" "}
                      <span
                        className={
                          sig.action === "BUY"
                            ? "text-emerald-400"
                            : sig.action === "SELL"
                              ? "text-rose-400"
                              : "text-amber-300"
                        }
                      >
                        {sig.action}
                      </span>
                    </div>
                    <div className="text-[10px] text-slate-400">
                      {formatINR(sig.risk_plan.entry_price)}
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Manual / Signal Paper Trade Entry */}
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-3.5">
          <div className="mb-2 border-b border-slate-800 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Record Paper Trade Execution
            </h3>
            <p className="text-[10px] text-slate-500">
              Valued against real backend market prices (never fabricated)
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[10px] text-slate-400">
            <label className="flex flex-col gap-0.5">
              Symbol &amp; Exchange
              <div className="flex gap-1">
                <input
                  type="text"
                  value={tradeSym}
                  onChange={(e) => setTradeSym(e.target.value.toUpperCase())}
                  className="w-full rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
                />
                <select
                  value={tradeExchange}
                  onChange={(e) => setTradeExchange(e.target.value as "NSE" | "BSE")}
                  className="rounded border border-slate-700 bg-[#0b0f17] px-1.5 py-1 font-mono text-xs text-slate-200"
                >
                  <option value="NSE">NSE</option>
                  <option value="BSE">BSE</option>
                </select>
              </div>
            </label>
            <label className="flex flex-col gap-0.5">
              Side
              <select
                value={tradeSide}
                onChange={(e) => setTradeSide(e.target.value as "BUY" | "SELL")}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              >
                <option value="BUY">BUY</option>
                <option value="SELL">SELL</option>
              </select>
            </label>
            <label className="flex flex-col gap-0.5">
              Entry Price (₹)
              <input
                type="number"
                value={tradeEntry}
                onChange={(e) => setTradeEntry(e.target.value)}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5">
              Quantity
              <input
                type="number"
                value={tradeQty}
                onChange={(e) => setTradeQty(e.target.value)}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5">
              Stop Loss (₹)
              <input
                type="number"
                value={tradeStop}
                onChange={(e) => setTradeStop(e.target.value)}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
            <label className="flex flex-col gap-0.5">
              Target 1 (₹)
              <input
                type="number"
                value={tradeTarget}
                onChange={(e) => setTradeTarget(e.target.value)}
                className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-xs text-slate-200"
              />
            </label>
          </div>
          {formError && (
            <div className="mt-2 rounded border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-300">
              {formError}
            </div>
          )}
          <button
            type="button"
            disabled={busyAction}
            onClick={async () => {
              setFormError(null);
              const entryPx = Number(tradeEntry);
              const qtyNum = Math.floor(Number(tradeQty));
              const slNum = tradeStop ? Number(tradeStop) : null;
              const t1Num = tradeTarget ? Number(tradeTarget) : null;
              if (!Number.isFinite(entryPx) || entryPx <= 0) {
                setFormError("Entry price must be greater than ₹0.");
                return;
              }
              if (!Number.isFinite(qtyNum) || qtyNum < 1) {
                setFormError("Quantity must be at least 1 share.");
                return;
              }
              if (slNum !== null && (tradeSide === "BUY" ? slNum >= entryPx : slNum <= entryPx)) {
                setFormError(
                  tradeSide === "BUY"
                    ? "For BUY orders, Stop Loss must be below Entry Price."
                    : "For SELL orders, Stop Loss must be above Entry Price."
                );
                return;
              }
              setBusyAction(true);
              try {
                await onOpenManualTrade({
                  symbol: tradeSym.trim() || "RELIANCE",
                  exchange: tradeExchange,
                  side: tradeSide,
                  entry_price: entryPx,
                  quantity: qtyNum,
                  stop_loss: slNum,
                  target_1: t1Num,
                });
              } finally {
                setBusyAction(false);
              }
            }}
            className="mt-3 w-full rounded bg-sky-600 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
          >
            {busyAction ? "Submitting..." : "Submit Paper Trade"}
          </button>
        </div>
      </div>

      {/* Open Paper Trades */}
      <TradesTable
        title="Open Paper Trades"
        trades={portfolio.open_trades}
        emptyMessage="No open paper trades. Open a trade from any AI signal or the form above."
        onSelectStock={onSelectStock}
        onCloseTrade={onClosePaperTrade}
        onEvaluate={onEvaluateOpenTrades}
      />

      {/* Closed Paper Trades */}
      <TradesTable
        title="Closed Paper Trades Ledger"
        trades={portfolio.closed_trades}
        emptyMessage="No closed paper trades recorded yet."
        onSelectStock={onSelectStock}
      />
    </div>
  );
}

function TradesTable({
  title,
  trades,
  emptyMessage,
  onSelectStock,
  onCloseTrade,
  onEvaluate,
}: {
  title: string;
  trades: PaperTradeItem[];
  emptyMessage: string;
  onSelectStock: (symbol: string, exchange: string) => void;
  onCloseTrade?: (tradeId: string) => void;
  onEvaluate?: () => void;
}) {
  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0f1623]">
      <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">{title}</h3>
        <div className="flex items-center gap-2">
          {onEvaluate && trades.length > 0 && (
            <button
              type="button"
              onClick={onEvaluate}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-300 hover:bg-sky-500/25"
            >
              Evaluate Stops &amp; Targets
            </button>
          )}
          <span className="font-mono text-[10px] text-slate-400">{trades.length} trades</span>
        </div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-left font-mono text-xs tabular-nums">
          <thead className="border-b border-slate-800 bg-[#0b0f17] text-[10px] uppercase text-slate-400">
            <tr>
              <th className="px-4 py-2">Stock</th>
              <th className="px-3 py-2">Side</th>
              <th className="px-3 py-2">Strategy</th>
              <th className="px-3 py-2 text-right">Qty</th>
              <th className="px-3 py-2 text-right">Entry</th>
              <th className="px-3 py-2 text-right">Current / Exit</th>
              <th className="px-3 py-2 text-right">Stop / T1</th>
              <th className="px-3 py-2 text-right">Costs (₹)</th>
              <th className="px-3 py-2 text-right">Net P&amp;L (₹)</th>
              <th className="px-3 py-2 text-right">Ret %</th>
              <th className="px-4 py-2 text-right">Action / Date</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {trades.length === 0 ? (
              <tr>
                <td colSpan={11} className="px-4 py-6 text-center font-sans text-xs text-slate-500">
                  {emptyMessage}
                </td>
              </tr>
            ) : (
              trades.map((tr) => {
                const pnl = tr.status === "OPEN" ? tr.unrealized_pnl_inr : tr.realized_pnl_inr;
                const up = (pnl ?? 0) >= 0;
                return (
                  <tr key={tr.trade_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-2">
                      <button
                        type="button"
                        onClick={() => onSelectStock(tr.symbol, tr.exchange)}
                        className="font-semibold text-slate-100 hover:text-sky-300"
                      >
                        {tr.symbol}
                      </button>
                    </td>
                    <td className={`px-3 py-2 ${tr.side === "BUY" ? "text-emerald-400" : "text-rose-400"}`}>
                      {tr.side}
                    </td>
                    <td className="px-3 py-2 font-sans text-[11px] text-slate-300">
                      {tr.strategy_name}
                    </td>
                    <td className="px-3 py-2 text-right">{tr.quantity}</td>
                    <td className="px-3 py-2 text-right">{formatINR(tr.entry_price)}</td>
                    <td className="px-3 py-2 text-right">
                      {formatINR(tr.status === "OPEN" ? tr.current_price : tr.exit_price)}
                    </td>
                    <td className="px-3 py-2 text-right text-[10px]">
                      <span className="text-rose-400">{formatINR(tr.stop_loss)}</span> /{" "}
                      <span className="text-emerald-400">{formatINR(tr.target_1)}</span>
                    </td>
                    <td className="px-3 py-2 text-right text-[10px] text-amber-300">
                      ₹{(tr.total_execution_cost_inr ?? 0).toFixed(2)}
                    </td>
                    <td className={`px-3 py-2 text-right ${up ? "text-emerald-400" : "text-rose-400"}`}>
                      {formatINR(pnl)}
                    </td>
                    <td className={`px-3 py-2 text-right ${up ? "text-emerald-400" : "text-rose-400"}`}>
                      {tr.return_pct !== null && tr.return_pct !== undefined
                        ? `${tr.return_pct >= 0 ? "+" : ""}${tr.return_pct.toFixed(2)}%`
                        : "—"}
                    </td>
                    <td className="px-4 py-2 text-right">
                      {tr.status === "OPEN" && onCloseTrade ? (
                        <button
                          type="button"
                          onClick={() => onCloseTrade(tr.trade_id)}
                          className="rounded border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-sans text-[10px] text-rose-300 hover:bg-rose-500/25"
                        >
                          Close @ LTP
                        </button>
                      ) : (
                        <span className="text-[10px] text-slate-500">
                          {tr.exit_reason ? `${tr.exit_reason} · ` : ""}
                          {new Date(tr.closed_at || tr.opened_at).toLocaleDateString()}
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
