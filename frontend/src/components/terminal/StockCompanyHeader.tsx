"use client";

import Link from "next/link";
import type { InstrumentItem, SignalOut } from "@/types/market";

interface StockCompanyHeaderProps {
  instrument: InstrumentItem | null;
  symbol: string;
  exchange: string;
  lastPrice: number | null;
  technical: Record<string, number | string | null> | null;
  historicalSignals: SignalOut[];
  onSaveToWatchlist?: (symbol: string, exchange: string) => void;
}

export function StockCompanyHeader({
  instrument,
  symbol,
  exchange,
  lastPrice,
  technical,
  historicalSignals,
  onSaveToWatchlist,
}: StockCompanyHeaderProps) {
  return (
    <div className="space-y-3">
      {/* Company Identity & Technical Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800/90 bg-[#0f1623] px-4 py-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-mono text-base font-bold text-slate-100">{symbol}</h2>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              {exchange}
            </span>
            {instrument?.sector && (
              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300">
                {instrument.sector}
              </span>
            )}
            {instrument?.isin && (
              <span className="font-mono text-[10px] text-slate-500">ISIN: {instrument.isin}</span>
            )}
            {instrument?.fno_ban_active && (
              <span className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 font-mono text-[10px] text-rose-300">
                F&amp;O BAN
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-400">
            {instrument?.name || symbol} · Tick ₹{instrument?.tick_size ?? 0.05} · Lot {instrument?.lot_size ?? 1}
            {instrument?.index_memberships?.length ? ` · ${instrument.index_memberships.slice(0, 3).join(", ")}` : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {technical && (
            <div className="grid grid-cols-4 gap-2 font-mono text-[10px] tabular-nums">
              <div className="rounded border border-slate-800 bg-[#0b0f17] px-2 py-1">
                <div className="text-slate-500">RSI(14)</div>
                <div className="text-slate-200">{Number(technical.rsi_14 ?? 0).toFixed(1)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-[#0b0f17] px-2 py-1">
                <div className="text-slate-500">ADX(14)</div>
                <div className="text-slate-200">{Number(technical.adx_14 ?? 0).toFixed(1)}</div>
              </div>
              <div className="rounded border border-slate-800 bg-[#0b0f17] px-2 py-1">
                <div className="text-slate-500">ATR %</div>
                <div className="text-slate-200">{Number(technical.atr_pct ?? 0).toFixed(2)}%</div>
              </div>
              <div className="rounded border border-slate-800 bg-[#0b0f17] px-2 py-1">
                <div className="text-slate-500">MACD Hist</div>
                <div
                  className={
                    Number(technical.macd_hist ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"
                  }
                >
                  {Number(technical.macd_hist ?? 0).toFixed(2)}
                </div>
              </div>
            </div>
          )}

          <div className="flex items-center gap-2">
            {lastPrice !== null && (
              <span className="font-mono text-sm font-bold text-slate-100">
                ₹{lastPrice.toLocaleString("en-IN", { minimumFractionDigits: 2 })}
              </span>
            )}
            {onSaveToWatchlist && (
              <button
                type="button"
                onClick={() => onSaveToWatchlist(symbol, exchange)}
                className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-500/60 hover:text-sky-300"
              >
                + Watchlist
              </button>
            )}
            <Link
              href={`/stock/${encodeURIComponent(symbol)}`}
              className="rounded border border-sky-500/40 bg-sky-500/10 px-2.5 py-1 text-[11px] text-sky-300 hover:bg-sky-500/20"
            >
              Dedicated Page ↗
            </Link>
          </div>
        </div>
      </div>

      {/* Historical Signals for Stock */}
      {historicalSignals.length > 0 && (
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Historical Signals ({symbol})
            </h3>
            <span className="font-mono text-[10px] text-slate-500">
              {historicalSignals.length} records
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-[11px] tabular-nums">
              <thead className="border-b border-slate-800 text-[10px] text-slate-500">
                <tr>
                  <th className="py-1.5 pr-3">Generated</th>
                  <th className="py-1.5 pr-3">Action</th>
                  <th className="py-1.5 pr-3">Horizon</th>
                  <th className="py-1.5 pr-3">Strategy</th>
                  <th className="py-1.5 pr-3 text-right">Entry</th>
                  <th className="py-1.5 pr-3 text-right">Stop</th>
                  <th className="py-1.5 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {historicalSignals.slice(0, 8).map((hs, idx) => (
                  <tr key={`${hs.signal_id || hs.generated_at}-${idx}`}>
                    <td className="py-1.5 pr-3 text-slate-400">
                      {new Date(hs.generated_at).toLocaleString()}
                    </td>
                    <td
                      className={`py-1.5 pr-3 font-semibold ${
                        hs.action === "BUY"
                          ? "text-emerald-400"
                          : hs.action === "SELL"
                            ? "text-rose-400"
                            : "text-amber-300"
                      }`}
                    >
                      {hs.action}
                    </td>
                    <td className="py-1.5 pr-3 text-slate-300">{hs.horizon}</td>
                    <td className="py-1.5 pr-3 font-sans text-slate-300">
                      {hs.strategy_name || "Confluence"}
                    </td>
                    <td className="py-1.5 pr-3 text-right text-slate-200">
                      ₹{hs.risk_plan.entry_price.toFixed(2)}
                    </td>
                    <td className="py-1.5 pr-3 text-right text-rose-400">
                      {hs.risk_plan.stop_loss ? `₹${hs.risk_plan.stop_loss.toFixed(2)}` : "—"}
                    </td>
                    <td className="py-1.5 text-right text-slate-400">
                      {hs.signal_status || hs.regime}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
