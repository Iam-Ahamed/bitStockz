"use client";

import Link from "next/link";
import type { FreshnessStatus, InstrumentItem, SignalOut } from "@/types/market";
import { FRESHNESS_LABEL, fmtPrice, fmtTime, humanize, toneOf, toneText } from "@/lib/format";

interface StockCompanyHeaderProps {
  instrument: InstrumentItem | null;
  symbol: string;
  exchange: string;
  timeframe: string;
  dataBars: number | null;
  freshnessStatus: FreshnessStatus;
  lastPrice: number | null;
  technical: Record<string, number | string | null> | null;
  historicalSignals: SignalOut[];
  onSaveToWatchlist?: (symbol: string, exchange: string) => void;
}

function Metric({ label, value, tone = "" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded-md bg-canvas/60 px-2.5 py-1.5">
      <div className="text-[10px] uppercase tracking-wide text-ink-3">{label}</div>
      <div className={`num text-[13px] ${tone || "text-ink"}`}>{value}</div>
    </div>
  );
}

export function StockCompanyHeader({
  instrument,
  symbol,
  exchange,
  timeframe,
  dataBars,
  freshnessStatus,
  lastPrice,
  technical,
  historicalSignals,
  onSaveToWatchlist,
}: StockCompanyHeaderProps) {
  const rsi = Number(technical?.rsi_14 ?? NaN);
  const adx = Number(technical?.adx_14 ?? NaN);
  const atrPct = Number(technical?.atr_pct ?? NaN);
  const macdHist = Number(technical?.macd_hist ?? NaN);

  return (
    <div className="space-y-3">
      <div className="rounded-xl border border-line bg-panel p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="num text-lg font-semibold tracking-tight text-ink">{symbol}</h2>
              <span className="rounded bg-raised px-1.5 py-0.5 text-[11px] text-ink-2">{exchange}</span>
              {instrument?.sector && (
                <span className="rounded border border-line px-1.5 py-0.5 text-[11px] text-ink-2">
                  {instrument.sector}
                </span>
              )}
              {instrument?.fno_ban_active && (
                <span className="rounded bg-loss/15 px-1.5 py-0.5 text-[11px] font-medium text-loss">
                  F&amp;O ban
                </span>
              )}
              <span className="text-[11px] text-ink-3">
                {timeframe} · {dataBars !== null ? `${dataBars} bars` : "no bars"} ·{" "}
                {FRESHNESS_LABEL[freshnessStatus] ?? freshnessStatus}
              </span>
            </div>
            <p className="mt-1 truncate text-xs text-ink-2">
              {instrument?.name || symbol}
              {instrument?.isin ? ` · ISIN ${instrument.isin}` : ""}
            </p>
            <p className="mt-0.5 text-[11px] text-ink-3">
              Tick ₹{instrument?.tick_size ?? "—"} · Lot {instrument?.lot_size ?? "—"}
              {instrument?.index_memberships?.length
                ? ` · ${instrument.index_memberships.slice(0, 3).join(", ")}`
                : ""}
              {instrument?.surveillance_tier ? ` · ${instrument.surveillance_tier}` : ""}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {lastPrice !== null && (
              <span className="num text-lg font-semibold text-ink">{fmtPrice(lastPrice)}</span>
            )}
            {onSaveToWatchlist && (
              <button
                type="button"
                onClick={() => onSaveToWatchlist(symbol, exchange)}
                className="rounded-md border border-line bg-raised/60 px-2.5 py-1 text-xs text-ink-2 hover:text-gain"
              >
                + Watchlist
              </button>
            )}
            <Link
              href={`/stock/${encodeURIComponent(symbol)}`}
              className="rounded-md border border-accent/40 bg-accent/10 px-2.5 py-1 text-xs text-accent hover:bg-accent/20"
            >
              Full page ↗
            </Link>
          </div>
        </div>

        {technical && (
          <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Metric
              label="RSI 14"
              value={Number.isFinite(rsi) ? rsi.toFixed(1) : "—"}
              tone={rsi >= 70 ? "text-warn" : rsi <= 30 && Number.isFinite(rsi) ? "text-accent" : ""}
            />
            <Metric label="ADX 14" value={Number.isFinite(adx) ? adx.toFixed(1) : "—"} />
            <Metric label="ATR" value={Number.isFinite(atrPct) ? `${atrPct.toFixed(2)}%` : "—"} />
            <Metric
              label="MACD histogram"
              value={Number.isFinite(macdHist) ? macdHist.toFixed(2) : "—"}
              tone={toneText[toneOf(macdHist)]}
            />
          </div>
        )}
      </div>

      {historicalSignals.length > 0 && (
        <div className="rounded-xl border border-line bg-panel">
          <div className="flex items-center justify-between gap-2 px-4 pt-3">
            <h3 className="text-sm font-semibold text-ink">Recent signals for {symbol}</h3>
            <span className="text-[11px] text-ink-3">{historicalSignals.length} records</span>
          </div>
          <div className="overflow-x-auto p-4 pt-2">
            <table className="w-full text-left text-xs">
              <thead className="text-[11px] text-ink-3">
                <tr>
                  <th className="py-1.5 pr-3 font-medium">Generated</th>
                  <th className="py-1.5 pr-3 font-medium">Action</th>
                  <th className="py-1.5 pr-3 font-medium">Horizon</th>
                  <th className="py-1.5 pr-3 font-medium">Strategy</th>
                  <th className="py-1.5 pr-3 text-right font-medium">Entry</th>
                  <th className="py-1.5 pr-3 text-right font-medium">Stop</th>
                  <th className="py-1.5 text-right font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line/60">
                {historicalSignals.slice(0, 8).map((hs, idx) => (
                  <tr key={`${hs.signal_id || hs.generated_at}-${idx}`}>
                    <td className="num py-1.5 pr-3 text-ink-3">{fmtTime(hs.generated_at)}</td>
                    <td
                      className={`py-1.5 pr-3 font-medium ${
                        hs.action === "BUY"
                          ? "text-gain"
                          : hs.action === "SELL"
                            ? "text-loss"
                            : "text-warn"
                      }`}
                    >
                      {hs.action}
                    </td>
                    <td className="py-1.5 pr-3 text-ink-2">{humanize(hs.horizon)}</td>
                    <td className="max-w-[180px] truncate py-1.5 pr-3 text-ink-2">
                      {hs.strategy_name || "Confluence"}
                    </td>
                    <td className="num py-1.5 pr-3 text-right text-ink">
                      {fmtPrice(hs.risk_plan.entry_price)}
                    </td>
                    <td className="num py-1.5 pr-3 text-right text-loss">
                      {fmtPrice(hs.risk_plan.stop_loss)}
                    </td>
                    <td className="py-1.5 text-right text-ink-3">
                      {humanize(hs.signal_status || hs.regime)}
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
