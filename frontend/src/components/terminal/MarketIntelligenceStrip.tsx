"use client";

import type { MarketOverview } from "@/types/market";

interface MarketIntelligenceStripProps {
  overview: MarketOverview | null;
  lastUpdated: string | null;
  dataAgeSeconds: number | null;
}

export function MarketIntelligenceStrip({
  overview,
  lastUpdated,
  dataAgeSeconds,
}: MarketIntelligenceStripProps) {
  if (!overview) {
    return (
      <div className="border-b border-slate-800/80 bg-[#0d131f] px-4 py-2 text-xs text-slate-500">
        Loading Indian market intelligence telemetry...
      </div>
    );
  }

  const regimeColor =
    overview.regime.includes("BULL")
      ? "text-emerald-400 border-emerald-500/30 bg-emerald-500/10"
      : overview.regime.includes("BEAR") || overview.regime.includes("HIGH_VOLATILITY")
        ? "text-red-400 border-red-500/30 bg-red-500/10"
        : "text-sky-300 border-sky-500/30 bg-sky-500/10";

  return (
    <div className="border-b border-slate-800/80 bg-[#0d131f]">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-500">Session</span>
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-200">
              {overview.market_status}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-500">ICT</span>
            <span className="rounded border border-sky-500/20 bg-sky-500/10 px-2 py-0.5 font-mono text-[11px] text-sky-300">
              {overview.ict_killzone}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] uppercase tracking-wider text-slate-500">Regime</span>
            <span className={`rounded border px-2 py-0.5 font-mono text-[11px] ${regimeColor}`}>
              {overview.regime}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] tabular-nums">
          <div>
            <span className="text-slate-500">INDIA VIX </span>
            <span className="text-slate-100">
              {overview.india_vix !== null ? overview.india_vix.toFixed(2) : "UNAVAILABLE"}
            </span>
            {overview.india_vix_change_pct !== null && (
              <span
                className={`ml-1 ${
                  overview.india_vix_change_pct >= 0 ? "text-red-400" : "text-emerald-400"
                }`}
              >
                ({overview.india_vix_change_pct >= 0 ? "+" : ""}
                {overview.india_vix_change_pct.toFixed(2)}%)
              </span>
            )}
          </div>
          <div>
            <span className="text-slate-500">A/D RATIO </span>
            <span className="text-slate-200">
              {overview.advance_decline_ratio !== null
                ? overview.advance_decline_ratio.toFixed(2)
                : "—"}
            </span>
          </div>
          <div>
            <span className="text-slate-500">BREADTH </span>
            <span
              className={
                overview.breadth_advancing_pct >= 50 ? "text-emerald-400" : "text-red-400"
              }
            >
              {overview.breadth_advancing_pct.toFixed(0)}% ADV
            </span>
          </div>
          <div>
            <span className="text-slate-500">AGE </span>
            <span className="text-slate-300">
              {dataAgeSeconds !== null ? `${Math.round(dataAgeSeconds)}s` : "—"}
            </span>
          </div>
          {lastUpdated && (
            <span className="hidden text-slate-400 xl:inline">
              Updated: {new Date(lastUpdated).toLocaleTimeString("en-IN")} IST
            </span>
          )}
        </div>
      </div>

      {overview.failed_provider_warnings.length > 0 && (
        <div className="border-t border-amber-500/20 bg-amber-500/10 px-4 py-1 text-[11px] text-amber-300">
          Provider Warning: {overview.failed_provider_warnings.join(" | ")}
        </div>
      )}
    </div>
  );
}
