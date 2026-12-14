"use client";

import type { MarketOverview } from "@/types/market";
import { fmtIndex, fmtPct, friendlyRegime, friendlyVixLabel, humanize, toneOf, toneText } from "@/lib/format";
import { HelpTip } from "./HelpTip";

interface MarketIntelligenceStripProps {
  overview: MarketOverview | null;
  lastUpdated: string | null;
  dataAgeSeconds: number | null;
}

function sessionDot(status: string): string {
  const s = status.toUpperCase();
  if (s.includes("CLOSED")) return "bg-ink-3";
  if (s === "OPEN" || s.includes("LIVE")) return "bg-gain";
  return "bg-warn";
}

export function MarketIntelligenceStrip({
  overview,
  lastUpdated,
  dataAgeSeconds,
}: MarketIntelligenceStripProps) {
  if (!overview) {
    return (
      <div className="flex h-10 items-center gap-6 border-b border-line bg-panel px-5" aria-busy="true">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-3 w-32 animate-pulse rounded bg-raised" />
        ))}
      </div>
    );
  }

  const regimeTone = overview.regime.includes("BULL")
    ? "bg-gain/12 text-gain"
    : overview.regime.includes("BEAR") || overview.regime.includes("HIGH_VOLATILITY")
      ? "bg-loss/12 text-loss"
      : "bg-accent/12 text-accent";

  const vixTone = toneOf(
    overview.india_vix_change_pct === null ? null : -overview.india_vix_change_pct
  );

  return (
    <div className="border-b border-line bg-panel">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-1.5 px-4 py-2 text-xs lg:px-5">
        {/* Index tape */}
        <div className="no-scrollbar flex items-center gap-5 overflow-x-auto whitespace-nowrap">
          {overview.benchmarks.slice(0, 5).map((b) => (
            <div key={b.symbol} className="flex items-baseline gap-2">
              <span className="text-ink-3">{b.name}</span>
              <span className="num font-medium text-ink">
                {b.last_price ? fmtIndex(b.last_price) : "—"}
              </span>
              <span className={`num ${toneText[toneOf(b.change_pct)]}`}>{fmtPct(b.change_pct)}</span>
            </div>
          ))}
        </div>

        <span className="h-4 w-px shrink-0 bg-line" />

        {/* Context */}
        <div className="no-scrollbar ml-auto flex flex-wrap items-center gap-x-5 gap-y-1.5 whitespace-nowrap">
          <span className="flex items-center gap-1.5 text-ink">
            <span className={`h-2 w-2 rounded-full ${sessionDot(overview.market_status)}`} />
            {humanize(overview.market_status)}
          </span>

          <span className="flex items-center gap-1.5" title="Active market session window">
            <span className="text-ink-3">Session</span>
            <span className="text-ink">{humanize(overview.ict_killzone)}</span>
            <HelpTip text="Time window during the trading day when volume and price moves are usually most active." />
          </span>

          <span className={`flex items-center gap-1 rounded-full px-2.5 py-0.5 font-medium ${regimeTone}`}>
            {friendlyRegime(overview.regime)}
          </span>

          <span className="flex items-baseline gap-1.5">
            <span className="text-ink-3">Fear (VIX)</span>
            <span className="num text-ink">
              {overview.india_vix !== null ? overview.india_vix.toFixed(2) : "—"}
            </span>
            <span className="hidden text-ink-3 xl:inline">· {friendlyVixLabel(overview.india_vix)}</span>
            {overview.india_vix_change_pct !== null && (
              <span className={`num ${toneText[vixTone]}`}>
                {fmtPct(overview.india_vix_change_pct)}
              </span>
            )}
          </span>

          <span className="flex items-center gap-2">
            <span className="text-ink-3">Rising stocks</span>
            <span className="h-1.5 w-14 overflow-hidden rounded-full bg-loss/40">
              <span
                className="block h-full bg-gain"
                style={{ width: `${Math.min(100, Math.max(0, overview.breadth_advancing_pct))}%` }}
              />
            </span>
            <span className="num text-ink">{overview.breadth_advancing_pct.toFixed(0)}%</span>
            <HelpTip text="Share of stocks trading higher today. Above 60% means broad buying strength; below 40% means most stocks are falling." />
          </span>

          <span className="flex items-baseline gap-1.5">
            <span className="text-ink-3">Data age</span>
            <span className="num text-ink-2">
              {dataAgeSeconds !== null ? `${Math.round(dataAgeSeconds)}s` : "—"}
            </span>
          </span>

          {lastUpdated && (
            <span className="num hidden text-ink-3 2xl:inline">
              {new Date(lastUpdated).toLocaleTimeString("en-IN")} IST
            </span>
          )}
        </div>
      </div>

      {overview.failed_provider_warnings.length > 0 && (
        <div className="border-t border-warn/25 bg-warn/10 px-4 py-1.5 text-xs text-warn lg:px-5">
          {overview.failed_provider_warnings.length === 1 ? "Data source issue" : "Data source issues"}
          {": "}
          {overview.failed_provider_warnings.join(" | ")}
        </div>
      )}
    </div>
  );
}
