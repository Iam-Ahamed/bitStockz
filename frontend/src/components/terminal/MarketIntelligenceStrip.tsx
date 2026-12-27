"use client";

import type { MarketOverview } from "@/types/market";
import {
  fmtAge,
  fmtIndex,
  fmtPct,
  friendlyRegime,
  friendlySession,
  humanize,
  toneArrow,
  toneOf,
  toneText,
} from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import { TermTip } from "./TermTip";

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

/** Slim top tape. Renders nothing when overview isn't loaded instead of stuck shimmer bars. */
export function MarketIntelligenceStrip({
  overview,
  lastUpdated,
  dataAgeSeconds,
}: MarketIntelligenceStripProps) {
  if (!overview) return null;

  const regimeTone = overview.regime.includes("BULL")
    ? "bg-gain/12 text-gain"
    : overview.regime.includes("BEAR") || overview.regime.includes("HIGH_VOLATILITY")
      ? "bg-loss/12 text-loss"
      : "bg-accent/12 text-accent";

  return (
    <div className="border-b border-line bg-panel/80">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 px-3 py-1.5 text-xs sm:px-5">
        <div className="no-scrollbar flex items-center gap-4 overflow-x-auto whitespace-nowrap">
          {overview.benchmarks.slice(0, 4).map((b) => (
            <div key={b.symbol} className="flex items-baseline gap-1.5">
              <span className="text-ink-3">{b.name}</span>
              <span className="num font-medium text-ink">
                {b.last_price ? fmtIndex(b.last_price) : "—"}
              </span>
              <span className={`num ${toneText[toneOf(b.change_pct)]}`}>
                {toneArrow(b.change_pct)} {fmtPct(b.change_pct)}
              </span>
            </div>
          ))}
        </div>

        <div className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-1 whitespace-nowrap">
          <span className="flex items-center gap-1.5 text-ink">
            <span className={`h-1.5 w-1.5 rounded-full ${sessionDot(overview.market_status)}`} />
            {humanize(overview.market_status)}
            <span className="hidden text-ink-3 md:inline">· {friendlySession(overview.ict_killzone)}</span>
          </span>

          <span className={`hidden rounded-full px-2 py-px text-[11px] font-medium sm:inline ${regimeTone}`}>
            {friendlyRegime(overview.regime)}
          </span>

          <span className="hidden items-center gap-1 text-ink-3 xl:inline-flex">
            <span>VIX</span>
            <span className="num font-medium text-ink">
              {overview.india_vix !== null ? overview.india_vix.toFixed(1) : "—"}
            </span>
            <TermTip term={GLOSSARY.vix.term} text={GLOSSARY.vix.plain} />
          </span>

          <span className="text-ink-3">
            Updated{" "}
            <span className="num text-ink-2">
              {dataAgeSeconds !== null
                ? fmtAge(dataAgeSeconds)
                : lastUpdated
                  ? new Date(lastUpdated).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" })
                  : "—"}
            </span>
          </span>
        </div>
      </div>

      {overview.failed_provider_warnings.length > 0 && (
        <div className="border-t border-warn/25 bg-warn/10 px-3 py-1 text-xs text-warn sm:px-5">
          Some market feeds had issues today. Showing the latest saved data.
        </div>
      )}
    </div>
  );
}
