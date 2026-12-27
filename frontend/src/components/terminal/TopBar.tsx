"use client";

import { ChevronDown, Moon, RefreshCw, Sun } from "lucide-react";
import type {
  FreshnessStatus,
  HealthResponse,
  HorizonType,
  MarketOverview,
  TerminalTab,
} from "@/types/market";
import { FRESHNESS_LABEL, fmtDateTime } from "@/lib/format";
import type { WsConnectionState } from "@/lib/ws";
import { findPrimaryNav } from "./NavRail";
import { useUiPreferences } from "./ThemeContext";

interface TopBarProps {
  overview: MarketOverview | null;
  health: HealthResponse | null;
  activeTab: TerminalTab;
  horizon: HorizonType;
  timeframe: string;
  freshnessStatus: FreshnessStatus;
  dataSource: string;
  lastUpdated: string | null;
  wsConnected: boolean;
  wsState?: WsConnectionState;
  loading: boolean;
  unackAlertsCount?: number;
  refreshStepLabel?: string | null;
  onTabChange: (tab: TerminalTab) => void;
  onHorizonChange: (h: HorizonType) => void;
  onTimeframeChange: (tf: string) => void;
  onRefresh: () => void;
}

const HORIZONS: { id: HorizonType; label: string }[] = [
  { id: "scalping", label: "5 min" },
  { id: "intraday", label: "Same day" },
  { id: "short_term", label: "2–7 days" },
  { id: "swing", label: "1–8 wks" },
];

const TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk"];

const FRESHNESS_DOT: Record<string, string> = {
  LIVE: "bg-gain",
  DELAYED: "bg-warn",
  HISTORICAL_EOD: "bg-accent",
  UNAVAILABLE: "bg-loss",
};

function StatusRow({ ok, label, detail }: { ok: boolean; label: string; detail: string }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="flex items-center gap-2 text-ink-2">
        <span className={`h-2 w-2 rounded-full ${ok ? "bg-gain" : "bg-loss"}`} />
        {label}
      </span>
      <span className="text-ink-3">{detail}</span>
    </div>
  );
}

export function TopBar({
  activeTab,
  health,
  horizon,
  timeframe,
  freshnessStatus,
  dataSource,
  lastUpdated,
  wsConnected,
  wsState,
  loading,
  refreshStepLabel,
  onHorizonChange,
  onTimeframeChange,
  onRefresh,
}: TopBarProps) {
  const { resolvedTheme, toggleTheme, viewMode, setViewMode } = useUiPreferences();
  const section = findPrimaryNav(activeTab);
  const pgOk = health?.postgres.healthy ?? false;
  const redisOk = health?.redis.healthy ?? false;
  const freshLabel = FRESHNESS_LABEL[freshnessStatus] ?? freshnessStatus;
  const streamLabel =
    wsState === "reconnecting" ? "Reconnecting" : wsConnected ? "Connected" : "Offline";
  const showChartControls = activeTab === "screener" || activeTab === "research";

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-canvas/90 backdrop-blur">
      <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2 px-3 py-2.5 sm:px-5">
        <div className="mr-auto min-w-0">
          <h1 className="truncate text-[16px] font-semibold tracking-tight text-ink">
            {section.label}
          </h1>
          <p className="hidden truncate text-xs text-ink-3 sm:block">{section.hint}</p>
        </div>

        {/* Chart/horizon controls only when useful (Ideas & Stock) */}
        {showChartControls && (
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Holding style"
              value={horizon}
              onChange={(e) => onHorizonChange(e.currentTarget.value as HorizonType)}
              className="h-8 rounded-lg border border-line bg-panel px-2 text-xs font-medium text-ink outline-none focus:border-accent"
            >
              {HORIZONS.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.label}
                </option>
              ))}
            </select>
            <select
              aria-label="Chart timeframe"
              value={timeframe}
              onChange={(e) => onTimeframeChange(e.currentTarget.value)}
              className="num h-8 rounded-lg border border-line bg-panel px-2 text-xs font-medium text-ink outline-none focus:border-accent"
            >
              {TIMEFRAMES.map((tf) => (
                <option key={tf} value={tf}>
                  {tf}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Simple / Expert toggle */}
        <div
          role="group"
          aria-label="View detail level"
          className="flex h-8 items-center rounded-lg border border-line bg-panel p-0.5"
        >
          <button
            type="button"
            aria-pressed={viewMode === "simple"}
            onClick={() => setViewMode("simple")}
            className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              viewMode === "simple" ? "bg-raised text-ink" : "text-ink-3 hover:text-ink"
            }`}
          >
            Simple
          </button>
          <button
            type="button"
            aria-pressed={viewMode === "expert"}
            onClick={() => setViewMode("expert")}
            className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
              viewMode === "expert" ? "bg-raised text-ink" : "text-ink-3 hover:text-ink"
            }`}
          >
            Expert
          </button>
        </div>

        {/* Light / Dark theme toggle */}
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={resolvedTheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          title={resolvedTheme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-line bg-panel text-ink-2 transition-colors hover:bg-raised hover:text-ink"
        >
          {resolvedTheme === "dark" ? (
            <Sun className="h-4 w-4" aria-hidden="true" />
          ) : (
            <Moon className="h-4 w-4" aria-hidden="true" />
          )}
        </button>

        {/* Refresh */}
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          aria-label={refreshStepLabel || "Refresh market data"}
          className="flex h-8 items-center gap-1.5 rounded-lg bg-accent px-3 text-xs font-semibold text-white transition hover:brightness-110 disabled:opacity-60 dark:text-[#0c1014]"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden="true" />
          <span className="hidden sm:inline">{loading ? "Refreshing…" : "Refresh"}</span>
        </button>

        {/* Data status pill */}
        <details className="group relative">
          <summary
            className="flex h-8 cursor-pointer list-none items-center gap-1.5 rounded-lg border border-line bg-panel px-2.5 text-xs [&::-webkit-details-marker]:hidden"
            title={`Data: ${freshLabel}${lastUpdated ? ` · Updated ${fmtDateTime(lastUpdated)}` : ""}`}
          >
            <span
              className={`h-2 w-2 rounded-full ${FRESHNESS_DOT[freshnessStatus] ?? "bg-loss"} ${
                freshnessStatus === "LIVE" && wsConnected ? "animate-pulse" : ""
              }`}
            />
            <span className="hidden font-medium text-ink sm:inline">{freshLabel}</span>
            <ChevronDown className="h-3.5 w-3.5 text-ink-3 transition group-open:rotate-180" aria-hidden="true" />
          </summary>
          <div className="absolute right-0 top-full z-50 mt-1.5 w-64 space-y-2 rounded-xl border border-line bg-panel p-3.5 text-xs shadow-xl">
            <div className="font-semibold text-ink">Data connection</div>
            <StatusRow ok={wsConnected} label="Live updates" detail={streamLabel} />
            <StatusRow ok={pgOk} label="Local database" detail={pgOk ? "Connected" : "Offline (file mode)"} />
            <StatusRow ok={redisOk} label="Speed cache" detail={redisOk ? "Connected" : "Offline"} />
            <div className="space-y-0.5 border-t border-line pt-2 text-ink-3">
              <div>
                Feed: <span className="font-medium text-ink-2">{freshLabel}</span>
                {dataSource && dataSource !== "initializing" ? ` (${dataSource})` : ""}
              </div>
              {lastUpdated && (
                <div>
                  Updated: <span className="num text-ink-2">{fmtDateTime(lastUpdated)} IST</span>
                </div>
              )}
            </div>
          </div>
        </details>
      </div>
    </header>
  );
}
