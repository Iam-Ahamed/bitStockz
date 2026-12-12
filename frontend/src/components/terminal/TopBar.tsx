"use client";

import { Activity, Database, Radio, RefreshCw, ShieldCheck } from "lucide-react";
import type { FreshnessStatus, HealthResponse, HorizonType, MarketOverview, TerminalTab } from "@/types/market";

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
  loading: boolean;
  unackAlertsCount?: number;
  refreshStepLabel?: string | null;
  onTabChange: (tab: TerminalTab) => void;
  onHorizonChange: (h: HorizonType) => void;
  onTimeframeChange: (tf: string) => void;
  onRefresh: () => void;
}

const NAV_TABS: { id: TerminalTab; label: string }[] = [
  { id: "dashboard", label: "Dashboard" },
  { id: "screener", label: "AI Screener" },
  { id: "research", label: "Stock Research" },
  { id: "research_lab", label: "Research Lab" },
  { id: "portfolio", label: "Portfolio & Watchlist" },
  { id: "performance", label: "Performance" },
  { id: "monitoring", label: "Monitoring & MLOps" },
];

const HORIZONS: { id: HorizonType; label: string; sub: string }[] = [
  { id: "scalping", label: "Scalping", sub: "5m" },
  { id: "intraday", label: "Intraday", sub: "15m" },
  { id: "short_term", label: "Short-Term", sub: "2–7D" },
  { id: "swing", label: "Swing", sub: "1–8W" },
];

const TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk"];

function freshnessStyle(status: FreshnessStatus): string {
  switch (status) {
    case "LIVE":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-400";
    case "DELAYED":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "HISTORICAL_EOD":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    default:
      return "border-red-500/40 bg-red-500/15 text-red-400";
  }
}

export function TopBar({
  overview,
  health,
  activeTab,
  horizon,
  timeframe,
  freshnessStatus,
  dataSource,
  lastUpdated,
  wsConnected,
  loading,
  unackAlertsCount = 0,
  refreshStepLabel,
  onTabChange,
  onHorizonChange,
  onTimeframeChange,
  onRefresh,
}: TopBarProps) {
  const pgOk = health?.postgres.healthy ?? false;
  const redisOk = health?.redis.healthy ?? false;

  return (
    <header className="border-b border-slate-800/80 bg-[#0f1623] px-4 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Brand & Benchmark Tape */}
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-md border border-sky-500/30 bg-sky-500/10 text-sky-400">
              <Activity className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-semibold tracking-tight text-slate-100">
                  bitStockz
                </span>
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${freshnessStyle(
                    freshnessStatus
                  )}`}
                  title={`Provider: ${dataSource}${lastUpdated ? ` | Updated: ${lastUpdated}` : ""}`}
                >
                  {freshnessStatus}
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Source: <span className="font-mono text-slate-300">{dataSource}</span>
              </p>
            </div>
          </div>

          <div className="hidden h-7 w-px bg-slate-800 xl:block" />

          {/* Live Index Pulse */}
          <div className="hidden items-center gap-2.5 2xl:flex">
            {overview?.benchmarks.slice(0, 3).map((b) => {
              const up = (b.change_pct ?? 0) >= 0;
              return (
                <div
                  key={b.symbol}
                  className="flex items-center gap-2 rounded border border-slate-800 bg-[#0b0f17] px-2.5 py-1"
                >
                  <span className="text-[11px] font-medium text-slate-400">
                    {b.name}
                  </span>
                  <span className="font-mono text-xs font-semibold tabular-nums text-slate-100">
                    {b.last_price ? b.last_price.toLocaleString("en-IN") : "UNAVAILABLE"}
                  </span>
                  {b.change_pct !== null && (
                    <span
                      className={`font-mono text-[11px] font-medium tabular-nums ${
                        up ? "text-emerald-400" : "text-red-400"
                      }`}
                    >
                      {up ? "+" : ""}
                      {b.change_pct.toFixed(2)}%
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Strategy Horizon + All 8 Timeframes + Incremental Refresh */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center rounded-md border border-slate-800 bg-[#0b0f17] p-0.5">
            {HORIZONS.map((h) => {
              const active = horizon === h.id;
              return (
                <button
                  key={h.id}
                  onClick={() => onHorizonChange(h.id)}
                  className={`rounded px-2 py-1 text-xs font-medium transition ${
                    active
                      ? "bg-sky-500/20 text-sky-300"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <span>{h.label}</span>
                  <span className="ml-1 text-[10px] opacity-60">{h.sub}</span>
                </button>
              );
            })}
          </div>

          <div className="flex items-center rounded-md border border-slate-800 bg-[#0b0f17] p-0.5">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf}
                onClick={() => onTimeframeChange(tf)}
                className={`rounded px-1.5 py-1 font-mono text-[11px] font-medium transition ${
                  timeframe === tf
                    ? "bg-slate-700 text-slate-100"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tf}
              </button>
            ))}
          </div>

          <button
            onClick={onRefresh}
            disabled={loading}
            title="12-step refresh orchestration: verify providers, fetch delta bars, validate, update DB/indicators, recalculate ML & rankings"
            className="flex items-center gap-1.5 rounded-md border border-sky-500/40 bg-sky-500/10 px-2.5 py-1.5 text-xs font-medium text-sky-300 transition hover:bg-sky-500/20 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>{refreshStepLabel || "Refresh Market"}</span>
          </button>

          {/* Infra Telemetry Pills */}
          <div className="flex items-center gap-1.5 rounded-md border border-slate-800 bg-[#0b0f17] px-2.5 py-1 text-[11px]">
            <span
              title={`PostgreSQL: ${pgOk ? "Connected" : health?.postgres.detail || "Offline"}`}
              className="flex items-center gap-1"
            >
              <Database className={`h-3 w-3 ${pgOk ? "text-emerald-400" : "text-red-400"}`} />
              <span className="text-slate-400">PG</span>
            </span>
            <span className="text-slate-700">•</span>
            <span
              title={`Redis: ${redisOk ? "Connected" : health?.redis.detail || "Offline"}`}
              className="flex items-center gap-1"
            >
              <ShieldCheck className={`h-3 w-3 ${redisOk ? "text-emerald-400" : "text-red-400"}`} />
              <span className="text-slate-400">RD</span>
            </span>
            <span className="text-slate-700">•</span>
            <span
              title={
                wsConnected
                  ? `WebSocket connected · Feed: ${freshnessStatus} (${dataSource})`
                  : "WebSocket disconnected"
              }
              className="flex items-center gap-1"
            >
              <Radio
                className={`h-3 w-3 ${
                  wsConnected
                    ? freshnessStatus === "LIVE"
                      ? "animate-pulse text-emerald-400"
                      : "animate-pulse text-amber-300"
                    : "text-slate-500"
                }`}
              />
              <span className="text-slate-400">WS</span>
            </span>
          </div>
        </div>
      </div>

      {/* Primary Terminal Navigation Row */}
      <nav className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2">
        <div className="flex flex-wrap items-center gap-1">
          {NAV_TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? "border border-sky-500/40 bg-sky-500/15 text-sky-300"
                    : "border border-transparent text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
                }`}
              >
                {tab.label}
                {tab.id === "monitoring" && unackAlertsCount > 0 && (
                  <span className="ml-1.5 rounded-full bg-amber-500/25 px-1.5 py-0.5 font-mono text-[9px] text-amber-300">
                    {unackAlertsCount}
                  </span>
                )}
              </button>
            );
          })}
        </div>
        <div className="hidden items-center gap-3 font-mono text-[10px] text-slate-500 md:flex">
          <span>NSE/BSE REAL-DATA ENGINE</span>
          <span>•</span>
          <span>NO FABRICATED SIGNALS OR FICTIONAL RETURNS</span>
        </div>
      </nav>
    </header>
  );
}
