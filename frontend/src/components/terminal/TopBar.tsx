"use client";

import { ChevronDown, RefreshCw } from "lucide-react";
import type {
  FreshnessStatus,
  HealthResponse,
  HorizonType,
  MarketOverview,
  TerminalTab,
} from "@/types/market";
import { FRESHNESS_LABEL } from "@/lib/format";
import type { WsConnectionState } from "@/lib/ws";
import { NAV_ITEMS } from "./NavRail";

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

const HORIZONS: { id: HorizonType; label: string; sub: string }[] = [
  { id: "scalping", label: "Quick", sub: "5 min" },
  { id: "intraday", label: "Same day", sub: "15 min" },
  { id: "short_term", label: "Short-term", sub: "2–7 days" },
  { id: "swing", label: "Swing", sub: "1–8 wks" },
];

const TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk"];

const FRESHNESS_DOT: Record<string, string> = {
  LIVE: "bg-gain",
  DELAYED: "bg-warn",
  HISTORICAL_EOD: "bg-accent",
  UNAVAILABLE: "bg-loss",
};

function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
  mono = false,
}: {
  label: string;
  options: { id: T; label: string; sub?: string }[];
  value: T;
  onChange: (v: T) => void;
  mono?: boolean;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className="flex items-center rounded-lg bg-panel p-0.5 ring-1 ring-line"
    >
      {options.map((o) => {
        const active = value === o.id;
        return (
          <button
            key={o.id}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(o.id)}
            className={`rounded-md px-2.5 py-1 text-xs transition-colors ${mono ? "num" : ""} ${
              active ? "bg-raised font-medium text-ink" : "text-ink-3 hover:text-ink-2"
            }`}
          >
            {o.label}
            {o.sub && <span className="ml-1 hidden text-ink-3 2xl:inline">{o.sub}</span>}
          </button>
        );
      })}
    </div>
  );
}

function CompactSelect<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { id: T; label: string; sub?: string }[];
  value: T;
  onChange: (value: T) => void;
}) {
  return (
    <label className="flex min-w-0 items-center gap-2 rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs">
      <span className="shrink-0 text-ink-3">{label}</span>
      <select
        aria-label={label}
        value={value}
        onChange={(event) => {
          const option = options.find((item) => item.id === event.currentTarget.value);
          if (option) onChange(option.id);
        }}
        className="min-w-0 flex-1 bg-transparent font-medium text-ink outline-none"
      >
        {options.map((option) => (
          <option key={option.id} value={option.id}>
            {option.label}
            {option.sub ? ` · ${option.sub}` : ""}
          </option>
        ))}
      </select>
    </label>
  );
}

function StatusRow({ ok, label, detail }: { ok: boolean; label: string; detail: string }) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className="flex items-center gap-1.5 text-ink-2">
        <span className={`h-1.5 w-1.5 rounded-full ${ok ? "bg-gain" : "bg-loss"}`} />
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
  const section = NAV_ITEMS.find((n) => n.id === activeTab) ?? NAV_ITEMS[0];
  const pgOk = health?.postgres.healthy ?? false;
  const redisOk = health?.redis.healthy ?? false;
  const freshLabel = FRESHNESS_LABEL[freshnessStatus] ?? freshnessStatus;
  const streamLabel =
    wsState === "reconnecting" ? "Reconnecting" : wsConnected ? "Live" : "Offline";

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-canvas/90 backdrop-blur">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-2.5 sm:px-4 lg:px-5">
        <div className="mr-auto min-w-0">
          <h1 className="truncate text-[15px] font-semibold tracking-tight text-ink">
            {section.label}
          </h1>
          <p className="hidden truncate text-xs text-ink-3 sm:block">{section.hint}</p>
        </div>

        <div className="grid w-full grid-cols-2 gap-2 sm:flex sm:w-auto 2xl:hidden">
          <CompactSelect label="Style" options={HORIZONS} value={horizon} onChange={onHorizonChange} />
          <CompactSelect
            label="Chart time"
            options={TIMEFRAMES.map((tf) => ({ id: tf, label: tf }))}
            value={timeframe}
            onChange={onTimeframeChange}
          />
        </div>
        <div className="hidden items-center gap-3 2xl:flex">
          <Segmented
            label="Trading style"
            options={HORIZONS}
            value={horizon}
            onChange={onHorizonChange}
          />
          <Segmented
            label="Chart timeframe"
            options={TIMEFRAMES.map((tf) => ({ id: tf, label: tf }))}
            value={timeframe}
            onChange={onTimeframeChange}
            mono
          />
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          aria-label={refreshStepLabel || "Refresh market data"}
          className="flex items-center gap-2 rounded-lg bg-accent px-3 py-1.5 text-xs font-semibold text-canvas transition hover:brightness-110 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Refreshing…" : "Refresh"}
        </button>

        <details className="group relative">
          <summary
            className="flex cursor-pointer list-none items-center gap-2 rounded-lg bg-panel px-3 py-1.5 text-xs ring-1 ring-line [&::-webkit-details-marker]:hidden"
            title={`Feed: ${freshLabel} via ${dataSource}${
              lastUpdated ? `. Updated ${new Date(lastUpdated).toLocaleString("en-IN")}` : ""
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${FRESHNESS_DOT[freshnessStatus] ?? "bg-loss"} ${
                freshnessStatus === "LIVE" && wsConnected ? "animate-pulse" : ""
              }`}
            />
            <span className="font-medium text-ink">{freshLabel}</span>
            <ChevronDown className="h-3.5 w-3.5 text-ink-3 transition group-open:rotate-180" />
          </summary>
          <div className="absolute right-0 top-full z-50 mt-1.5 w-64 space-y-1.5 rounded-lg border border-line bg-raised p-3 text-xs shadow-xl shadow-black/40">
            <StatusRow ok={wsConnected} label="Live stream" detail={streamLabel} />
            <StatusRow ok={pgOk} label="Database" detail={pgOk ? "Connected" : "Offline"} />
            <StatusRow ok={redisOk} label="Cache" detail={redisOk ? "Connected" : "Offline"} />
            <div className="border-t border-line pt-1.5 text-ink-3">
              <div>
                Source: <span className="num text-ink-2">{dataSource}</span>
              </div>
              {lastUpdated && (
                <div>Updated: {new Date(lastUpdated).toLocaleString("en-IN")}</div>
              )}
            </div>
          </div>
        </details>
      </div>
    </header>
  );
}
