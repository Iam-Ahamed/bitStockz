"use client";

import { useMemo, useState, type ReactNode } from "react";
import {
  ArrowRight,
  ChevronDown,
  ClipboardCheck,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type {
  SavedScreenerItem,
  ScreenerCategoryInfo,
  ScreenerFilterParams,
  ScreenerItem,
  ScreenerResponse,
  SignalAction,
} from "@/types/market";
import {
  fmtDateTime,
  fmtPct,
  fmtPrice,
  fmtProb,
  friendlyAction,
  friendlyCategory,
  friendlyStrategy,
  friendlyV3Action,
  humanize,
  toneArrow,
  toneOf,
  toneText,
} from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import { SignalDetailDrawer, freshnessLabel, freshnessTone } from "./SignalDetailDrawer";
import { TermTip } from "./TermTip";
import { useUiPreferences } from "./ThemeContext";

interface SignalsTableProps {
  screener: ScreenerResponse | null;
  forwardTest?: Record<string, unknown> | null;
  categories: ScreenerCategoryInfo[];
  savedScreeners: SavedScreenerItem[];
  filters: ScreenerFilterParams;
  customSymbolsText: string;
  selectedSymbol: string;
  loading: boolean;
  onSelect: (symbol: string, exchange: string) => void;
  onSaveStock?: (symbol: string, exchange: string) => void;
  onOpenPaperTest?: () => void;
  onFilterChange: (patch: Partial<ScreenerFilterParams>) => void;
  onCustomSymbolsChange: (value: string) => void;
  onRunCustomScan: () => void;
  onRefreshFeed?: () => void;
  onResetFilters: () => void;
  onSaveScreener: (name: string) => void;
  onApplySavedScreener: (saved: SavedScreenerItem) => void;
  onDeleteSavedScreener: (id: string) => void;
}

type IdeasTabId = "v3" | "older";

interface V3SignalLike {
  signal_id?: string;
  symbol?: string;
  action?: string;
  status?: string;
  reason?: string;
  entry_price?: number | null;
  signal_date?: string;
  generated_at?: string;
  exit_rule?: string;
  stop_loss?: number | null;
  target_1?: number | null;
}

const UNIVERSES = [
  { id: "NIFTY50", label: "Nifty 50 (fast)" },
  { id: "NIFTY100", label: "Nifty 100" },
  { id: "NIFTY200", label: "Nifty 200" },
  { id: "NIFTY300", label: "Nifty 300" },
  { id: "NIFTY500", label: "Nifty 500" },
  { id: "MIDCAP", label: "Midcap" },
  { id: "SMALLCAP", label: "Smallcap" },
  { id: "BSE", label: "Selected BSE" },
  { id: "ALL", label: "NSE + BSE" },
  { id: "CUSTOM", label: "Custom list" },
];

const SECTORS = [
  "Banking",
  "IT",
  "Auto",
  "Energy",
  "Pharma",
  "FMCG",
  "Defence",
  "Financial Services",
  "Capital Goods",
  "Infrastructure",
  "Telecom",
  "Retail",
];

const REGIMES = [
  "STRONG_BULLISH",
  "WEAK_BULLISH",
  "SIDEWAYS",
  "HIGH_VOLATILITY",
  "LOW_VOLATILITY",
  "WEAK_BEARISH",
  "STRONG_BEARISH",
  "UNUSUAL",
];

const controlClass =
  "h-9 w-full rounded-lg border border-line bg-canvas px-2.5 text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none";

function Field({
  label,
  children,
  className = "",
}: {
  label: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <label className={`flex min-w-0 flex-col gap-1 text-xs text-ink-3 ${className}`}>
      {label}
      {children}
    </label>
  );
}

function actionBadgeClass(action: SignalAction | string): string {
  const a = action.toUpperCase();
  if (a === "BUY") return "border-gain/30 bg-gain/12 text-gain";
  if (a === "SELL" || a === "EXIT") return "border-loss/30 bg-loss/12 text-loss";
  return "border-warn/30 bg-warn/12 text-warn";
}

function actionArrow(action: SignalAction | string): string {
  const a = action.toUpperCase();
  if (a === "BUY") return "▲";
  if (a === "SELL" || a === "EXIT") return "▼";
  return "—";
}

function KeyLine({
  label,
  value,
  tip,
  tone = "",
}: {
  label: string;
  value: ReactNode;
  tip?: { term: string; plain: string };
  tone?: string;
}) {
  return (
    <div className="flex items-baseline justify-between gap-2 text-xs">
      <span className="inline-flex shrink-0 items-center gap-1 text-ink-3">
        {label}
        {tip && <TermTip term={tip.term} text={tip.plain} />}
      </span>
      <span className={`num min-w-0 truncate text-right font-medium ${tone || "text-ink"}`}>
        {value}
      </span>
    </div>
  );
}

function V3SignalCard({
  signal,
  frozenCfg,
  onSelect,
}: {
  signal: V3SignalLike;
  frozenCfg: Record<string, unknown> | null;
  onSelect: (symbol: string, exchange: string) => void;
}) {
  const sym = String(signal.symbol ?? "—");
  const params = (frozenCfg?.parameters as Record<string, unknown> | undefined) ?? null;
  const exitRule =
    signal.exit_rule ||
    (params?.exit_rank
      ? `Rank below top ${String(params.exit_rank)}${params.exit_on_bear ? " or market turns down" : ""}`
      : "Per frozen V3 rules");
  const hasStop = typeof signal.stop_loss === "number" && signal.stop_loss > 0;
  const hasTarget = typeof signal.target_1 === "number" && signal.target_1 > 0;
  const possibleLossPerShare =
    hasStop && typeof signal.entry_price === "number" && signal.entry_price > 0
      ? Math.abs(signal.entry_price - (signal.stop_loss as number))
      : null;

  return (
    <article className="card-soft flex flex-col gap-3 p-4">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <h3 className="num text-base font-semibold text-ink">{sym}</h3>
            <span className="rounded-full border border-warn/35 bg-warn/12 px-2 py-0.5 text-[11px] font-semibold text-warn">
              PROVISIONAL
            </span>
          </div>
          <p className="mt-0.5 text-xs text-ink-3">
            {String(frozenCfg?.strategy_id ?? "R_XSEC_RS_MONTHLY_V3")} · Paper test
          </p>
        </div>
        <span
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${actionBadgeClass(signal.action ?? "WAIT")}`}
        >
          <span aria-hidden="true">{actionArrow(signal.action ?? "WAIT")}</span>
          <span>{friendlyV3Action(signal.action)}</span>
        </span>
      </div>

      {signal.reason && <p className="text-xs leading-relaxed text-ink-2">{signal.reason}</p>}

      <div className="space-y-1.5 rounded-lg border border-line bg-canvas/50 p-3">
        <KeyLine
          label="Entry"
          value={
            typeof signal.entry_price === "number" && signal.entry_price > 0
              ? fmtPrice(signal.entry_price)
              : humanize(String(params?.execution ?? "next_bar_open"))
          }
          tip={GLOSSARY.next_bar_open}
        />
        <KeyLine label="Exit rule" value={exitRule} />
        {hasStop && (
          <KeyLine
            label="Stop-loss"
            value={fmtPrice(signal.stop_loss)}
            tip={GLOSSARY.stop_loss}
            tone="text-loss"
          />
        )}
        {hasTarget && <KeyLine label="Target" value={fmtPrice(signal.target_1)} tone="text-gain" />}
        {possibleLossPerShare !== null && (
          <KeyLine label="Loss per share if stopped" value={fmtPrice(possibleLossPerShare)} tone="text-loss" />
        )}
        <KeyLine label="Data time" value={fmtDateTime(signal.generated_at ?? signal.signal_date)} />
        <KeyLine label="Status" value={humanize(signal.status ?? "PENDING")} />
      </div>

      <div className="mt-auto flex items-center justify-between gap-2 pt-1">
        <button
          type="button"
          onClick={() => onSelect(sym, "NSE")}
          className="inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
        >
          Open stock
          <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </div>
    </article>
  );
}

function OlderSignalCard({
  item,
  selected,
  expanded,
  isExpert,
  onToggleExpand,
  onSelect,
  onSaveStock,
}: {
  item: ScreenerItem;
  selected: boolean;
  expanded: boolean;
  isExpert: boolean;
  onToggleExpand: () => void;
  onSelect: () => void;
  onSaveStock?: () => void;
}) {
  const hasStop = item.stop_loss !== null && item.stop_loss > 0;
  const hasTarget = item.target_1 !== null && item.target_1 > 0;
  const hasEntry = item.entry_price !== null && item.entry_price > 0;
  const lossPerShare =
    hasStop && hasEntry ? Math.abs(item.entry_price - (item.stop_loss as number)) : null;
  const priceTone = toneOf(item.change_pct);
  const plainReason =
    item.primary_driver ||
    item.why_selected[0] ||
    "No plain-English reason was recorded for this setup.";
  const entryText =
    item.entry_zone && item.entry_zone.length === 2
      ? `${fmtPrice(item.entry_zone[0])} – ${fmtPrice(item.entry_zone[1])}`
      : hasEntry
        ? fmtPrice(item.entry_price)
        : "Not provided";
  const exitText = item.invalidation_condition
    ? item.invalidation_condition
    : hasStop
      ? `Exit if price falls to ${fmtPrice(item.stop_loss)}`
      : "No automatic exit rule provided";

  return (
    <article
      className={`card-soft flex flex-col gap-3 p-4 transition-colors ${
        selected ? "border-accent/60" : ""
      }`}
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-1.5">
            <h3 className="num text-base font-semibold text-ink">{item.symbol}</h3>
            <span className="rounded-full border border-loss/35 bg-loss/10 px-2 py-0.5 text-[11px] font-semibold text-loss">
              Unvalidated
            </span>
          </div>
          <p className="mt-0.5 truncate text-xs text-ink-3">
            {item.name}
            {item.sector ? ` · ${item.sector}` : ""}
          </p>
        </div>
        <div className="shrink-0 text-right">
          <div className="num text-sm font-semibold text-ink">{fmtPrice(item.last_price)}</div>
          <div className={`num text-xs font-medium ${toneText[priceTone]}`}>
            {toneArrow(item.change_pct)} {fmtPct(item.change_pct)}
          </div>
        </div>
      </div>

      {/* Action */}
      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${actionBadgeClass(item.action)}`}
        >
          <span aria-hidden="true">{actionArrow(item.action)}</span>
          <span>{friendlyAction(item.action)}</span>
        </span>
        <span className={`text-[11px] font-medium ${freshnessTone(item)}`}>
          {freshnessLabel(item)}
        </span>
      </div>

      {/* Plain reason */}
      <p className="text-xs leading-relaxed text-ink-2">{plainReason}</p>

      {/* Core trade details */}
      <div className="space-y-1.5 rounded-lg border border-line bg-canvas/50 p-3">
        <KeyLine label="Entry" value={entryText} />
        <KeyLine label="Exit rule" value={exitText} />
        {hasStop && (
          <KeyLine
            label="Stop-loss"
            value={fmtPrice(item.stop_loss)}
            tip={GLOSSARY.stop_loss}
            tone="text-loss"
          />
        )}
        {hasTarget && <KeyLine label="Target" value={fmtPrice(item.target_1)} tone="text-gain" />}
        {lossPerShare !== null && (
          <KeyLine
            label="Possible loss (1 share)"
            value={fmtPrice(lossPerShare)}
            tone="text-loss"
          />
        )}
        <KeyLine label="Strategy" value={friendlyStrategy(item.strategy_name)} />
        <KeyLine label="Data time" value={fmtDateTime(item.last_data_update)} />
        <KeyLine label="Test status" value="Unvalidated" tone="text-loss" />
        {isExpert && (
          <>
            <KeyLine label="Rank score" value={`${item.ranking_score.toFixed(1)} / 100`} />
            <KeyLine label="AI probability" value={fmtProb(item.calibrated_ml_probability, 1)} />
            <KeyLine
              label="Risk : reward"
              value={item.risk_reward_ratio !== null ? `1 : ${item.risk_reward_ratio.toFixed(2)}` : "—"}
            />
          </>
        )}
      </div>

      {/* Actions */}
      <div className="mt-auto flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onSelect}
            className="inline-flex items-center gap-1 rounded-lg bg-accent/12 px-2.5 py-1.5 text-xs font-medium text-accent transition hover:bg-accent/20"
          >
            Check stock
            <ArrowRight className="h-3 w-3" aria-hidden="true" />
          </button>
          {onSaveStock && (
            <button
              type="button"
              onClick={onSaveStock}
              className="rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs text-ink-2 transition hover:border-accent/40 hover:text-ink"
            >
              + Watchlist
            </button>
          )}
        </div>
        <button
          type="button"
          onClick={onToggleExpand}
          aria-expanded={expanded}
          className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium text-ink-2 hover:bg-raised hover:text-ink"
        >
          Why
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform ${expanded ? "rotate-180" : ""}`}
            aria-hidden="true"
          />
        </button>
      </div>

      {expanded && (
        <div className="border-t border-line pt-3">
          <SignalDetailDrawer item={item} />
        </div>
      )}
    </article>
  );
}

export function SignalsTable({
  screener,
  forwardTest,
  categories,
  savedScreeners,
  filters,
  customSymbolsText,
  selectedSymbol,
  loading,
  onSelect,
  onSaveStock,
  onOpenPaperTest,
  onFilterChange,
  onCustomSymbolsChange,
  onRunCustomScan,
  onRefreshFeed,
  onResetFilters,
  onSaveScreener,
  onApplySavedScreener,
  onDeleteSavedScreener,
}: SignalsTableProps) {
  const { isExpert } = useUiPreferences();
  // Default to V3 tab in the live app (when forwardTest prop is supplied);
  // keep older tab default when omitted (backward-compat for isolated tests).
  const [activeTab, setActiveTab] = useState<IdeasTabId>(
    forwardTest !== undefined ? "v3" : "older"
  );
  const [expandedSignalId, setExpandedSignalId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [screenerName, setScreenerName] = useState("");
  const [showExcluded, setShowExcluded] = useState(false);

  const frozenCfg = (forwardTest?.frozen_config as Record<string, unknown> | undefined) ?? null;
  const v3Signals: V3SignalLike[] = Array.isArray(forwardTest?.signals)
    ? (forwardTest.signals as V3SignalLike[])
    : [];
  const hasV3SignalsField = Array.isArray(forwardTest?.signals);

  const items: ScreenerItem[] = useMemo(() => screener?.items ?? [], [screener?.items]);
  const excluded = screener?.excluded_stocks ?? [];
  const nearMisses = screener?.near_misses ?? [];
  const gateHistogram = Object.entries(screener?.gate_histogram ?? {}).sort((a, b) => b[1] - a[1]);
  const categoryCounts = screener?.category_counts ?? {};
  const isCustomUniverse = filters.universe === "CUSTOM";

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = q
      ? items.filter(
          (i) =>
            i.symbol.toLowerCase().includes(q) ||
            i.name.toLowerCase().includes(q) ||
            (i.sector || "").toLowerCase().includes(q) ||
            i.strategy_name.toLowerCase().includes(q)
        )
      : items;
    return [...list].sort((a, b) => (b.ranking_score ?? 0) - (a.ranking_score ?? 0));
  }, [items, searchQuery]);

  return (
    <div className="space-y-4">
      {/* Primary separation tabs */}
      <div
        role="tablist"
        aria-label="Signal source"
        className="flex flex-wrap gap-2 rounded-xl border border-line bg-panel p-1.5"
      >
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "v3"}
          onClick={() => setActiveTab("v3")}
          className={`flex flex-1 items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition-colors sm:flex-none sm:px-4 ${
            activeTab === "v3"
              ? "bg-warn/15 text-warn ring-1 ring-warn/30"
              : "text-ink-2 hover:bg-raised hover:text-ink"
          }`}
        >
          <ShieldCheck className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>V3 paper test (PROVISIONAL)</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "older"}
          onClick={() => setActiveTab("older")}
          className={`flex flex-1 items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition-colors sm:flex-none sm:px-4 ${
            activeTab === "older"
              ? "bg-raised text-ink ring-1 ring-line"
              : "text-ink-2 hover:bg-raised/60 hover:text-ink"
          }`}
        >
          <ShieldAlert className="h-4 w-4 shrink-0 text-loss" aria-hidden="true" />
          <span>Older unvalidated signals</span>
        </button>
      </div>

      {/* ---------------- TAB 1: V3 PAPER TEST (PROVISIONAL) ---------------- */}
      {activeTab === "v3" && (
        <section role="tabpanel" aria-label="V3 paper test signals" className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warn/35 bg-warn/10 px-4 py-2.5 text-xs text-ink">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full bg-warn/20 px-2 py-0.5 font-semibold text-warn">
                PROVISIONAL: paper testing only
              </span>
              <span className="text-ink-2">
                Separate from older screener ideas. No real money. Auto-trading is OFF.
              </span>
            </div>
            {onOpenPaperTest && (
              <button
                type="button"
                onClick={onOpenPaperTest}
                className="inline-flex items-center gap-1 font-medium text-accent hover:underline"
              >
                Open Paper Test
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>

          {!hasV3SignalsField || v3Signals.length === 0 ? (
            <div className="card-soft flex flex-col items-center px-5 py-12 text-center">
              <span className="flex h-12 w-12 items-center justify-center rounded-full bg-warn/12 text-warn">
                <ClipboardCheck className="h-6 w-6" aria-hidden="true" />
              </span>
              <h2 className="mt-4 text-base font-semibold text-ink">
                V3 signal data isn&apos;t available right now
              </h2>
              <p className="mt-1.5 max-w-md text-xs leading-relaxed text-ink-2">
                The frozen V3 paper-test signals aren&apos;t available on this computer (or via the
                current summary API). We never fill this tab with older unvalidated signals or
                example picks.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {onOpenPaperTest && (
                  <button
                    type="button"
                    onClick={onOpenPaperTest}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-2 text-xs font-semibold text-white dark:text-[#0c1014]"
                  >
                    Open Paper Test
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setActiveTab("older")}
                  className="rounded-lg border border-line bg-panel px-3.5 py-2 text-xs font-medium text-ink transition hover:border-accent/50"
                >
                  View older unvalidated signals
                </button>
              </div>
            </div>
          ) : (
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {v3Signals.map((sig, i) => (
                <V3SignalCard
                  key={sig.signal_id ?? `${sig.symbol}-${i}`}
                  signal={sig}
                  frozenCfg={frozenCfg}
                  onSelect={onSelect}
                />
              ))}
            </div>
          )}
        </section>
      )}

      {/* ---------------- TAB 2: OLDER UNVALIDATED SIGNALS ---------------- */}
      {activeTab === "older" && (
        <section role="tabpanel" aria-label="Older unvalidated signals" className="space-y-4">
          <div className="rounded-xl border border-loss/30 bg-loss/5 px-4 py-2.5 text-xs text-ink-2">
            <strong className="font-semibold text-loss">Unvalidated:</strong> These ideas come from
            the older multi-engine screener, not the frozen V3 paper test. Every card is marked{" "}
            <strong className="font-medium text-ink">Unvalidated</strong> for honesty.
          </div>

          {/* Simple default filters */}
          <div className="card-soft space-y-3 p-4">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-[minmax(0,1.6fr)_180px_180px_auto]">
              <Field label="Search stock">
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="e.g. RELIANCE, TCS, Banking"
                  className={controlClass}
                />
              </Field>
              <Field label="Suggestion type">
                <select
                  value={filters.action ?? ""}
                  onChange={(e) =>
                    onFilterChange({ action: e.target.value as ScreenerFilterParams["action"] })
                  }
                  className={controlClass}
                >
                  <option value="">All suggestions</option>
                  <option value="BUY">Bullish setup</option>
                  <option value="SELL">Bearish setup</option>
                  <option value="WAIT">Wait / no setup</option>
                </select>
              </Field>
              <Field label="Stock group">
                <select
                  value={filters.universe ?? "NIFTY200"}
                  onChange={(e) => onFilterChange({ universe: e.target.value })}
                  className={controlClass}
                >
                  {UNIVERSES.map((u) => (
                    <option key={u.id} value={u.id}>
                      {u.label}
                    </option>
                  ))}
                </select>
              </Field>
              <div className="flex items-end gap-2">
                {onRefreshFeed && (
                  <button
                    type="button"
                    onClick={onRefreshFeed}
                    disabled={loading}
                    className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-line bg-raised px-3 text-xs font-medium text-ink hover:border-accent/40 disabled:opacity-50"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} aria-hidden="true" />
                    Refresh
                  </button>
                )}
                <button
                  type="button"
                  onClick={onResetFilters}
                  className="h-9 rounded-lg px-2.5 text-xs text-ink-3 hover:text-ink"
                >
                  Reset
                </button>
              </div>
            </div>

            {isCustomUniverse && (
              <div className="flex flex-wrap items-end gap-2 border-t border-line pt-3">
                <Field label="Custom symbols (comma-separated)" className="min-w-[220px] flex-1">
                  <input
                    type="text"
                    value={customSymbolsText}
                    onChange={(e) => onCustomSymbolsChange(e.target.value)}
                    placeholder="RELIANCE, TCS, INFY"
                    className={`${controlClass} num`}
                  />
                </Field>
                <button
                  type="button"
                  onClick={onRunCustomScan}
                  disabled={loading}
                  className="h-9 rounded-lg bg-accent px-3.5 text-xs font-semibold text-white disabled:opacity-50 dark:text-[#0c1014]"
                >
                  Scan list
                </button>
              </div>
            )}

            {/* Extra filters only in Expert mode */}
            {isExpert && (
              <div className="space-y-3 border-t border-line pt-3">
                <div className="text-[11px] font-semibold uppercase tracking-wide text-ink-3">
                  Expert filters
                </div>
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <Field label="Sector">
                    <select
                      value={filters.sector ?? ""}
                      onChange={(e) => onFilterChange({ sector: e.target.value })}
                      className={controlClass}
                    >
                      <option value="">All sectors</option>
                      {SECTORS.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Market cap">
                    <select
                      value={filters.market_cap ?? ""}
                      onChange={(e) => onFilterChange({ market_cap: e.target.value })}
                      className={controlClass}
                    >
                      <option value="">All sizes</option>
                      <option value="LARGE_CAP">Large cap</option>
                      <option value="MID_CAP">Mid cap</option>
                      <option value="SMALL_CAP">Small cap</option>
                    </select>
                  </Field>
                  <Field label="Market mood">
                    <select
                      value={filters.regime ?? ""}
                      onChange={(e) => onFilterChange({ regime: e.target.value })}
                      className={controlClass}
                    >
                      <option value="">Any mood</option>
                      {REGIMES.map((r) => (
                        <option key={r} value={r}>
                          {humanize(r)}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label="Quick pick">
                    <select
                      value={filters.category ?? ""}
                      onChange={(e) => onFilterChange({ category: e.target.value })}
                      className={controlClass}
                    >
                      <option value="">All categories</option>
                      {categories.map((cat) => (
                        <option key={cat.id} value={cat.id}>
                          {friendlyCategory(cat.id, cat.label)}
                          {categoryCounts[cat.id] ? ` (${categoryCounts[cat.id]})` : ""}
                        </option>
                      ))}
                    </select>
                  </Field>
                </div>

                {/* Saved screeners */}
                <div className="flex flex-wrap items-center gap-2 pt-1 text-xs">
                  <input
                    type="text"
                    value={screenerName}
                    onChange={(e) => setScreenerName(e.target.value)}
                    placeholder="Save current filters as..."
                    className="h-8 w-48 rounded-lg border border-line bg-canvas px-2.5 text-xs text-ink"
                  />
                  <button
                    type="button"
                    disabled={!screenerName.trim()}
                    onClick={() => {
                      if (!screenerName.trim()) return;
                      onSaveScreener(screenerName.trim());
                      setScreenerName("");
                    }}
                    className="h-8 rounded-lg border border-line bg-raised px-2.5 text-xs text-ink disabled:opacity-40"
                  >
                    Save filter
                  </button>
                  {savedScreeners.map((s) => (
                    <span
                      key={s.id}
                      className="inline-flex items-center gap-1 rounded-full border border-line bg-canvas px-2.5 py-1 text-xs"
                    >
                      <button
                        type="button"
                        onClick={() => onApplySavedScreener(s)}
                        className="text-ink hover:text-accent"
                      >
                        {s.name}
                      </button>
                      <button
                        type="button"
                        aria-label={`Delete saved filter ${s.name}`}
                        onClick={() => onDeleteSavedScreener(s.id)}
                        className="text-ink-3 hover:text-loss"
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Results summary line */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-3">
            <span>
              {loading
                ? "Checking stocks…"
                : `Showing ${filteredItems.length} of ${screener?.scanned_count ?? 0} stocks checked`}
            </span>
            {screener?.generated_at_iso && (
              <span className="num">Scan time: {fmtDateTime(screener.generated_at_iso)}</span>
            )}
          </div>

          {/* Signal cards */}
          {loading && filteredItems.length === 0 ? (
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3" aria-busy="true">
              {[0, 1, 2].map((i) => (
                <div key={i} className="h-64 animate-pulse rounded-xl border border-line bg-panel" />
              ))}
            </div>
          ) : filteredItems.length === 0 ? (
            <div className="card-soft px-5 py-10 text-center">
              <p className="text-sm font-semibold text-ink">
                No stock passes the current filters
              </p>
              <p className="mx-auto mt-1 max-w-md text-xs text-ink-3">
                Try resetting the filters, switching to a broader stock group, or making sure the
                local data server is running.
              </p>
              <button
                type="button"
                onClick={onResetFilters}
                className="mt-4 rounded-lg border border-line bg-panel px-3.5 py-2 text-xs font-medium text-ink hover:border-accent/50"
              >
                Reset filters
              </button>
            </div>
          ) : (
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {filteredItems.map((item) => {
                const key = item.signal_id || `${item.exchange}-${item.symbol}`;
                return (
                  <OlderSignalCard
                    key={key}
                    item={item}
                    selected={item.symbol === selectedSymbol}
                    expanded={expandedSignalId === key}
                    isExpert={isExpert}
                    onToggleExpand={() =>
                      setExpandedSignalId((prev) => (prev === key ? null : key))
                    }
                    onSelect={() => onSelect(item.symbol, item.exchange)}
                    onSaveStock={
                      onSaveStock ? () => onSaveStock(item.symbol, item.exchange) : undefined
                    }
                  />
                );
              })}
            </div>
          )}

          {/* Expert-only diagnostics */}
          {isExpert && (excluded.length > 0 || nearMisses.length > 0 || gateHistogram.length > 0) && (
            <div className="card-soft p-4">
              <button
                type="button"
                onClick={() => setShowExcluded((v) => !v)}
                className="flex w-full items-center justify-between text-xs font-semibold text-ink"
              >
                <span>
                  Skipped &amp; near-miss diagnostics ({excluded.length} skipped, {nearMisses.length} near-miss)
                </span>
                <span className="text-ink-3">{showExcluded ? "Hide" : "Show"}</span>
              </button>
              {showExcluded && (
                <div className="mt-3 space-y-3 border-t border-line pt-3 text-xs text-ink-2">
                  {gateHistogram.length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {gateHistogram.map(([gate, count]) => (
                        <span key={gate} className="rounded bg-raised px-2 py-0.5 text-[11px]">
                          {humanize(gate)}: <strong className="num text-ink">{count}</strong>
                        </span>
                      ))}
                    </div>
                  )}
                  {excluded.length > 0 && (
                    <div className="max-h-48 overflow-y-auto">
                      {excluded.slice(0, 25).map((ex) => (
                        <div
                          key={`${ex.exchange}-${ex.symbol}`}
                          className="flex justify-between gap-2 border-b border-line/50 py-1"
                        >
                          <span className="num font-medium text-ink">{ex.symbol}</span>
                          <span className="truncate text-ink-3">{ex.reason}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Plain-English help */}
          <section
            aria-label="How to read these signals"
            className="card-soft p-4 text-xs leading-relaxed text-ink-2"
          >
            <h3 className="mb-1 font-semibold text-ink">How to read these signals</h3>
            <p>
              These older multi-engine ideas are <strong className="text-ink">unvalidated</strong>{" "}
              research scans, not investment advice. Only take a stop-loss, target, or rupee loss
              seriously if the card lists one. For the frozen 90-day paper test, use the{" "}
              <button
                type="button"
                onClick={() => setActiveTab("v3")}
                className="font-medium text-accent hover:underline"
              >
                V3 paper test (PROVISIONAL)
              </button>{" "}
              tab.
            </p>
          </section>
        </section>
      )}
    </div>
  );
}
