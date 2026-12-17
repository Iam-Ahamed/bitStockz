"use client";

import { Fragment, useMemo, useState, type ReactNode } from "react";
import type {
  SavedScreenerItem,
  ScreenerCategoryInfo,
  ScreenerFilterParams,
  ScreenerItem,
  ScreenerResponse,
  SignalAction,
} from "@/types/market";
import { friendlyAction, friendlyCategory, friendlyStrategy, humanize, toneOf, toneText } from "@/lib/format";

interface SignalsTableProps {
  screener: ScreenerResponse | null;
  categories: ScreenerCategoryInfo[];
  savedScreeners: SavedScreenerItem[];
  filters: ScreenerFilterParams;
  customSymbolsText: string;
  selectedSymbol: string;
  loading: boolean;
  onSelect: (symbol: string, exchange: string) => void;
  onSaveStock?: (symbol: string, exchange: string) => void;
  onFilterChange: (patch: Partial<ScreenerFilterParams>) => void;
  onCustomSymbolsChange: (value: string) => void;
  onRunCustomScan: () => void;
  onRefreshFeed?: () => void;
  onResetFilters: () => void;
  onSaveScreener: (name: string) => void;
  onApplySavedScreener: (saved: SavedScreenerItem) => void;
  onDeleteSavedScreener: (id: string) => void;
}

type SortKey =
  | "ranking_score"
  | "symbol"
  | "last_price"
  | "change_pct"
  | "calibrated_ml_probability"
  | "expected_return_pct"
  | "risk_reward_ratio"
  | "sector";

const UNIVERSES = [
  { id: "NIFTY50", label: "NIFTY 50 (fast)" },
  { id: "NIFTY100", label: "NIFTY 100" },
  { id: "NIFTY200", label: "NIFTY 200" },
  { id: "NIFTY300", label: "NIFTY 300 (AI Full Scan)" },
  { id: "NIFTY500", label: "NIFTY 500" },
  { id: "MIDCAP", label: "Midcap" },
  { id: "SMALLCAP", label: "Smallcap" },
  { id: "BSE", label: "Selected BSE" },
  { id: "ALL", label: "Top 1,300 NSE + BSE" },
  { id: "CUSTOM", label: "Custom watchlist" },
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

/* ---------------------------------------------------------------- *
 * Small building blocks
 * ---------------------------------------------------------------- */

function Stat({
  label,
  value,
  tone = "",
}: {
  label: string;
  value: ReactNode;
  tone?: string;
}) {
  return (
    <div className="min-w-0 px-1">
      <div className="text-[11px] text-ink-3">{label}</div>
      <div className={`num truncate text-sm font-medium ${tone || "text-ink"}`}>{value}</div>
    </div>
  );
}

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
    <label className={`flex min-w-0 flex-col gap-1 text-[11px] text-ink-3 ${className}`}>
      {label}
      {children}
    </label>
  );
}

const controlClass =
  "h-8 w-full rounded-md border border-line bg-raised/60 px-2 text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none";

function actionClass(action: SignalAction): string {
  if (action === "BUY") return "bg-gain/15 text-gain";
  if (action === "SELL") return "bg-loss/15 text-loss";
  return "bg-warn/15 text-warn";
}

function decisionClass(item: ScreenerItem): string {
  if (item.decision_tier === "IDEA") return "bg-warn/15 text-warn";
  return actionClass(item.action);
}

function qualityClass(qualityLevel: string): string {
  const q = qualityLevel.toLowerCase();
  if (q.startsWith("high")) return "text-gain";
  if (q.startsWith("moderate")) return "text-accent";
  if (q.startsWith("watchlist")) return "text-warn";
  if (q.startsWith("avoid")) return "text-loss";
  return "text-ink-3";
}

function freshness(item: ScreenerItem): string {
  if (item.data_freshness_label) return humanize(item.data_freshness_label);
  if (item.is_stale) return "Stale, blocked";
  if (item.is_delayed_data) return "Delayed end of day";
  return "Live";
}

function freshnessClass(item: ScreenerItem): string {
  if (item.data_freshness_label === "STALE_BLOCKED" || item.is_stale) return "text-loss";
  if (item.data_freshness_label === "DELAYED_EOD" || item.is_delayed_data) return "text-warn";
  return "text-gain";
}

function price(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `₹${val.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

/** Probabilities arrive as 0..1. */
function prob(val: number | null | undefined, digits = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(digits)}%`;
}

function signedPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  return `${val > 0 ? "+" : ""}${val.toFixed(digits)}%`;
}

function timeOf(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" });
}

/* ---------------------------------------------------------------- *
 * Detail blocks
 * ---------------------------------------------------------------- */

function DetailCard({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-canvas/60 p-3">
      <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-ink-2">{title}</div>
      {children}
    </div>
  );
}

function KeyValue({ label, value, tone = "" }: { label: string; value: ReactNode; tone?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-0.5 text-xs">
      <span className="text-ink-3">{label}</span>
      <span className={`num min-w-0 truncate text-right ${tone || "text-ink"}`}>{value}</span>
    </div>
  );
}

function SignalDetail({ item }: { item: ScreenerItem }) {
  const blocked = item.reasons_block ?? [];
  const passed = item.reasons_pass ?? [];
  const gates = item.entry_quality_gates ?? [];

  return (
    <div className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <DetailCard title="Why this stock">
          {item.why_selected.length === 0 ? (
            <p className="text-xs text-ink-3">No reasons were recorded.</p>
          ) : (
            <ul className="space-y-1 text-xs text-ink-2">
              {item.why_selected.slice(0, 6).map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-accent">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          )}
        </DetailCard>

        <DetailCard title="Trade plan">
          <KeyValue
            label="Entry zone"
            value={
              item.entry_zone.length === 2
                ? `${price(item.entry_zone[0])} – ${price(item.entry_zone[1])}`
                : price(item.entry_price)
            }
          />
          <KeyValue label="Stop loss" value={price(item.stop_loss)} tone="text-loss" />
          <KeyValue label="Target 1" value={price(item.target_1)} tone="text-gain" />
          <KeyValue label="Target 2" value={price(item.target_2)} tone="text-gain" />
          <KeyValue label="Target 3" value={price(item.target_3)} tone="text-gain" />
          <KeyValue
            label="Risk : reward"
            value={item.risk_reward_ratio !== null ? `1 : ${item.risk_reward_ratio.toFixed(2)}` : "—"}
            tone="text-accent"
          />
        </DetailCard>

        <DetailCard title="Model and data">
          <KeyValue label="Ranking score" value={`${item.ranking_score.toFixed(1)} / 100`} />
          <KeyValue label="AI probability" value={prob(item.calibrated_ml_probability, 1)} />
          <KeyValue label="Target 1 before stop" value={prob(item.prob_target1_before_sl)} />
          <KeyValue label="Model agreement" value={prob(item.model_agreement)} />
          <KeyValue label="Prediction uncertainty" value={prob(item.prediction_uncertainty)} />
          <KeyValue
            label="Ledger sample"
            value={
              item.evidence_sample_size != null && item.evidence_sample_size > 0
                ? `n=${item.evidence_sample_size}`
                : "n=0 (unvalidated)"
            }
          />
          <KeyValue
            label="95% Wilson CI"
            value={
              item.evidence_ci_low_pct != null && item.evidence_ci_high_pct != null
                ? `${item.evidence_ci_low_pct.toFixed(1)}%–${item.evidence_ci_high_pct.toFixed(1)}%`
                : "—"
            }
          />
          <KeyValue
            label="Prediction reliability"
            value={
              item.prediction_reliability !== null
                ? `${item.prediction_reliability.toFixed(0)} / 100`
                : "—"
            }
          />
          <KeyValue label="Relative volume" value={`${item.relative_volume.toFixed(2)}×`} />
          <KeyValue label="Avg turnover" value={`₹${item.avg_daily_turnover_cr.toFixed(1)} Cr`} />
        </DetailCard>

        <DetailCard title="Validation">
          <KeyValue label="MTF alignment" value={humanize(item.mtf_alignment_summary)} />
          <KeyValue label="Sector strength" value={signedPct(item.sector_strength_pct)} />
          <KeyValue label="Relative strength" value={signedPct(item.relative_strength_pct)} />
          <KeyValue label="Lifecycle" value={humanize(item.lifecycle_state) || "—"} />
          <KeyValue label="Signal status" value={humanize(item.signal_status)} />
          <KeyValue label="Data freshness" value={freshness(item)} tone={freshnessClass(item)} />
          <KeyValue label="Last update" value={timeOf(item.last_data_update)} />
        </DetailCard>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <DetailCard title="Invalidation">
          <p className="text-xs text-ink-2">{item.invalidation_condition || "Not recorded."}</p>
        </DetailCard>

        <DetailCard title="Entry quality gates">
          {gates.length === 0 ? (
            <p className="text-xs text-ink-3">No gates recorded.</p>
          ) : (
            <ul className="space-y-1 text-xs">
              {gates.map((g, i) => (
                <li key={`${g.gate}-${i}`} className="flex gap-1.5">
                  <span className={g.passed === false ? "text-loss" : "text-gain"}>
                    {g.passed === false ? "✕" : "✓"}
                  </span>
                  <span className="text-ink-2">
                    <span className="num text-ink">{g.gate ?? "Gate"}</span>
                    {g.reason ? ` — ${g.reason}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </DetailCard>

        <DetailCard title={item.action === "WAIT" ? "Why wait" : "Passed checks"}>
          {item.action === "WAIT" && blocked.length > 0 ? (
            <ul className="space-y-1 text-xs text-ink-2">
              {blocked.map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-warn">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          ) : passed.length > 0 ? (
            <ul className="space-y-1 text-xs text-ink-2">
              {passed.slice(0, 4).map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-gain">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-ink-3">No extra checks were recorded.</p>
          )}
        </DetailCard>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- *
 * Row
 * ---------------------------------------------------------------- */

function Ribbon({
  item,
  onSelect,
  onSaveStock,
}: {
  item: ScreenerItem;
  onSelect: () => void;
  onSaveStock?: () => void;
}) {
  const tone = toneOf(item.change_pct);
  return (
    <div className="flex items-center justify-between gap-3 px-4 py-3">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <span className="num text-sm font-semibold text-ink">{item.symbol}</span>
          <span className={`rounded px-1.5 py-px text-[11px] font-semibold ${decisionClass(item)}`}>
            {item.decision_tier === "IDEA" ? "IDEA" : friendlyAction(item.action)}
          </span>
        </div>
        <div className="truncate text-[11px] text-ink-3">
          {item.name} · {friendlyStrategy(item.strategy_name)}
        </div>
        <div className="mt-0.5 text-[11px] text-ink-3">
          {humanize(item.horizon)} · {item.expected_holding_period} · AI chance {prob(item.calibrated_ml_probability)}
        </div>
      </div>
      <div className="shrink-0 text-right">
        <div className="num text-sm text-ink">{price(item.last_price)}</div>
        <div className={`num text-xs ${toneText[tone]}`}>{signedPct(item.change_pct)}</div>
        <div className="mt-1 flex justify-end gap-1.5">
          {onSaveStock && (
            <button
              type="button"
              onClick={onSaveStock}
              className="rounded border border-line px-1.5 py-0.5 text-[10px] text-ink-2 hover:text-gain"
            >
              + Watchlist
            </button>
          )}
          <button
            type="button"
            onClick={onSelect}
            className="rounded border border-accent/40 px-1.5 py-0.5 text-[10px] text-accent"
          >
            Open
          </button>
        </div>
      </div>
    </div>
  );
}

function styleLabel(value: string): string {
  return value.replace(/_/g, "-").toUpperCase();
}

function SkeletonRows({ count = 6 }: { count?: number }) {
  return (
    <div className="space-y-3 px-4 py-4" aria-busy="true">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="flex items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="h-3 w-28 animate-pulse rounded bg-raised" />
            <div className="h-2.5 w-44 animate-pulse rounded bg-raised/70" />
          </div>
          <div className="h-3 w-20 animate-pulse rounded bg-raised" />
        </div>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- *
 * Main view
 * ---------------------------------------------------------------- */

export function SignalsTable({
  screener,
  categories,
  savedScreeners,
  filters,
  customSymbolsText,
  selectedSymbol,
  loading,
  onSelect,
  onSaveStock,
  onFilterChange,
  onCustomSymbolsChange,
  onRunCustomScan,
  onRefreshFeed,
  onResetFilters,
  onSaveScreener,
  onApplySavedScreener,
  onDeleteSavedScreener,
}: SignalsTableProps) {
  const [expandedSignalId, setExpandedSignalId] = useState<string | null>(null);
  const [showExcluded, setShowExcluded] = useState(false);
  const [showFilters, setShowFilters] = useState(false);
  const [showMoreFilters, setShowMoreFilters] = useState(false);
  const [onlyActionable, setOnlyActionable] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("ranking_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(8);
  const [screenerName, setScreenerName] = useState("");

  const items: ScreenerItem[] = useMemo(() => screener?.items ?? [], [screener?.items]);
  const excluded = screener?.excluded_stocks ?? [];
  const categoryCounts = screener?.category_counts ?? {};
  const nearMisses = screener?.near_misses ?? [];
  const gateHistogram = Object.entries(screener?.gate_histogram ?? {}).sort((a, b) => b[1] - a[1]);
  const isCustomUniverse = filters.universe === "CUSTOM";

  const activeFilterCount = [
    filters.action,
    filters.sector,
    filters.market_cap,
    filters.regime,
    filters.strategy,
    filters.min_rr,
    filters.min_expected_return,
    filters.min_rel_volume,
    filters.min_reliability,
    filters.category,
  ].filter((v) => v !== undefined && v !== null && v !== "").length;

  const filteredAndSorted = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const byAction = onlyActionable
      ? items.filter((i) => i.action === "BUY" || i.action === "SELL" || i.decision_tier === "IDEA")
      : items;
    const searched = q
      ? byAction.filter(
          (i) =>
            i.symbol.toLowerCase().includes(q) ||
            i.name.toLowerCase().includes(q) ||
            (i.sector || "").toLowerCase().includes(q) ||
            i.strategy_name.toLowerCase().includes(q)
        )
      : byAction;

    return [...searched].sort((a, b) => {
      const mul = sortDir === "asc" ? 1 : -1;
      if (sortKey === "symbol" || sortKey === "sector") {
        const av = (a[sortKey] || "").toLowerCase();
        const bv = (b[sortKey] || "").toLowerCase();
        return av.localeCompare(bv) * mul;
      }
      const an = Number(a[sortKey] ?? -999999);
      const bn = Number(b[sortKey] ?? -999999);
      return (an - bn) * mul;
    });
  }, [items, searchQuery, sortKey, sortDir, onlyActionable]);

  const totalPages = Math.max(1, Math.ceil(filteredAndSorted.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pagedItems = filteredAndSorted.slice((safePage - 1) * pageSize, safePage * pageSize);

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortKey(key);
      setSortDir(key === "symbol" || key === "sector" ? "asc" : "desc");
    }
    setPage(1);
  };

  const arrow = (key: SortKey) => (sortKey !== key ? "" : sortDir === "desc" ? " ↓" : " ↑");

  const sortable = (key: SortKey, label: string, className = "") => (
    <th className={`px-3 py-2 font-medium ${className}`}>
      <button
        type="button"
        onClick={() => toggleSort(key)}
        className="inline-flex items-center gap-1 text-ink-3 hover:text-ink"
        aria-label={`Sort by ${label}`}
      >
        {label}
        {arrow(key)}
      </button>
    </th>
  );

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="rounded-xl border border-line bg-panel">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-4 py-3.5">
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-ink">Stock ideas</h2>
            <p className="mt-0.5 text-xs text-ink-3">
              Stocks that match the current scan. Click a stock to open its research page.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Search stock, sector or strategy"
              aria-label="Search results"
              className="h-8 w-full rounded-md border border-line bg-raised/60 px-2.5 text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none sm:w-56"
            />
            <button
              type="button"
              onClick={() => {
                setOnlyActionable((v) => !v);
                setPage(1);
              }}
              aria-pressed={onlyActionable}
              title="Hide rows that say Wait / no setup"
              className={`flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs ${
                onlyActionable
                  ? "border-accent/40 bg-accent/10 text-accent"
                  : "border-line bg-raised/60 text-ink-2 hover:text-ink"
              }`}
            >
              Clear setups only
            </button>
            <button
              type="button"
              onClick={() => setShowFilters((v) => !v)}
              aria-expanded={showFilters}
              className={`flex h-8 items-center gap-1.5 rounded-md border px-2.5 text-xs ${
                showFilters || activeFilterCount > 0
                  ? "border-accent/40 bg-accent/10 text-accent"
                  : "border-line bg-raised/60 text-ink-2 hover:text-ink"
              }`}
            >
              Filters
              {activeFilterCount > 0 && (
                <span className="num rounded bg-accent/20 px-1 text-[10px]">{activeFilterCount}</span>
              )}
            </button>
            {onRefreshFeed && (
              <button
                type="button"
                onClick={onRefreshFeed}
                disabled={loading}
                className="h-8 rounded-md border border-line bg-raised/60 px-2.5 text-xs text-ink-2 hover:text-ink disabled:opacity-50"
              >
                Refresh scan
              </button>
            )}
            <button
              type="button"
              onClick={onResetFilters}
              className="h-8 rounded-md px-2 text-xs text-ink-3 hover:text-ink"
            >
              Reset
            </button>
          </div>
        </div>

        {/* Scan summary */}
        <div className="grid grid-cols-2 gap-3 border-b border-line px-4 py-3 sm:grid-cols-4">
          <Stat
            label="Stocks checked"
            value={loading ? "Scanning…" : (screener?.scanned_count ?? 0).toLocaleString("en-IN")}
          />
          <Stat label="Passed filters" value={(screener?.eligible_count ?? 0).toLocaleString("en-IN")} />
          <Stat
            label="Data quality"
            value={
              screener?.validation
                ? `${screener.validation.checks_passed}/${screener.validation.checks_run}`
                : "—"
            }
            tone={
              screener?.validation && screener.validation.checks_failed > 0 ? "text-warn" : "text-gain"
            }
          />
          <div className="min-w-0 px-1">
            <div className="text-[11px] text-ink-3">Skipped</div>
            {excluded.length > 0 ? (
              <button
                type="button"
                onClick={() => setShowExcluded((v) => !v)}
                aria-expanded={showExcluded}
                className="num text-sm font-medium text-warn hover:underline"
              >
                {screener?.excluded_count ?? excluded.length} {showExcluded ? "▴" : "▾"}
              </button>
            ) : (
              <div className="num text-sm font-medium text-ink">0</div>
            )}
          </div>
        </div>

        {(screener?.ai_market_summary || (screener?.ai_top_picks?.length ?? 0) > 0) && (
          <div className="border-b border-line bg-accent/[0.04] px-4 py-3">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-accent">
              AI view of this scan
            </div>
            {screener?.ai_market_summary && (
              <p className="mt-1 text-xs leading-relaxed text-ink-2">{screener.ai_market_summary}</p>
            )}
            {(screener?.ai_top_picks?.length ?? 0) > 0 && (
              <div className="mt-2 flex flex-wrap gap-2">
                {screener!.ai_top_picks!.slice(0, 5).map((pick, i) => {
                  const sym = String(pick.symbol ?? "");
                  const action = String(pick.action ?? "");
                  const rank = pick.ai_rank ?? i + 1;
                  const reason = pick.ai_pick_rationale ? String(pick.ai_pick_rationale) : "";
                  return (
                    <button
                      key={`${sym}-${i}`}
                      type="button"
                      onClick={() => sym && onSelect(sym, "NSE")}
                      title={reason}
                      className="flex items-center gap-2 rounded-md border border-line bg-raised/60 px-2 py-1 text-[11px] hover:border-accent/50"
                    >
                      <span className="num text-ink-3">#{String(rank)}</span>
                      <span className="num font-semibold text-ink">{sym}</span>
                      <span className="text-ink-3">{friendlyAction(action)}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {screener?.validation && screener.validation.issues.length > 0 && (
          <div className="border-b border-warn/25 bg-warn/[0.07] px-4 py-2 text-[11px] text-warn">
            {screener.validation.issues.slice(0, 3).map((issue) => (
              <div key={`${issue.symbol}-${issue.check}`}>
                {issue.symbol} · {issue.check}: {issue.detail}
              </div>
            ))}
            {screener.validation.issues.length > 3 && (
              <div>+{screener.validation.issues.length - 3} more data issues</div>
            )}
          </div>
        )}

        {showExcluded && excluded.length > 0 && (
          <div className="flex flex-wrap gap-1.5 border-b border-line bg-canvas/50 px-4 py-2.5">
            {excluded.map((ex) => (
              <span
                key={`${ex.exchange}-${ex.symbol}`}
                className="rounded border border-line bg-raised/60 px-2 py-0.5 text-[11px] text-ink-2"
              >
                <span className="num text-ink">{ex.symbol}</span> · {ex.reason}
              </span>
            ))}
          </div>
        )}

        {/* Filters */}
        {showFilters && (
          <div className="grid grid-cols-2 gap-2.5 border-b border-line bg-canvas/40 px-4 py-3 sm:grid-cols-3 lg:grid-cols-5">
            <Field label="Universe">
              <select
                value={filters.universe || "ALL"}
                onChange={(e) => {
                  onFilterChange({ universe: e.target.value });
                  setPage(1);
                }}
                className={controlClass}
              >
                {UNIVERSES.map((u) => (
                  <option key={u.id} value={u.id}>
                    {u.label}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Setup">
              <select
                value={filters.action || ""}
                onChange={(e) => {
                  onFilterChange({ action: (e.target.value || "") as SignalAction | "" });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">All setups</option>
                <option value="BUY">Bullish setup (research)</option>
                <option value="SELL">Bearish setup (research)</option>
                <option value="WAIT">Wait / no setup</option>
              </select>
            </Field>
            <Field label="Sector">
              <select
                value={filters.sector || ""}
                onChange={(e) => {
                  onFilterChange({ sector: e.target.value });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">All sectors</option>
                {SECTORS.map((sec) => (
                  <option key={sec} value={sec}>
                    {sec}
                  </option>
                ))}
              </select>
            </Field>
            <div className="col-span-2 flex items-center sm:col-span-3 lg:col-span-5">
              <button
                type="button"
                onClick={() => setShowMoreFilters((v) => !v)}
                aria-expanded={showMoreFilters}
                className="text-xs font-medium text-accent hover:underline"
              >
                {showMoreFilters ? "Hide extra filters" : "More filters (advanced)"}
              </button>
            </div>
            {showMoreFilters && (
              <>
            <Field label="Company size">
              <select
                value={filters.market_cap || ""}
                onChange={(e) => {
                  onFilterChange({ market_cap: e.target.value });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">All caps</option>
                <option value="LARGE_CAP">Large cap</option>
                <option value="MID_CAP">Mid cap</option>
                <option value="SMALL_CAP">Small cap</option>
              </select>
            </Field>
            <Field label="Market mood">
              <select
                value={filters.regime || ""}
                onChange={(e) => {
                  onFilterChange({ regime: e.target.value });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">All regimes</option>
                {REGIMES.map((reg) => (
                  <option key={reg} value={reg}>
                    {humanize(reg)}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Ready-made style">
              <select
                value={filters.preset || ""}
                onChange={(e) => {
                  onFilterChange({ preset: e.target.value || undefined });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">None</option>
                <option value="MINERVINI_TREND">Minervini Trend Template</option>
                <option value="CANSLIM_RS">CANSLIM RS</option>
                <option value="CONSOLIDATION_BREAKOUT">Consolidation Breakout</option>
                <option value="BREAKOUT_WATCH">Breakout Watch</option>
                <option value="PULLBACK_BUYS">Pullback Setups</option>
                <option value="SWING_LEADERS">Swing Leaders</option>
                <option value="HIGH_PROBABILITY_ONLY">High Reliability</option>
              </select>
            </Field>
            <Field label="Min reward per ₹1 risk">
              <select
                value={filters.min_rr !== undefined ? String(filters.min_rr) : ""}
                onChange={(e) => {
                  onFilterChange({ min_rr: e.target.value ? Number(e.target.value) : undefined });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">Any</option>
                <option value="1.5">1.5 or more</option>
                <option value="2">2.0 or more</option>
                <option value="2.5">2.5 or more</option>
              </select>
            </Field>
            <Field label="Min estimated return">
              <select
                value={filters.min_expected_return !== undefined ? String(filters.min_expected_return) : ""}
                onChange={(e) => {
                  onFilterChange({
                    min_expected_return: e.target.value ? Number(e.target.value) : undefined,
                  });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">Any</option>
                <option value="1.5">1.5% or more</option>
                <option value="2">2.0% or more</option>
                <option value="3">3.0% or more</option>
              </select>
            </Field>
            <Field label="Min volume vs normal">
              <select
                value={filters.min_rel_volume !== undefined ? String(filters.min_rel_volume) : ""}
                onChange={(e) => {
                  onFilterChange({ min_rel_volume: e.target.value ? Number(e.target.value) : undefined });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">Any</option>
                <option value="1.2">1.2× or more</option>
                <option value="1.5">1.5× or more</option>
                <option value="2">2.0× or more</option>
              </select>
            </Field>
            <Field label="Min AI reliability">
              <select
                value={filters.min_reliability !== undefined ? String(filters.min_reliability) : ""}
                onChange={(e) => {
                  onFilterChange({ min_reliability: e.target.value ? Number(e.target.value) : undefined });
                  setPage(1);
                }}
                className={controlClass}
              >
                <option value="">Any</option>
                <option value="40">40 or more</option>
                <option value="55">55 or more</option>
                <option value="70">70 or more</option>
              </select>
            </Field>
            <Field label="Strategy name">
              <input
                type="text"
                value={filters.strategy || ""}
                onChange={(e) => {
                  onFilterChange({ strategy: e.target.value });
                  setPage(1);
                }}
                placeholder="e.g. EMA pullback"
                className={controlClass}
              />
            </Field>
              </>
            )}
          </div>
        )}

        {isCustomUniverse && (
          <div className="flex flex-wrap items-center gap-2 border-b border-line bg-canvas/40 px-4 py-2.5">
            <span className="text-[11px] text-ink-2">Symbols</span>
            <input
              type="text"
              value={customSymbolsText}
              onChange={(e) => onCustomSymbolsChange(e.target.value)}
              placeholder="RELIANCE, TCS, INFY"
              className="h-8 min-w-[220px] flex-1 rounded-md border border-line bg-raised/60 px-2.5 font-mono text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none"
            />
            <button
              type="button"
              onClick={onRunCustomScan}
              disabled={loading}
              className="h-8 rounded-md bg-accent px-3 text-xs font-semibold text-canvas disabled:opacity-50"
            >
              Scan list
            </button>
          </div>
        )}

        {/* Categories */}
        <div className="flex items-center gap-2 px-4 py-2.5">
          <span className="shrink-0 text-[11px] text-ink-3">Quick picks</span>
          <div className="no-scrollbar flex flex-1 items-center gap-1.5 overflow-x-auto">
            <button
              type="button"
              onClick={() => {
                onFilterChange({ category: "" });
                setPage(1);
              }}
              className={`shrink-0 rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
                !filters.category
                  ? "border-accent/50 bg-accent/15 text-accent"
                  : "border-line bg-raised/50 text-ink-3 hover:text-ink"
              }`}
            >
              All
            </button>
            {categories
              .filter(
                (cat) =>
                  (cat.id !== "HIGH_VOLATILITY_WARNING" || filters.category === cat.id) &&
                  ((categoryCounts[cat.id] ?? 0) > 0 || filters.category === cat.id)
              )
              .map((cat) => {
                const active = filters.category === cat.id;
                const count = categoryCounts[cat.id] ?? 0;
                return (
                  <button
                    key={cat.id}
                    type="button"
                    onClick={() => {
                      onFilterChange({ category: active ? "" : cat.id });
                      setPage(1);
                    }}
                    className={`shrink-0 rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
                      active
                        ? "border-accent/50 bg-accent/15 text-accent"
                        : "border-line bg-raised/50 text-ink-2 hover:text-ink"
                    }`}
                  >
                    {friendlyCategory(cat.id, cat.label)}
                    <span className="num ml-1 text-[10px] opacity-70">{count}</span>
                  </button>
                );
              })}
          </div>
        </div>
      </div>

      {(gateHistogram.length > 0 || nearMisses.length > 0) && (
        <details className="group rounded-xl border border-line bg-panel">
          <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs [&::-webkit-details-marker]:hidden">
            <span>
              <span className="font-semibold text-ink">Scan details</span>
              <span className="ml-2 text-ink-3">For advanced users: why stocks were kept or skipped</span>
            </span>
            <span className="text-ink-3 group-open:hidden">Show</span>
            <span className="hidden text-ink-3 group-open:inline">Hide</span>
          </summary>
          <div className="grid gap-4 border-t border-line p-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,2fr)]">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-2">Checks in last scan</h3>
              <div className="mt-3 flex flex-wrap gap-2">
                {gateHistogram.map(([stage, count]) => (
                  <span key={stage} className="rounded-md border border-line bg-raised/50 px-2 py-1 text-[11px] text-ink-2">
                    {humanize(stage)} <span className="num ml-1 text-ink">{count}</span>
                  </span>
                ))}
              </div>
            </div>
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-2">
                Almost passed <span className="num ml-1 text-ink-3">({nearMisses.length})</span>
              </h3>
              {nearMisses.length === 0 ? (
                <p className="mt-3 text-xs text-ink-3">No stock was close to passing all checks.</p>
              ) : (
                <div className="mt-2 divide-y divide-line/70">
                  {nearMisses.slice(0, 5).map((item) => (
                    <button
                      key={`near-${item.signal_id}`}
                      type="button"
                      onClick={() => onSelect(item.symbol, item.exchange)}
                      className="grid w-full grid-cols-[auto_auto_1fr] items-center gap-3 py-2 text-left text-xs hover:bg-raised/40"
                    >
                      <span className="num font-semibold text-ink">{item.symbol}</span>
                      <span className="rounded bg-warn/15 px-1.5 py-0.5 text-[10px] font-semibold text-warn">
                        {item.decision_tier === "IDEA" ? "IDEA" : `WAIT · ${item.near_miss_score} passed`}
                      </span>
                      <span className="truncate text-ink-3" title={item.failed_gate || "No single blocking gate recorded"}>
                        {item.failed_gate || "No single blocking gate recorded"}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </details>
      )}

      {/* Saved screeners */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-line bg-panel px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-ink-3">Saved filters</span>
          {savedScreeners.length === 0 ? (
            <span className="text-[11px] text-ink-3">No saved filters yet.</span>
          ) : (
            savedScreeners.map((sv) => (
              <span
                key={sv.id}
                className="inline-flex items-center gap-1 rounded-md border border-line bg-raised/50 pl-2 text-[11px] text-ink-2"
              >
                <button
                  type="button"
                  onClick={() => onApplySavedScreener(sv)}
                  className="py-0.5 hover:text-accent"
                >
                  {sv.name}
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteSavedScreener(sv.id)}
                  title={`Delete ${sv.name}`}
                  aria-label={`Delete saved screener ${sv.name}`}
                  className="px-1.5 py-0.5 text-ink-3 hover:text-loss"
                >
                  ✕
                </button>
              </span>
            ))
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            value={screenerName}
            onChange={(e) => setScreenerName(e.target.value)}
            placeholder="Name this filter set"
            aria-label="Name of the screener to save"
            className="h-8 w-44 rounded-md border border-line bg-raised/60 px-2 text-xs text-ink placeholder:text-ink-3 focus:border-accent focus:outline-none"
          />
          <button
            type="button"
            disabled={!screenerName.trim()}
            onClick={() => {
              if (!screenerName.trim()) return;
              onSaveScreener(screenerName.trim());
              setScreenerName("");
            }}
            className="h-8 rounded-md border border-line bg-raised/60 px-2.5 text-xs text-ink-2 hover:text-ink disabled:opacity-40"
          >
            Save
          </button>
        </div>
      </div>

      {/* Results */}
      <div className="overflow-hidden rounded-xl border border-line bg-panel">
        {/* Desktop table */}
        <div className="hidden overflow-x-auto md:block">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 z-10 border-b border-line bg-panel text-[11px]">
              <tr>
                {sortable("ranking_score", "Rank", "w-14 text-right")}
                {sortable("symbol", "Stock")}
                {sortable("last_price", "Price", "text-right")}
                {sortable("change_pct", "Change", "text-right")}
                <th className="px-3 py-2 font-medium text-ink-3">Setup</th>
                <th className="hidden px-3 py-2 font-medium text-ink-3 xl:table-cell">Strategy</th>
                <th className="hidden px-3 py-2 text-right font-medium text-ink-3 lg:table-cell">
                  <button
                    type="button"
                    onClick={() => toggleSort("calibrated_ml_probability")}
                    title="How likely the AI model thinks this setup will work"
                    className="hover:text-ink"
                  >
                    AI chance{arrow("calibrated_ml_probability")}
                  </button>
                </th>
                {sortable("expected_return_pct", "Est. return", "text-right")}
                <th className="hidden px-3 py-2 text-right font-medium text-ink-3 lg:table-cell">
                  <button
                    type="button"
                    onClick={() => toggleSort("risk_reward_ratio")}
                    title="How much you can gain for every ₹1 you risk"
                    className="hover:text-ink"
                  >
                    Reward / risk{arrow("risk_reward_ratio")}
                  </button>
                </th>
                <th className="px-3 py-2 text-right font-medium text-ink-3">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line/70">
              {pagedItems.length === 0 ? (
                <tr>
                  <td colSpan={10} className="px-4 py-10 text-center text-xs text-ink-3">
                    {loading ? (
                      <span className="text-ink-2">Scanning the universe. This can take a minute.</span>
                    ) : (
                      <div className="space-y-1">
                        <p className="text-ink-2">No stock passes the current filters.</p>
                        <p>Clear a filter or widen the universe to see more results.</p>
                      </div>
                    )}
                  </td>
                </tr>
              ) : (
                pagedItems.map((item, idx) => {
                  const rank = (safePage - 1) * pageSize + idx + 1;
                  const isOpen = expandedSignalId === item.signal_id;
                  const active = item.symbol === selectedSymbol;
                  const tone = toneOf(item.change_pct);
                  return (
                    <Fragment key={item.signal_id}>
                      <tr
                        onClick={() => onSelect(item.symbol, item.exchange)}
                        className={`cursor-pointer transition-colors hover:bg-raised/50 ${
                          active ? "bg-accent/[0.06]" : ""
                        }`}
                      >
                        <td className="px-3 py-2.5 text-right">
                          <div className="num font-medium text-ink-2">{rank}</div>
                          <div className="num text-[10px] text-ink-3">{item.ranking_score.toFixed(0)}</div>
                        </td>
                        <td className="px-3 py-2.5">
                          <div className="num font-semibold text-ink">{item.symbol}</div>
                          <div className="max-w-[190px] truncate text-[11px] text-ink-3">
                            {item.name || item.exchange}
                          </div>
                        </td>
                        <td className="num px-3 py-2.5 text-right text-ink">{price(item.last_price)}</td>
                        <td className={`num px-3 py-2.5 text-right ${toneText[tone]}`}>
                          {signedPct(item.change_pct)}
                        </td>
                        <td className="px-3 py-2.5">
                          <span className={`rounded px-1.5 py-0.5 text-[11px] font-semibold ${decisionClass(item)}`}>
                            {item.decision_tier === "IDEA" ? "IDEA" : friendlyAction(item.action)}
                          </span>
                          <div className={`mt-0.5 max-w-[120px] truncate text-[10px] ${qualityClass(item.quality_level)}`}>
                            {item.quality_level}
                          </div>
                        </td>
                        <td className="hidden px-3 py-2.5 xl:table-cell">
                          <div className="max-w-[180px] truncate text-ink-2">{friendlyStrategy(item.strategy_name)}</div>
                          <div className="text-[10px] text-ink-3">
                            {styleLabel(item.horizon)} · {item.expected_holding_period}
                          </div>
                        </td>
                        <td className="hidden px-3 py-2.5 text-right lg:table-cell">
                          <div className="num text-ink-2">{prob(item.calibrated_ml_probability)}</div>
                          <div className="num text-[10px] text-ink-3">T1 {prob(item.prob_target1_before_sl)}</div>
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          <div
                            className={`num ${
                              item.expected_return_pct === null
                                ? "text-ink-3"
                                : item.expected_return_pct >= 0
                                  ? "text-gain"
                                  : "text-loss"
                            }`}
                          >
                            {signedPct(item.expected_return_pct)}
                          </div>
                          <div className={`num text-[10px] lg:hidden ${freshnessClass(item)}`}>
                            {freshness(item)}
                          </div>
                        </td>
                        <td className="hidden px-3 py-2.5 text-right lg:table-cell">
                          <div className="num text-accent">
                            {item.risk_reward_ratio !== null ? `1:${item.risk_reward_ratio.toFixed(1)}` : "—"}
                          </div>
                          <div className={`text-[10px] ${freshnessClass(item)}`}>{freshness(item)}</div>
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          <div className="flex justify-end gap-1">
                            {onSaveStock && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onSaveStock(item.symbol, item.exchange);
                                }}
                                title="Add to watchlist"
                                aria-label={`Add ${item.symbol} to watchlist`}
                                className="rounded border border-line px-1.5 py-0.5 text-[10px] text-ink-3 hover:border-gain/40 hover:text-gain"
                              >
                                Save
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setExpandedSignalId((prev) =>
                                  prev === item.signal_id ? null : item.signal_id
                                );
                              }}
                              aria-expanded={isOpen}
                              className="rounded border border-line px-1.5 py-0.5 text-[10px] text-ink-2 hover:text-accent"
                            >
                              {isOpen ? "Close" : "Why"}
                            </button>
                          </div>
                        </td>
                      </tr>
                      {isOpen && (
                        <tr className="bg-canvas/50">
                          <td colSpan={10} className="px-4 py-3">
                            <SignalDetail item={item} />
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Mobile cards */}
        <div className="divide-y divide-line/70 md:hidden">
          {pagedItems.length === 0 ? (
            <p className="px-4 py-10 text-center text-xs text-ink-3">
              {loading ? "Scanning the universe. This can take a minute." : "No stock passes the current filters."}
            </p>
          ) : (
            pagedItems.map((item) => (
              <div key={item.signal_id}>
                <Ribbon
                  item={item}
                  onSelect={() => onSelect(item.symbol, item.exchange)}
                  onSaveStock={onSaveStock ? () => onSaveStock(item.symbol, item.exchange) : undefined}
                />
                <div className="px-4 pb-2">
                  <button
                    type="button"
                    onClick={() =>
                      setExpandedSignalId((prev) => (prev === item.signal_id ? null : item.signal_id))
                    }
                    className="text-[11px] text-accent"
                  >
                    {expandedSignalId === item.signal_id ? "Hide details" : "Show details"}
                  </button>
                  {expandedSignalId === item.signal_id && (
                    <div className="mt-2">
                      <SignalDetail item={item} />
                    </div>
                  )}
                </div>
              </div>
            ))
          )}
        </div>

        {loading && pagedItems.length > 0 && <SkeletonRows count={2} />}

        {/* Pagination */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-4 py-2.5 text-[11px] text-ink-3">
          <div>
            Showing <span className="num text-ink-2">{pagedItems.length}</span> of{" "}
            <span className="num text-ink-2">{filteredAndSorted.length}</span>
            {screener && (
              <span className="hidden sm:inline">
                {" "}
                · {screener.universe.replace(/_/g, " ")} · {screener.timeframe}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              aria-label="Rows per page"
              className="h-7 rounded-md border border-line bg-raised/60 px-1.5 text-[11px] text-ink-2"
            >
              <option value={8}>8 / page</option>
              <option value={12}>12 / page</option>
              <option value={25}>25 / page</option>
            </select>
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="h-7 rounded-md border border-line bg-raised/60 px-2 text-ink-2 disabled:opacity-40"
            >
              Prev
            </button>
            <span className="num text-ink-2">
              {safePage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="h-7 rounded-md border border-line bg-raised/60 px-2 text-ink-2 disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </div>

      <section
        aria-label="How to read these signals"
        className="rounded-lg border border-line bg-panel px-4 py-3 text-xs leading-relaxed text-ink-2"
      >
        <span className="font-semibold text-ink">How to read this list</span>
        <ul className="mt-1.5 list-disc space-y-1 pl-4 text-ink-3">
          <li>Each row is a research idea, not a tip to buy or sell.</li>
          <li>
            <span className="text-ink-2">AI chance</span> is the model&apos;s rough odds that the setup works.
            <span className="text-ink-2"> Reward / risk</span> shows how much you can gain for each ₹1 you risk.
          </li>
          <li>
            Click <span className="text-ink-2">Why</span> to see the past sample size (n) and the likely
            range. A small or zero sample means the idea is not proven yet.
          </li>
          <li>
            Read the{" "}
            <a
              href="/docs/edge_validation_report.md"
              target="_blank"
              rel="noreferrer"
              className="text-accent underline hover:text-ink"
            >
              evidence summary
            </a>{" "}
            for the latest test results.
          </li>
        </ul>
      </section>
    </div>
  );
}
