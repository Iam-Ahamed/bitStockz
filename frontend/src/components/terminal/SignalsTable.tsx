"use client";

import { useMemo, useState } from "react";
import type {
  SavedScreenerItem,
  ScreenerCategoryInfo,
  ScreenerFilterParams,
  ScreenerItem,
  ScreenerResponse,
  SignalAction,
} from "@/types/market";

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
  { id: "NIFTY50", label: "NIFTY 50 (Fast)" },
  { id: "NIFTY100", label: "NIFTY 100" },
  { id: "NIFTY200", label: "NIFTY 200" },
  { id: "NIFTY500", label: "NIFTY 500" },
  { id: "MIDCAP", label: "Midcap" },
  { id: "SMALLCAP", label: "Smallcap" },
  { id: "BSE", label: "Selected BSE" },
  { id: "ALL", label: "Top 1300 NSE + BSE" },
  { id: "CUSTOM", label: "Custom Watchlist" },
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

function qualityBadgeClass(qualityLevel: string): string {
  switch (qualityLevel) {
    case "High-quality setup":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "Moderate-quality setup":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "Watchlist candidate":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "Avoid / high risk":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    default:
      return "border-slate-700 bg-slate-800/80 text-slate-400";
  }
}

function actionBadgeClass(action: SignalAction): string {
  if (action === "BUY") return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
  if (action === "SELL") return "border-rose-500/40 bg-rose-500/15 text-rose-300";
  return "border-amber-500/40 bg-amber-500/15 text-amber-300";
}

function formatPrice(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return `₹${val.toFixed(2)}`;
}

function formatPct(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return `${(val * 100).toFixed(1)}%`;
}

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
  const [searchQuery, setSearchQuery] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("ranking_score");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(8);
  const [screenerName, setScreenerName] = useState("");

  const rawItems: ScreenerItem[] = screener?.items ?? [];
  const excluded = screener?.excluded_stocks ?? [];
  const categoryCounts = screener?.category_counts ?? {};
  const isCustomUniverse = filters.universe === "CUSTOM";

  const filteredAndSorted = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const searched = q
      ? rawItems.filter(
          (i) =>
            i.symbol.toLowerCase().includes(q) ||
            i.name.toLowerCase().includes(q) ||
            (i.sector || "").toLowerCase().includes(q) ||
            i.strategy_name.toLowerCase().includes(q)
        )
      : rawItems;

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
  }, [rawItems, searchQuery, sortKey, sortDir]);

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

  const sortArrow = (key: SortKey) => {
    if (sortKey !== key) return "";
    return sortDir === "desc" ? " ▼" : " ▲";
  };

  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0f1623]">
      {/* Header & Search & Saved Screeners */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              AI Stock Screener &amp; Ranked Signals
            </h3>
            {screener && (
              <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                {screener.eligible_count}/{screener.scanned_count} Eligible
              </span>
            )}
            {screener && screener.excluded_count > 0 && (
              <button
                type="button"
                onClick={() => setShowExcluded((prev) => !prev)}
                className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300 hover:bg-amber-500/20"
              >
                {screener.excluded_count} Excluded {showExcluded ? "▲" : "▼"}
              </button>
            )}
          </div>
          <p className="text-[11px] text-slate-500">
            Click any equity row to open its full Research Page, SMC/ICT Chart &amp; AI Analysis.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value);
              setPage(1);
            }}
            placeholder="Search stock, strategy, sector..."
            className="w-48 rounded border border-slate-700 bg-[#0b0f17] px-2.5 py-1 text-xs text-slate-200 placeholder:text-slate-600 focus:border-sky-500 focus:outline-none"
          />
          {loading && (
            <span className="font-mono text-[11px] text-sky-400">
              Scanning {filters.universe || "ALL"}...
            </span>
          )}
          <button
            type="button"
            onClick={onResetFilters}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-slate-500 hover:text-white"
          >
            Reset Filters
          </button>
        </div>
      </div>

      {/* Scan completeness: how many stocks were analysed, and whether the result was validated */}
      {screener && !loading && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-emerald-500/25 bg-emerald-500/[0.07] px-4 py-2">
          <div className="text-[11px] text-slate-200">
            <span className="font-semibold text-emerald-300">Scan complete:</span> analysed{" "}
            <span className="font-mono text-slate-100">
              {screener.scanned_count.toLocaleString("en-IN")}
            </span>{" "}
            stocks ·{" "}
            <span className="font-mono text-slate-100">
              {screener.eligible_count.toLocaleString("en-IN")}
            </span>{" "}
            eligible
            {screener.validation && (
              <span
                className={
                  screener.validation.checks_failed === 0 ? "text-emerald-300" : "text-amber-300"
                }
              >
                {" "}
                · Data validated: {screener.validation.checks_passed}/
                {screener.validation.checks_run} checks passed
                {screener.validation.checks_failed > 0
                  ? ` (${screener.validation.checks_failed} failed)`
                  : ""}
              </span>
            )}
            {screener.validation && screener.validation.issues.length > 0 && (
              <div className="mt-1 text-[10px] text-amber-300">
                {screener.validation.issues.slice(0, 3).map((issue) => (
                  <div key={`${issue.symbol}-${issue.check}`}>
                    {issue.symbol} {issue.check}: {issue.detail}
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onRefreshFeed?.()}
              disabled={!onRefreshFeed}
              className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              Refresh feed
            </button>
            <button
              type="button"
              onClick={() => {
                onFilterChange({ universe: "ALL" });
                setPage(1);
              }}
              disabled={filters.universe === "ALL"}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
            >
              Open 1,300 NIFTY feed
            </button>
          </div>
        </div>
      )}

      {/* Saved Screeners Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 bg-[#0b1019]/50 px-4 py-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Saved Screeners:
          </span>
          {savedScreeners.length === 0 ? (
            <span className="text-[11px] text-slate-500">None saved yet</span>
          ) : (
            savedScreeners.map((sv) => (
              <span
                key={sv.id}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-200"
              >
                <button
                  type="button"
                  onClick={() => onApplySavedScreener(sv)}
                  className="hover:text-sky-300"
                >
                  {sv.name}
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteSavedScreener(sv.id)}
                  title="Delete saved screener"
                  className="ml-1 text-slate-500 hover:text-rose-400"
                >
                  ×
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
            placeholder="Name current filter setup..."
            className="w-44 rounded border border-slate-700 bg-[#0f1623] px-2 py-1 text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-sky-500 focus:outline-none"
          />
          <button
            type="button"
            disabled={!screenerName.trim()}
            onClick={() => {
              if (!screenerName.trim()) return;
              onSaveScreener(screenerName.trim());
              setScreenerName("");
            }}
            className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
          >
            Save Screener
          </button>
        </div>
      </div>

      {/* Excluded Stocks Audit Drawer */}
      {showExcluded && excluded.length > 0 && (
        <div className="border-b border-slate-800/80 bg-[#0b1019] px-4 py-2.5">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300">
            Hard-Filtered / Excluded Equities ({excluded.length})
          </div>
          <div className="flex flex-wrap gap-1.5">
            {excluded.map((ex) => (
              <span
                key={`${ex.exchange}-${ex.symbol}`}
                className="rounded border border-slate-800 bg-slate-900/90 px-2 py-0.5 font-mono text-[10px] text-slate-400"
              >
                <span className="text-slate-200">{ex.symbol}</span> ({ex.exchange}): {ex.reason}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Multi-Criteria Filter Bar */}
      <div className="grid grid-cols-2 gap-2 border-b border-slate-800/80 bg-[#0b1019]/70 px-4 py-2.5 sm:grid-cols-4 lg:grid-cols-8">
        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Universe
          <select
            value={filters.universe || "ALL"}
            onChange={(e) => {
              onFilterChange({ universe: e.target.value });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            {UNIVERSES.map((u) => (
              <option key={u.id} value={u.id}>
                {u.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Signal
          <select
            value={filters.action || ""}
            onChange={(e) => {
              onFilterChange({ action: (e.target.value || "") as SignalAction | "" });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">All Actions</option>
            <option value="BUY">BUY</option>
            <option value="SELL">SELL</option>
            <option value="WAIT">WAIT</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Market Cap
          <select
            value={filters.market_cap || ""}
            onChange={(e) => {
              onFilterChange({ market_cap: e.target.value });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">All Caps</option>
            <option value="LARGE_CAP">Large Cap</option>
            <option value="MID_CAP">Mid Cap</option>
            <option value="SMALL_CAP">Small Cap</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Sector
          <select
            value={filters.sector || ""}
            onChange={(e) => {
              onFilterChange({ sector: e.target.value });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">All Sectors</option>
            {SECTORS.map((sec) => (
              <option key={sec} value={sec}>
                {sec}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Market Regime
          <select
            value={filters.regime || ""}
            onChange={(e) => {
              onFilterChange({ regime: e.target.value });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">All Regimes</option>
            {REGIMES.map((reg) => (
              <option key={reg} value={reg}>
                {reg}
              </option>
            ))}
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Min R:R
          <select
            value={filters.min_rr !== undefined ? String(filters.min_rr) : ""}
            onChange={(e) => {
              onFilterChange({
                min_rr: e.target.value ? Number(e.target.value) : undefined,
              });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">Any R:R</option>
            <option value="1.5">≥ 1.5x</option>
            <option value="2">≥ 2.0x</option>
            <option value="2.5">≥ 2.5x</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Min Exp Ret %
          <select
            value={
              filters.min_expected_return !== undefined
                ? String(filters.min_expected_return)
                : ""
            }
            onChange={(e) => {
              onFilterChange({
                min_expected_return: e.target.value ? Number(e.target.value) : undefined,
              });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">Any %</option>
            <option value="1.5">≥ 1.5%</option>
            <option value="2">≥ 2.0%</option>
            <option value="3">≥ 3.0%</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Min Rel Vol
          <select
            value={
              filters.min_rel_volume !== undefined ? String(filters.min_rel_volume) : ""
            }
            onChange={(e) => {
              onFilterChange({
                min_rel_volume: e.target.value ? Number(e.target.value) : undefined,
              });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">Any Vol</option>
            <option value="1.2">≥ 1.2x</option>
            <option value="1.5">≥ 1.5x</option>
            <option value="2">≥ 2.0x</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Min Reliability
          <select
            value={filters.min_reliability !== undefined ? String(filters.min_reliability) : ""}
            onChange={(e) => {
              onFilterChange({
                min_reliability: e.target.value ? Number(e.target.value) : undefined,
              });
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 text-[11px] text-slate-200 focus:border-sky-500 focus:outline-none"
          >
            <option value="">Any Rel</option>
            <option value="40">≥ 40</option>
            <option value="55">≥ 55</option>
            <option value="70">≥ 70</option>
          </select>
        </label>

        <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
          Strategy Filter
          <input
            type="text"
            value={filters.strategy || ""}
            onChange={(e) => {
              onFilterChange({ strategy: e.target.value });
              setPage(1);
            }}
            placeholder="e.g. ST_EMA20"
            className="w-28 rounded border border-slate-700 bg-[#0f1623] px-1.5 py-1 font-mono text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-sky-500 focus:outline-none"
          />
        </label>
      </div>

      {/* Custom Watchlist Input */}
      {isCustomUniverse && (
        <div className="flex flex-wrap items-center gap-2 border-b border-slate-800/80 bg-[#0b1019] px-4 py-2">
          <span className="text-[11px] font-medium text-slate-300">
            Custom Watchlist Symbols:
          </span>
          <input
            type="text"
            value={customSymbolsText}
            onChange={(e) => onCustomSymbolsChange(e.target.value)}
            placeholder="RELIANCE, TCS, INFY, HDFCBANK, CDSL"
            className="min-w-[260px] flex-1 rounded border border-slate-700 bg-[#0f1623] px-2.5 py-1 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={onRunCustomScan}
            className="rounded bg-sky-600 px-3 py-1 text-xs font-medium text-white hover:bg-sky-500"
          >
            Scan Watchlist
          </button>
        </div>
      )}

      {/* 16 Intelligent Screener Categories */}
      <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800/80 px-4 py-2">
        <button
          type="button"
          onClick={() => {
            onFilterChange({ category: "" });
            setPage(1);
          }}
          className={`rounded-full border px-2.5 py-0.5 text-[10px] font-medium transition-colors ${
            !filters.category
              ? "border-sky-500/60 bg-sky-500/20 text-sky-200"
              : "border-slate-700/80 bg-slate-900/70 text-slate-400 hover:text-slate-200"
          }`}
        >
          All Categories ({screener?.eligible_count ?? rawItems.length})
        </button>
        {categories.map((cat) => {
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
              className={`rounded-full border px-2.5 py-0.5 text-[10px] font-medium transition-colors ${
                active
                  ? "border-sky-500/60 bg-sky-500/20 text-sky-200"
                  : count > 0
                    ? "border-slate-700 bg-slate-900/80 text-slate-300 hover:border-slate-500"
                    : "border-slate-800/80 bg-slate-950/60 text-slate-500 hover:text-slate-300"
              }`}
            >
              {cat.label} ({count})
            </button>
          );
        })}
      </div>

      {/* Main 14-Column Screener Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-[#0b0f17] text-[10px] uppercase tracking-wider text-slate-400">
            <tr>
              <th className="cursor-pointer px-3 py-2.5 hover:text-slate-200" onClick={() => toggleSort("ranking_score")}>
                Rank{sortArrow("ranking_score")}
              </th>
              <th className="cursor-pointer px-3 py-2.5 hover:text-slate-200" onClick={() => toggleSort("symbol")}>
                Stock{sortArrow("symbol")}
              </th>
              <th className="cursor-pointer px-2.5 py-2.5 text-right hover:text-slate-200" onClick={() => toggleSort("last_price")}>
                Price{sortArrow("last_price")}
              </th>
              <th className="cursor-pointer px-2.5 py-2.5 text-right hover:text-slate-200" onClick={() => toggleSort("change_pct")}>
                Chg %{sortArrow("change_pct")}
              </th>
              <th className="px-2.5 py-2.5 text-center">Direction</th>
              <th className="px-2.5 py-2.5">Style</th>
              <th className="px-2.5 py-2.5">Strategy</th>
              <th className="cursor-pointer px-2.5 py-2.5 text-right hover:text-slate-200" onClick={() => toggleSort("calibrated_ml_probability")}>
                AI Prob{sortArrow("calibrated_ml_probability")}
              </th>
              <th className="cursor-pointer px-2.5 py-2.5 text-right hover:text-slate-200" onClick={() => toggleSort("expected_return_pct")}>
                Exp Ret{sortArrow("expected_return_pct")}
              </th>
              <th className="px-2.5 py-2.5 text-right">Stop Loss</th>
              <th className="px-2.5 py-2.5 text-right">Target</th>
              <th className="cursor-pointer px-2.5 py-2.5 text-right hover:text-slate-200" onClick={() => toggleSort("risk_reward_ratio")}>
                R:R{sortArrow("risk_reward_ratio")}
              </th>
              <th className="cursor-pointer px-2.5 py-2.5 hover:text-slate-200" onClick={() => toggleSort("sector")}>
                Sector{sortArrow("sector")}
              </th>
              <th className="px-3 py-2.5 text-right">Updated</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
            {pagedItems.length === 0 ? (
              <tr>
                <td
                  colSpan={14}
                  className="px-4 py-8 text-center font-sans text-xs text-slate-400"
                >
                  {loading
                    ? "Running multi-engine screener across eligible Indian equities..."
                    : "WAIT / Capital Preservation: No equities currently satisfy the active filters and minimum setup quality thresholds."}
                </td>
              </tr>
            ) : (
              pagedItems.map((item, idx) => {
                const rankNumber = (safePage - 1) * pageSize + idx + 1;
                const active = item.symbol === selectedSymbol;
                const up = item.change_pct >= 0;
                const isExpanded = expandedSignalId === item.signal_id;

                return (
                  <ScreenerRow
                    key={item.signal_id}
                    rankNumber={rankNumber}
                    item={item}
                    active={active}
                    up={up}
                    isExpanded={isExpanded}
                    onSelect={() => onSelect(item.symbol, item.exchange)}
                    onSaveStock={onSaveStock ? () => onSaveStock(item.symbol, item.exchange) : undefined}
                    onToggleExpand={() =>
                      setExpandedSignalId((prev) =>
                        prev === item.signal_id ? null : item.signal_id
                      )
                    }
                  />
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 px-4 py-2 text-[11px] text-slate-400">
        <div>
          Showing <span className="font-mono text-slate-200">{pagedItems.length}</span> of{" "}
          <span className="font-mono text-slate-200">{filteredAndSorted.length}</span> equities
        </div>
        <div className="flex items-center gap-2">
          <select
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(1);
            }}
            className="rounded border border-slate-700 bg-[#0b0f17] px-1.5 py-0.5 text-[11px] text-slate-200"
          >
            <option value={8}>8 / page</option>
            <option value={12}>12 / page</option>
            <option value={25}>25 / page</option>
          </select>
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-300 disabled:opacity-40"
          >
            Prev
          </button>
          <span className="font-mono text-slate-300">
            {safePage} / {totalPages}
          </span>
          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-slate-300 disabled:opacity-40"
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}

interface ScreenerRowProps {
  rankNumber: number;
  item: ScreenerItem;
  active: boolean;
  up: boolean;
  isExpanded: boolean;
  onSelect: () => void;
  onSaveStock?: () => void;
  onToggleExpand: () => void;
}

function ScreenerRow({
  rankNumber,
  item,
  active,
  up,
  isExpanded,
  onSelect,
  onSaveStock,
  onToggleExpand,
}: ScreenerRowProps) {
  const blockReasons = item.reasons_block ?? [];
  const failedGates = (item.entry_quality_gates ?? []).filter((gate) => gate.passed === false);

  return (
    <>
      <tr
        onClick={onSelect}
        className={`cursor-pointer transition-colors hover:bg-slate-800/40 ${
          active ? "bg-sky-950/30" : ""
        }`}
      >
        <td className="px-3 py-2.5">
          <div className="font-semibold text-sky-300">#{rankNumber}</div>
          <div className="text-[10px] text-slate-400">{item.ranking_score.toFixed(1)}/100</div>
        </td>

        <td className="px-3 py-2.5">
          <div className="flex items-center gap-1.5">
            <span className="font-sans font-semibold text-slate-100">{item.symbol}</span>
            <span className="rounded bg-slate-800 px-1 py-0.5 text-[9px] text-slate-400">
              {item.exchange}
            </span>
          </div>
          <div className="max-w-[160px] truncate font-sans text-[10px] text-slate-500">
            {item.name}
          </div>
        </td>

        <td className="px-2.5 py-2.5 text-right text-slate-200">{formatPrice(item.last_price)}</td>

        <td className={`px-2.5 py-2.5 text-right ${up ? "text-emerald-400" : "text-rose-400"}`}>
          {up ? "+" : ""}
          {item.change_pct.toFixed(2)}%
        </td>

        <td className="px-2.5 py-2.5 text-center">
          <div className="flex flex-col items-center gap-0.5">
            <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${actionBadgeClass(item.action)}`}>
              {item.action}
            </span>
            <span className={`rounded border px-1 py-0.5 font-sans text-[9px] ${qualityBadgeClass(item.quality_level)}`}>
              {item.quality_level}
            </span>
          </div>
        </td>

        <td className="px-2.5 py-2.5 font-sans text-[11px] text-slate-300">
          <div>{item.horizon.replace("_", "-").toUpperCase()}</div>
          <div className="text-[10px] text-slate-500">{item.expected_holding_period}</div>
        </td>

        <td className="px-2.5 py-2.5 font-sans text-[11px] text-slate-200">
          <div className="max-w-[160px] truncate">{item.strategy_name}</div>
          <div className="text-[10px] text-slate-500">{item.regime}</div>
        </td>

        <td className="px-2.5 py-2.5 text-right">
          <div className="text-slate-200">{formatPct(item.calibrated_ml_probability)}</div>
          <div className="text-[10px] text-slate-500">T1: {formatPct(item.prob_target1_before_sl)}</div>
        </td>

        <td className="px-2.5 py-2.5 text-right text-emerald-400">
          {item.expected_return_pct !== null ? `+${item.expected_return_pct.toFixed(2)}%` : "--"}
        </td>

        <td className="px-2.5 py-2.5 text-right text-rose-400">{formatPrice(item.stop_loss)}</td>

        <td className="px-2.5 py-2.5 text-right text-emerald-400">{formatPrice(item.target_1)}</td>

        <td className="px-2.5 py-2.5 text-right text-sky-300">
          {item.risk_reward_ratio !== null ? `1:${item.risk_reward_ratio.toFixed(2)}` : "--"}
        </td>

        <td className="px-2.5 py-2.5 font-sans text-[11px] text-slate-300">
          <div>{item.sector || "Equity"}</div>
          <div className="text-[10px] text-slate-500">{item.market_cap_tier.replace("_", " ")}</div>
        </td>

        <td className="px-3 py-2.5 text-right">
          <div className="text-[10px] text-slate-400">
            {new Date(item.last_data_update).toLocaleTimeString()}
          </div>
          <div className="mt-1 flex justify-end gap-1">
            {onSaveStock && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onSaveStock();
                }}
                className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-sans text-[9px] text-slate-300 hover:border-emerald-500/50 hover:text-emerald-300"
              >
                +WL
              </button>
            )}
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onToggleExpand();
              }}
              className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 font-sans text-[9px] text-sky-300 hover:border-sky-500/60"
            >
              {isExpanded ? "▲" : "Why ▼"}
            </button>
          </div>
        </td>
      </tr>

      {isExpanded && (
        <tr className="bg-[#0b1019]/95 font-sans">
          <td colSpan={14} className="px-4 py-3">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded border border-slate-800 bg-[#0f1623] p-3">
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-sky-300">
                  Why Is This Stock Selected?
                </div>
                <ul className="space-y-1 text-[11px] text-slate-300">
                  {item.why_selected.map((reason, idx) => (
                    <li key={idx} className="flex gap-1.5">
                      <span className="text-sky-400">•</span>
                      <span>{reason}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="rounded border border-slate-800 bg-[#0f1623] p-3 font-mono text-[11px]">
                <div className="mb-1.5 font-sans text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                  Execution Zones &amp; Targets
                </div>
                <div className="grid grid-cols-2 gap-y-1 text-slate-300">
                  <span className="text-slate-500">Entry Zone:</span>
                  <span className="text-right">
                    {item.entry_zone.length === 2
                      ? `${formatPrice(item.entry_zone[0])} – ${formatPrice(item.entry_zone[1])}`
                      : formatPrice(item.entry_price)}
                  </span>
                  <span className="text-slate-500">Stop Loss:</span>
                  <span className="text-right text-rose-400">{formatPrice(item.stop_loss)}</span>
                  <span className="text-slate-500">Targets 1 / 2 / 3:</span>
                  <span className="text-right text-emerald-400">
                    {formatPrice(item.target_1)} / {formatPrice(item.target_2)} / {formatPrice(item.target_3)}
                  </span>
                  <span className="text-slate-500">Sector / RS:</span>
                  <span className="text-right">
                    {item.sector_strength_pct >= 0 ? "+" : ""}
                    {item.sector_strength_pct.toFixed(2)}% / {item.relative_strength_pct >= 0 ? "+" : ""}
                    {item.relative_strength_pct.toFixed(2)}%
                  </span>
                  <span className="text-slate-500">Avg Turnover:</span>
                  <span className="text-right">₹{item.avg_daily_turnover_cr.toFixed(1)} Cr</span>
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-[#0f1623] p-3 text-[11px]">
                <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                  Validation &amp; Lifecycle
                </div>
                <div className="space-y-1 text-slate-300">
                  <div>
                    <span className="text-slate-500">MTF Alignment:</span>{" "}
                    <span className="font-mono text-[10px]">{item.mtf_alignment_summary}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Model Agreement / Uncertainty:</span>{" "}
                    <span className="font-mono">
                      {formatPct(item.model_agreement)} / {formatPct(item.prediction_uncertainty)}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Signal ID:</span>{" "}
                    <span className="font-mono text-[10px] text-slate-400">{item.signal_id}</span>{" "}
                    <span className="rounded bg-slate-800 px-1 py-0.5 font-mono text-[9px] text-sky-300">
                      {item.signal_status}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500">Invalidation:</span>{" "}
                    <span className="text-rose-300">{item.invalidation_condition}</span>
                  </div>
                </div>
              </div>
            </div>

            {item.action === "WAIT" && (
              <div className="mt-3 rounded border border-amber-500/30 bg-amber-500/[0.06] p-3">
                <div className="mb-1.5 flex items-center justify-between">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                    Why WAIT — what blocked this signal
                  </div>
                  <span className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] text-amber-300">
                    {item.lifecycle_state ?? "WAIT"}
                  </span>
                </div>
                {blockReasons.length > 0 ? (
                  <ul className="space-y-1 text-[11px] text-slate-300">
                    {blockReasons.map((reason, idx) => (
                      <li key={idx} className="flex gap-1.5">
                        <span className="text-amber-400">•</span>
                        <span>{reason}</span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <div className="text-[11px] text-slate-500">
                    No block reason was recorded for this row.
                  </div>
                )}
                {failedGates.length > 0 && (
                  <div className="mt-2 border-t border-amber-500/20 pt-2">
                    <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-amber-300/90">
                      Failed entry-quality gates
                    </div>
                    <ul className="space-y-1 text-[11px] text-slate-300">
                      {failedGates.map((gate, idx) => (
                        <li key={idx}>
                          <span className="font-mono text-[10px] text-amber-200">
                            {gate.gate ?? "GATE"}
                          </span>{" "}
                          — {gate.reason ?? "No detail recorded."}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </td>
        </tr>
      )}
    </>
  );
}
