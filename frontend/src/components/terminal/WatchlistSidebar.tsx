"use client";

import { useMemo, useState } from "react";
import { Search, X } from "lucide-react";
import type { InstrumentItem } from "@/types/market";
import { fmtPct, fmtPrice, toneOf, toneText } from "@/lib/format";

interface WatchlistSidebarProps {
  instruments: InstrumentItem[];
  selectedSymbol: string;
  onSelect: (symbol: string, exchange: string) => void;
}

const PAGE_SIZE = 100;

const FILTERS = [
  { id: "ALL", label: "All" },
  { id: "EQUITY", label: "Stocks" },
  { id: "INDEX", label: "Indices" },
  { id: "BSE", label: "BSE" },
] as const;

type FilterId = (typeof FILTERS)[number]["id"];

export function WatchlistSidebar({
  instruments,
  selectedSymbol,
  onSelect,
}: WatchlistSidebarProps) {
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<FilterId>("ALL");
  const [visibleLimit, setVisibleLimit] = useState(PAGE_SIZE);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const base = instruments.filter((item) => {
      if (tab === "EQUITY" && item.instrument_type !== "EQUITY") return false;
      if (tab === "INDEX" && item.instrument_type !== "INDEX") return false;
      if (tab === "BSE" && item.exchange !== "BSE") return false;
      if (!q) return true;
      return (
        item.symbol.toLowerCase().includes(q) ||
        item.name.toLowerCase().includes(q) ||
        (item.sector ?? "").toLowerCase().includes(q) ||
        (item.isin ?? "").toLowerCase().includes(q) ||
        (item.index_memberships ?? []).some((m) => m.toLowerCase().includes(q))
      );
    });
    if (!q) return base;
    // Rank exact symbol match first, then prefix matches, then substring matches
    return [...base].sort((a, b) => {
      const aSym = a.symbol.toLowerCase();
      const bSym = b.symbol.toLowerCase();
      const aScore = aSym === q ? 0 : aSym.startsWith(q) ? 1 : a.name.toLowerCase().startsWith(q) ? 2 : 3;
      const bScore = bSym === q ? 0 : bSym.startsWith(q) ? 1 : b.name.toLowerCase().startsWith(q) ? 2 : 3;
      return aScore - bScore;
    });
  }, [instruments, query, tab]);

  const cleanTickerCandidate = useMemo(() => {
    const raw = query.trim().toUpperCase().replace(/\.(NS|BO)$/i, "");
    return /^[A-Z0-9&-]{2,20}$/.test(raw) ? raw : null;
  }, [query]);

  const hasExactMatch = useMemo(() => {
    if (!cleanTickerCandidate) return false;
    return filtered.some((i) => i.symbol.toUpperCase() === cleanTickerCandidate);
  }, [filtered, cleanTickerCandidate]);

  const visibleItems = useMemo(() => filtered.slice(0, visibleLimit), [filtered, visibleLimit]);

  const directExchange = tab === "BSE" ? "BSE" : "NSE";

  return (
    <aside className="flex h-full min-h-0 flex-col rounded-xl border border-line bg-panel">
      <div className="space-y-2.5 border-b border-line p-3">
        <div className="flex items-baseline justify-between">
          <h2 className="text-sm font-semibold text-ink">Markets</h2>
          <span className="num text-xs text-ink-3">{filtered.length.toLocaleString("en-IN")}</span>
        </div>

        <div role="group" aria-label="Filter instruments" className="grid grid-cols-2 gap-1 rounded-lg bg-canvas p-1">
          {FILTERS.map((f) => (
            <button
              key={f.id}
              type="button"
              aria-pressed={tab === f.id}
              onClick={() => {
                setTab(f.id);
                setVisibleLimit(PAGE_SIZE);
              }}
              className={`rounded-md px-2 py-1 text-xs transition-colors ${
                tab === f.id ? "bg-raised font-medium text-ink" : "text-ink-3 hover:text-ink-2"
              }`}
            >
              {f.label}
            </button>
          ))}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-3" />
          <input
            type="text"
            value={query}
            aria-label="Search instruments"
            onChange={(e) => {
              setQuery(e.target.value);
              setVisibleLimit(PAGE_SIZE);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && cleanTickerCandidate) {
                const target = filtered[0];
                if (target && target.symbol.toUpperCase() === cleanTickerCandidate) {
                  onSelect(target.symbol, target.exchange);
                } else if (!hasExactMatch) {
                  onSelect(cleanTickerCandidate, directExchange);
                }
              }
            }}
            placeholder="Search symbol, company or ISIN"
            className="w-full rounded-lg border border-line bg-canvas py-1.5 pl-8 pr-8 text-[13px] text-ink placeholder:text-ink-3 outline-none transition-colors focus:border-accent/70"
          />
          {query && (
            <button
              type="button"
              aria-label="Clear search"
              onClick={() => setQuery("")}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-1 text-ink-3 hover:text-ink"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {cleanTickerCandidate && !hasExactMatch && (
          <button
            type="button"
            onClick={() => onSelect(cleanTickerCandidate, directExchange)}
            className="flex w-full items-center justify-between border-b border-line bg-accent/10 px-3 py-2.5 text-left text-[13px] text-accent transition-colors hover:bg-accent/15"
          >
            <span>
              Open <strong className="num">{cleanTickerCandidate}</strong> on {directExchange}
            </span>
            <span className="text-xs text-ink-3">Enter</span>
          </button>
        )}

        {visibleItems.length === 0 && !(cleanTickerCandidate && !hasExactMatch) && (
          <p className="px-4 py-10 text-center text-[13px] text-ink-3">
            No instruments match &ldquo;{query}&rdquo;. Try a symbol such as RELIANCE.
          </p>
        )}

        <ul className="divide-y divide-line/50">
          {visibleItems.map((item) => {
            const active = item.symbol === selectedSymbol;
            const tone = toneOf(item.change_pct);
            return (
              <li key={item.yahoo_symbol}>
                <button
                  type="button"
                  aria-current={active ? "true" : undefined}
                  onClick={() => onSelect(item.symbol, item.exchange)}
                  className={`relative flex w-full items-center justify-between gap-3 px-3 py-2 text-left transition-colors ${
                    active ? "bg-raised" : "hover:bg-raised/60"
                  }`}
                >
                  {active && <span className="absolute inset-y-1 left-0 w-[3px] rounded-r bg-accent" />}
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="num text-[13px] font-semibold text-ink">{item.symbol}</span>
                      <span className="text-[11px] text-ink-3">{item.exchange}</span>
                      {item.fno_ban_active && (
                        <span
                          title="In the F&O ban period"
                          className="rounded bg-loss/15 px-1 text-[11px] font-medium text-loss"
                        >
                          Ban
                        </span>
                      )}
                    </div>
                    <p className="truncate text-xs text-ink-3">{item.sector || item.name}</p>
                  </div>
                  <div className="shrink-0 text-right">
                    <div className="num text-[13px] text-ink">
                      {item.last_price !== null ? fmtPrice(item.last_price) : "—"}
                    </div>
                    {item.change_pct !== null && (
                      <div className={`num text-xs ${toneText[tone]}`}>{fmtPct(item.change_pct)}</div>
                    )}
                  </div>
                </button>
              </li>
            );
          })}
        </ul>

        {filtered.length > visibleLimit && (
          <button
            type="button"
            onClick={() => setVisibleLimit((prev) => prev + PAGE_SIZE)}
            className="w-full border-t border-line py-3 text-center text-xs font-medium text-accent transition-colors hover:bg-raised/60"
          >
            Show {Math.min(PAGE_SIZE, filtered.length - visibleLimit)} more
            <span className="text-ink-3"> ({filtered.length - visibleLimit} left)</span>
          </button>
        )}
      </div>
    </aside>
  );
}
