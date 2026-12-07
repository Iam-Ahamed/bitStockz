"use client";

import { useMemo, useState } from "react";
import { Search } from "lucide-react";
import type { InstrumentItem } from "@/types/market";

interface WatchlistSidebarProps {
  instruments: InstrumentItem[];
  selectedSymbol: string;
  onSelect: (symbol: string, exchange: string) => void;
}

export function WatchlistSidebar({
  instruments,
  selectedSymbol,
  onSelect,
}: WatchlistSidebarProps) {
  const [query, setQuery] = useState("");
  const [tab, setTab] = useState<"ALL" | "EQUITY" | "INDEX" | "BSE">("ALL");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return instruments.filter((item) => {
      if (tab === "EQUITY" && item.instrument_type !== "EQUITY") return false;
      if (tab === "INDEX" && item.instrument_type !== "INDEX") return false;
      if (tab === "BSE" && item.exchange !== "BSE") return false;
      if (!q) return true;
      return (
        item.symbol.toLowerCase().includes(q) ||
        item.name.toLowerCase().includes(q) ||
        (item.sector ?? "").toLowerCase().includes(q) ||
        (item.index_memberships ?? []).some((m) => m.toLowerCase().includes(q))
      );
    });
  }, [instruments, query, tab]);

  return (
    <aside className="flex h-full flex-col rounded-lg border border-slate-800/90 bg-[#0f1623]">
      <div className="border-b border-slate-800/80 p-3">
        <div className="mb-2 flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Indian Universe
          </h2>
          <span className="font-mono text-[11px] text-slate-500">
            {filtered.length}
          </span>
        </div>

        <div className="mb-2 grid grid-cols-4 gap-1 rounded bg-[#0b0f17] p-0.5 text-[10px]">
          {(["ALL", "EQUITY", "INDEX", "BSE"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={`rounded py-1 font-mono font-medium transition ${
                tab === t ? "bg-sky-500/20 text-sky-300" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {t}
            </button>
          ))}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Symbol, sector, NIFTY500..."
            className="w-full rounded border border-slate-800 bg-[#0b0f17] py-1.5 pl-8 pr-2.5 text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-sky-500/60"
          />
        </div>
      </div>

      <div className="flex-1 divide-y divide-slate-800/50 overflow-y-auto">
        {filtered.map((item) => {
          const active = item.symbol === selectedSymbol;
          const up = (item.change_pct ?? 0) >= 0;
          return (
            <button
              key={item.yahoo_symbol}
              onClick={() => onSelect(item.symbol, item.exchange)}
              className={`flex w-full items-center justify-between px-3 py-2 text-left transition ${
                active
                  ? "border-l-2 border-l-sky-400 bg-sky-500/10"
                  : "hover:bg-[#141d2e]"
              }`}
            >
              <div className="min-w-0 pr-2">
                <div className="flex items-center gap-1.5">
                  <span className="font-mono text-xs font-semibold text-slate-100">
                    {item.symbol}
                  </span>
                  <span className="rounded bg-slate-800/90 px-1 py-0.5 text-[9px] font-medium text-slate-400">
                    {item.exchange}
                  </span>
                  {item.fno_ban_active && (
                    <span className="rounded bg-red-500/20 px-1 py-0.5 text-[9px] text-red-400">
                      BAN
                    </span>
                  )}
                </div>
                <p className="truncate text-[10px] text-slate-500">
                  {item.sector || item.instrument_type}
                </p>
              </div>
              <div className="text-right font-mono tabular-nums">
                <div className="text-xs font-medium text-slate-200">
                  {item.last_price !== null
                    ? `₹${item.last_price.toLocaleString("en-IN", { minimumFractionDigits: 2 })}`
                    : "—"}
                </div>
                {item.change_pct !== null && (
                  <div
                    className={`text-[10px] ${
                      up ? "text-emerald-400" : "text-red-400"
                    }`}
                  >
                    {up ? "+" : ""}
                    {item.change_pct.toFixed(2)}%
                  </div>
                )}
              </div>
            </button>
          );
        })}
      </div>
    </aside>
  );
}
