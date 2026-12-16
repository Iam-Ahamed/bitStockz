"use client";

import { useEffect, useState } from "react";
import { quantApi } from "@/lib/api";
import type {
  IndiaDatasetStatus,
  ProviderCapability,
  SectorPerformanceItem,
} from "@/types/market";
import { fmtPct, humanize, toneOf, toneText } from "@/lib/format";

interface IndiaMarketPanelProps {
  sectors: SectorPerformanceItem[];
  providers: ProviderCapability[];
  datasets: IndiaDatasetStatus[];
}

/** Heat-map tint: stronger move, stronger colour. Capped so text stays readable. */
function heat(change: number | null): string {
  if (change === null) return "rgb(26 32 39)";
  const strength = Math.min(1, Math.abs(change) / 3);
  const alpha = 0.08 + strength * 0.32;
  return change >= 0 ? `rgb(70 211 154 / ${alpha})` : `rgb(247 125 118 / ${alpha})`;
}

function compactIndex(value: number | null): string {
  if (value === null) return "—";
  if (Math.abs(value) >= 1000) {
    return value.toLocaleString("en-IN", { maximumFractionDigits: 0 });
  }
  return value.toLocaleString("en-IN", { maximumFractionDigits: 2 });
}

const DATASET_STATUS: Record<string, { label: string; dot: string }> = {
  AVAILABLE_LIVE: { label: "Live", dot: "bg-gain" },
  AVAILABLE_DELAYED: { label: "Delayed", dot: "bg-warn" },
  AVAILABLE_EOD: { label: "End of day", dot: "bg-accent" },
};

const INITIAL_DATASETS = 6;

export function IndiaMarketPanel({ sectors, providers, datasets }: IndiaMarketPanelProps) {
  const [showAllDatasets, setShowAllDatasets] = useState(false);
  const [breadth, setBreadth] = useState<{
    universe_count: number;
    pct_above_sma20: number;
    pct_above_sma50: number;
    pct_above_sma200: number;
    up_4pct_count: number;
    down_4pct_count: number;
    up_down_4pct_ratio: number;
  } | null>(null);
  const [sectorRankings, setSectorRankings] = useState<
    Array<{
      rank: number;
      sector: string;
      stock_count: number;
      avg_return_20d_pct: number;
      rs_vs_benchmark_20d_pct: number;
      pct_above_sma50: number;
    }>
  >([]);
  const visibleDatasets = showAllDatasets ? datasets : datasets.slice(0, INITIAL_DATASETS);

  useEffect(() => {
    let active = true;
    Promise.allSettled([
      quantApi.getMarketBreadth("NIFTY50"),
      quantApi.getSectorRankings("NIFTY100"),
    ]).then(([bRes, sRes]) => {
      if (!active) return;
      if (bRes.status === "fulfilled") setBreadth(bRes.value);
      if (sRes.status === "fulfilled") setSectorRankings(sRes.value.rankings || []);
    });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Sector heat map */}
        <section className="rounded-xl border border-line bg-panel p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-ink">NSE sector indices</h3>
            <span className="text-xs text-ink-3">Change today</span>
          </div>
          {sectors.length === 0 ? (
            <p className="py-6 text-center text-[13px] text-ink-3">Sector data is unavailable.</p>
          ) : (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {sectors.map((s) => (
                <div
                  key={s.symbol}
                  className="min-w-0 rounded-lg px-2.5 py-2"
                  style={{ backgroundColor: heat(s.change_pct) }}
                >
                  <div className="truncate text-[11px] text-ink-2">{s.sector}</div>
                  <div className="num mt-0.5 truncate text-xs font-medium text-ink">
                    {compactIndex(s.last_price)}
                  </div>
                  <div className={`num text-[11px] ${toneText[toneOf(s.change_pct)]}`}>
                    {s.change_pct !== null ? fmtPct(s.change_pct) : "No data"}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Providers */}
        <section className="rounded-xl border border-line bg-panel p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-ink">Market data providers</h3>
            <span className="text-xs text-ink-3">What each source supports</span>
          </div>
          <ul className="space-y-2">
            {providers.map((p) => (
              <li
                key={p.provider_name}
                className="flex items-center justify-between gap-3 rounded-lg bg-raised/60 px-3 py-2"
              >
                <div className="min-w-0">
                  <div className="text-[13px] font-medium text-ink">{p.display_name}</div>
                  <div className="num mt-0.5 truncate text-[11px] text-ink-3">
                    {p.supported_timeframes.join(", ")} · {p.market_depth_levels}-level depth ·{" "}
                    {p.rate_limit_per_sec}/s
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded px-2 py-0.5 text-[11px] font-medium ${
                    p.configured ? "bg-gain/15 text-gain" : "bg-raised text-ink-3"
                  }`}
                >
                  {p.configured ? humanize(p.freshness_class) : "Not set up"}
                </span>
              </li>
            ))}
          </ul>
        </section>
      </div>

      {/* India-specific datasets */}
      <section className="rounded-xl border border-line bg-panel">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-line px-4 py-3">
          <h3 className="text-sm font-semibold text-ink">
            India-specific datasets{" "}
            <span className="text-xs font-normal text-ink-3">({datasets.length})</span>
          </h3>
          <span className="text-xs text-ink-3">Each dataset shows its real source. Nothing is estimated.</span>
        </div>
        <div className="grid grid-cols-1 gap-px bg-line md:grid-cols-2 xl:grid-cols-3">
          {visibleDatasets.map((d) => {
            const status = DATASET_STATUS[d.availability_status] ?? {
              label: humanize(d.availability_status),
              dot: "bg-ink-3",
            };
            return (
              <div key={d.dataset_key} className="bg-panel p-3.5">
                <div className="flex items-start justify-between gap-3">
                  <span className="text-[13px] font-medium text-ink">{d.title}</span>
                  <span className="flex shrink-0 items-center gap-1.5 text-xs text-ink-2">
                    <span className={`h-1.5 w-1.5 rounded-full ${status.dot}`} />
                    {status.label}
                  </span>
                </div>
                <p className="mt-1 text-xs text-ink-2">
                  {d.source} · {d.update_frequency}
                </p>
                <p className="mt-1.5 line-clamp-3 text-xs leading-snug text-ink-3" title={d.notes}>
                  {d.notes}
                </p>
              </div>
            );
          })}
        </div>
        {datasets.length > INITIAL_DATASETS && (
          <div className="border-t border-line px-4 py-2.5 text-center">
            <button
              type="button"
              onClick={() => setShowAllDatasets((v) => !v)}
              className="text-xs font-medium text-accent hover:underline"
            >
              {showAllDatasets
                ? "Show fewer datasets"
                : `Show all ${datasets.length} datasets`}
            </button>
          </div>
        )}
      </section>

      {/* StockBee Market Breadth & Sector Group Rankings */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-line bg-panel p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-ink">Universe market breadth (NIFTY 50)</h3>
            <span className="text-xs text-ink-3">StockBee-style</span>
          </div>
          {!breadth ? (
            <p className="py-4 text-center text-[13px] text-ink-3">Loading breadth metrics…</p>
          ) : (
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">&gt; 20 SMA</div>
                <div className="num text-sm font-semibold text-ink">{breadth.pct_above_sma20.toFixed(1)}%</div>
              </div>
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">&gt; 50 SMA</div>
                <div className="num text-sm font-semibold text-ink">{breadth.pct_above_sma50.toFixed(1)}%</div>
              </div>
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">&gt; 200 SMA</div>
                <div className="num text-sm font-semibold text-ink">{breadth.pct_above_sma200.toFixed(1)}%</div>
              </div>
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">4%+ gainers</div>
                <div className="num text-sm font-semibold text-gain">{breadth.up_4pct_count}</div>
              </div>
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">4%+ decliners</div>
                <div className="num text-sm font-semibold text-loss">{breadth.down_4pct_count}</div>
              </div>
              <div className="rounded-lg border border-line bg-raised/40 px-3 py-2">
                <div className="text-[11px] text-ink-3">4% up/down ratio</div>
                <div className="num text-sm font-semibold text-ink">{breadth.up_down_4pct_ratio.toFixed(2)}</div>
              </div>
            </div>
          )}
        </section>

        <section className="rounded-xl border border-line bg-panel p-4">
          <div className="mb-3 flex items-baseline justify-between">
            <h3 className="text-sm font-semibold text-ink">Sector group rankings (NIFTY 100)</h3>
            <span className="text-xs text-ink-3">20d RS vs NIFTY</span>
          </div>
          {sectorRankings.length === 0 ? (
            <p className="py-4 text-center text-[13px] text-ink-3">Loading sector rankings…</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-line text-[11px] text-ink-3">
                  <tr>
                    <th className="py-1.5 pr-2">#</th>
                    <th className="py-1.5 pr-2">Sector</th>
                    <th className="py-1.5 pr-2 text-right">20d Ret</th>
                    <th className="py-1.5 pr-2 text-right">RS 20d</th>
                    <th className="py-1.5 text-right">&gt; 50 SMA</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line/60">
                  {sectorRankings.slice(0, 8).map((r) => (
                    <tr key={r.sector}>
                      <td className="num py-1.5 pr-2 text-ink-3">{r.rank}</td>
                      <td className="py-1.5 pr-2 text-ink">{r.sector}</td>
                      <td className={`num py-1.5 pr-2 text-right ${toneText[toneOf(r.avg_return_20d_pct)]}`}>
                        {fmtPct(r.avg_return_20d_pct)}
                      </td>
                      <td className={`num py-1.5 pr-2 text-right ${toneText[toneOf(r.rs_vs_benchmark_20d_pct)]}`}>
                        {fmtPct(r.rs_vs_benchmark_20d_pct)}
                      </td>
                      <td className="num py-1.5 text-right text-ink-2">{r.pct_above_sma50.toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
