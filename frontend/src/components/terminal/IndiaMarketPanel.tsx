"use client";

import type {
  IndiaDatasetStatus,
  ProviderCapability,
  SectorPerformanceItem,
} from "@/types/market";

interface IndiaMarketPanelProps {
  sectors: SectorPerformanceItem[];
  providers: ProviderCapability[];
  datasets: IndiaDatasetStatus[];
}

export function IndiaMarketPanel({
  sectors,
  providers,
  datasets,
}: IndiaMarketPanelProps) {
  return (
    <div className="flex flex-col gap-3">
      {/* Sector Performance + Provider Status */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              NSE Sectoral Indices
            </h3>
            <span className="text-[11px] text-slate-500">Daily Relative Pulse</span>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {sectors.map((s) => {
              const up = (s.change_pct ?? 0) >= 0;
              return (
                <div
                  key={s.symbol}
                  className="rounded border border-slate-800 bg-[#0b0f17] p-2 font-mono tabular-nums"
                >
                  <div className="font-sans text-[11px] text-slate-400">{s.sector}</div>
                  <div className="mt-0.5 text-xs font-semibold text-slate-100">
                    {s.last_price !== null ? s.last_price.toLocaleString("en-IN") : "UNAVAILABLE"}
                  </div>
                  {s.change_pct !== null && (
                    <div className={`text-[11px] ${up ? "text-emerald-400" : "text-red-400"}`}>
                      {up ? "+" : ""}
                      {s.change_pct.toFixed(2)}%
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Market Data Providers
            </h3>
            <span className="text-[11px] text-slate-500">Verified API Specs</span>
          </div>
          <div className="space-y-1.5 text-[11px]">
            {providers.map((p) => (
              <div
                key={p.provider_name}
                className="flex items-center justify-between rounded border border-slate-800 bg-[#0b0f17] px-2.5 py-1.5"
              >
                <div>
                  <div className="font-medium text-slate-200">{p.display_name}</div>
                  <div className="font-mono text-[10px] text-slate-500">
                    TFs: {p.supported_timeframes.join(", ")} | Depth: {p.market_depth_levels}L | {p.rate_limit_per_sec}/s
                  </div>
                </div>
                <span
                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                    p.configured
                      ? "bg-emerald-500/15 text-emerald-400"
                      : "bg-slate-800 text-slate-400"
                  }`}
                >
                  {p.configured ? p.freshness_class : "UNCONFIGURED"}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* India-Specific Dataset Provenance Matrix */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623]">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            India-Specific Intelligence Datasets & Availability
          </h3>
          <span className="text-[11px] text-slate-500">
            Explicit source provenance (never fabricated)
          </span>
        </div>
        <div className="grid grid-cols-1 gap-2 p-3 md:grid-cols-2 xl:grid-cols-3">
          {datasets.map((d) => {
            const badge =
              d.availability_status === "AVAILABLE_LIVE"
                ? "bg-emerald-500/15 text-emerald-400"
                : d.availability_status === "AVAILABLE_DELAYED"
                  ? "bg-amber-500/15 text-amber-300"
                  : d.availability_status === "AVAILABLE_EOD"
                    ? "bg-sky-500/15 text-sky-300"
                    : "bg-slate-800 text-slate-400";
            return (
              <div
                key={d.dataset_key}
                className="rounded border border-slate-800 bg-[#0b0f17] p-2.5 text-[11px]"
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="font-medium text-slate-200">{d.title}</span>
                  <span className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[9px] ${badge}`}>
                    {d.availability_status}
                  </span>
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-400">
                  {d.source} • {d.update_frequency}
                </div>
                <p className="mt-1 text-[10px] leading-snug text-slate-500">{d.notes}</p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
