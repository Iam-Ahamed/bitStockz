"use client";

import type { DashboardSummaryResponse, ScreenerItem, TerminalTab } from "@/types/market";

interface MainDashboardViewProps {
  dashboard: DashboardSummaryResponse | null;
  loading: boolean;
  horizonsLoading?: boolean;
  onSelectStock: (symbol: string, exchange: string) => void;
  onNavigateTab: (tab: TerminalTab) => void;
}

function OpportunityList({
  title,
  subtitle,
  items,
  emptyLabel,
  onSelect,
}: {
  title: string;
  subtitle: string;
  items: ScreenerItem[];
  emptyLabel: string;
  onSelect: (symbol: string, exchange: string) => void;
}) {
  return (
    <div className="flex flex-col rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
      <div className="mb-2.5 flex items-center justify-between border-b border-slate-800/80 pb-2">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">{title}</h3>
          <p className="text-[10px] text-slate-500">{subtitle}</p>
        </div>
        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
          {items.length}
        </span>
      </div>

      {items.length === 0 ? (
        <div className="py-5 text-center text-[11px] text-slate-500">{emptyLabel}</div>
      ) : (
        <div className="divide-y divide-slate-800/60">
          {items.map((item) => {
            const up = item.change_pct >= 0;
            const actionTone =
              item.action === "BUY"
                ? "text-emerald-400 border-emerald-500/30 bg-emerald-500/10"
                : item.action === "SELL"
                  ? "text-rose-400 border-rose-500/30 bg-rose-500/10"
                  : "text-amber-300 border-amber-500/30 bg-amber-500/10";
            return (
              <button
                key={`${item.signal_id}-${item.symbol}`}
                type="button"
                onClick={() => onSelect(item.symbol, item.exchange)}
                className="flex w-full items-center justify-between gap-2 py-2 text-left transition hover:bg-slate-800/30"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono text-xs font-semibold text-slate-100">
                      {item.symbol}
                    </span>
                    <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${actionTone}`}>
                      {item.action}
                    </span>
                    <span className="font-mono text-[10px] text-sky-400">
                      #{item.ranking_score.toFixed(0)}
                    </span>
                  </div>
                  <div className="truncate text-[10px] text-slate-500">
                    {item.strategy_name} · {item.sector || "Equity"}
                  </div>
                </div>

                <div className="shrink-0 text-right font-mono text-[11px] tabular-nums">
                  <div className="text-slate-200">₹{item.last_price.toFixed(2)}</div>
                  <div className="flex items-center justify-end gap-1.5 text-[10px]">
                    <span className={up ? "text-emerald-400" : "text-rose-400"}>
                      {up ? "+" : ""}
                      {item.change_pct.toFixed(2)}%
                    </span>
                    <span className="text-slate-500">
                      {item.expected_return_pct !== null ? `Exp +${item.expected_return_pct.toFixed(1)}%` : ""}
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export function MainDashboardView({
  dashboard,
  loading,
  horizonsLoading = false,
  onSelectStock,
  onNavigateTab,
}: MainDashboardViewProps) {
  if (loading && !dashboard) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-400">
        Aggregating live Indian market overview, breadth, regimes &amp; multi-horizon screener...
      </div>
    );
  }

  if (!dashboard) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-500">
        Dashboard summary unavailable. Verify FastAPI backend connection and click Incremental Refresh.
      </div>
    );
  }

  const ov = dashboard.overview;
  const sortedSectors = [...(ov.sector_performance || [])].sort(
    (a, b) => (b.change_pct ?? -999) - (a.change_pct ?? -999)
  );

  return (
    <div className="space-y-3">
      {/* Row 1: Market Overview, NIFTY & Benchmarks, Breadth, Regime, India VIX */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
        {/* 1. Market Overview */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            1. Market Overview
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span className="font-mono text-sm font-bold text-slate-100">{ov.market_status}</span>
            <span className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
              Risk {ov.risk_appetite_score.toFixed(0)}/100
            </span>
          </div>
          <div className="mt-1 font-mono text-[10px] text-slate-500">IST: {ov.ist_timestamp}</div>
          <div className="mt-1 font-mono text-[10px] text-amber-300">Killzone: {ov.ict_killzone}</div>
        </div>

        {/* 2. NIFTY & Indices */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            2. NIFTY &amp; Benchmark Indices
          </div>
          <div className="mt-1.5 space-y-1 font-mono text-[11px] tabular-nums">
            {ov.benchmarks.slice(0, 4).map((b) => {
              const up = (b.change_pct ?? 0) >= 0;
              return (
                <div key={b.symbol} className="flex items-center justify-between">
                  <span className="text-slate-300">{b.name}</span>
                  <div className="flex items-center gap-2">
                    <span className="text-slate-100">
                      {b.last_price ? b.last_price.toLocaleString("en-IN") : "N/A"}
                    </span>
                    {b.change_pct !== null && (
                      <span className={up ? "text-emerald-400" : "text-rose-400"}>
                        {up ? "+" : ""}
                        {b.change_pct.toFixed(2)}%
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 3. Market Breadth */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            3. Market Breadth
          </div>
          <div className="mt-2 flex items-baseline justify-between font-mono tabular-nums">
            <span className="text-lg font-bold text-slate-100">
              {ov.breadth_advancing_pct.toFixed(1)}%
            </span>
            <span className="text-xs text-slate-400">
              A/D {ov.advance_decline_ratio !== null ? ov.advance_decline_ratio.toFixed(2) : "—"}
            </span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded bg-rose-500/30">
            <div
              className="h-full bg-emerald-500"
              style={{ width: `${Math.min(100, Math.max(0, ov.breadth_advancing_pct))}%` }}
            />
          </div>
          <div className="mt-1.5 text-[10px] text-slate-500">
            Tracked universe advancing ratio
          </div>
        </div>

        {/* 4. Market Regime */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            4. Market Regime
          </div>
          <div className="mt-1.5 font-mono text-xs font-bold text-sky-300">{ov.regime}</div>
          <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums">
            <div className="rounded bg-[#0b0f17] px-2 py-1">
              <div className="text-[9px] text-slate-500">ADX(14)</div>
              <div className="text-slate-200">{ov.trend_strength_adx.toFixed(1)}</div>
            </div>
            <div className="rounded bg-[#0b0f17] px-2 py-1">
              <div className="text-[9px] text-slate-500">ANN VOL</div>
              <div className="text-slate-200">{ov.volatility_annualized_pct.toFixed(1)}%</div>
            </div>
          </div>
        </div>

        {/* 5. India VIX */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            5. India VIX
          </div>
          <div className="mt-2 flex items-baseline justify-between font-mono tabular-nums">
            <span className="text-lg font-bold text-slate-100">
              {ov.india_vix !== null ? ov.india_vix.toFixed(2) : "UNAVAILABLE"}
            </span>
            {ov.india_vix_change_pct !== null && (
              <span
                className={`text-xs font-semibold ${
                  ov.india_vix_change_pct <= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {ov.india_vix_change_pct >= 0 ? "+" : ""}
                {ov.india_vix_change_pct.toFixed(2)}%
              </span>
            )}
          </div>
          <div className="mt-2 text-[10px] text-slate-500">
            Elevated VIX (&gt;20) tightens breakout sizing automatically.
          </div>
        </div>
      </div>

      {/* Row 2: Top Bullish, Top Bearish, Unusual Volume */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        <OpportunityList
          title="6. Top Bullish Opportunities"
          subtitle="Ranked risk-adjusted BUY signals"
          items={dashboard.top_bullish}
          emptyLabel="No BUY setups meet minimum quantitative conviction right now."
          onSelect={onSelectStock}
        />
        <OpportunityList
          title="7. Top Bearish Opportunities"
          subtitle="Ranked risk-adjusted SELL setups"
          items={dashboard.top_bearish}
          emptyLabel="No SELL setups confirmed under current market filters."
          onSelect={onSelectStock}
        />
        <OpportunityList
          title="11. Unusual Volume Stocks"
          subtitle="Relative volume >= 1.25x baseline"
          items={dashboard.unusual_volume_stocks}
          emptyLabel="No unusual volume expansion detected across scanned symbols."
          onSelect={onSelectStock}
        />
      </div>

      {/* Row 3: Multi-Style Opportunities (Short-Term 2-7D, Intraday, Swing) */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        <OpportunityList
          title="8. Short-Term 2–7 Day Signals"
          subtitle="Primary 2–3% risk-adjusted horizon"
          items={dashboard.short_term_signals}
          emptyLabel="No short-term setups currently active."
          onSelect={onSelectStock}
        />
        <OpportunityList
          title="9. Intraday Opportunities"
          subtitle="5m / 15m / 30m VWAP, ORB & ICT setups"
          items={dashboard.intraday_opportunities}
          emptyLabel={horizonsLoading ? "Scanning NIFTY 200 in the background..." : "No intraday setups confirmed right now."}
          onSelect={onSelectStock}
        />
        <OpportunityList
          title="10. Swing Opportunities"
          subtitle="1–8 week Daily/Weekly trend & breakout engine"
          items={dashboard.swing_opportunities}
          emptyLabel={horizonsLoading ? "Scanning NIFTY 200 in the background..." : "No swing setups confirmed right now."}
          onSelect={onSelectStock}
        />
      </div>

      {/* Row 4: Sector Rotation, Recent AI Alerts, Data Freshness & Providers */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
        {/* 12. Sector Rotation */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800/80 pb-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                12. Sector Rotation
              </h3>
              <p className="text-[10px] text-slate-500">Leading vs lagging NSE sectoral indices</p>
            </div>
          </div>
          <div className="space-y-1.5 font-mono text-[11px] tabular-nums">
            {sortedSectors.length === 0 ? (
              <div className="py-4 text-center text-xs text-slate-500">Sector indices unavailable.</div>
            ) : (
              sortedSectors.map((sec) => {
                const chg = sec.change_pct ?? 0;
                const up = chg >= 0;
                const barW = Math.min(100, Math.abs(chg) * 25);
                return (
                  <div key={sec.symbol} className="space-y-0.5">
                    <div className="flex items-center justify-between">
                      <span className="font-sans text-slate-300">{sec.sector}</span>
                      <span className={up ? "text-emerald-400" : "text-rose-400"}>
                        {sec.change_pct !== null ? `${up ? "+" : ""}${chg.toFixed(2)}%` : "N/A"}
                      </span>
                    </div>
                    <div className="h-1 w-full overflow-hidden rounded bg-slate-800">
                      <div
                        className={`h-full ${up ? "bg-emerald-500" : "bg-rose-500"}`}
                        style={{ width: `${barW}%` }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* 13. Recent AI Alerts */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800/80 pb-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                13. Recent AI Alerts
              </h3>
              <p className="text-[10px] text-slate-500">Deduplicated active/tracked signal states</p>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab("screener")}
              className="text-[10px] font-medium text-sky-400 hover:text-sky-300"
            >
              Open Screener →
            </button>
          </div>
          {dashboard.recent_alerts.length === 0 ? (
            <div className="py-6 text-center text-xs text-slate-500">
              No directional AI alerts triggered yet in current runtime.
            </div>
          ) : (
            <div className="divide-y divide-slate-800/60 font-mono text-[11px]">
              {dashboard.recent_alerts.slice(0, 6).map((al) => (
                <button
                  key={al.signal_id}
                  type="button"
                  onClick={() => onSelectStock(al.symbol, al.exchange)}
                  className="flex w-full items-center justify-between py-2 text-left hover:bg-slate-800/30"
                >
                  <div>
                    <div className="flex items-center gap-1.5">
                      <span className="font-semibold text-slate-100">{al.symbol}</span>
                      <span
                        className={`text-[10px] ${
                          al.direction === "BUY"
                            ? "text-emerald-400"
                            : al.direction === "SELL"
                              ? "text-rose-400"
                              : "text-amber-300"
                        }`}
                      >
                        {al.direction}
                      </span>
                      <span className="rounded bg-slate-800 px-1 text-[9px] text-slate-400">
                        {al.status}
                      </span>
                    </div>
                    <div className="font-sans text-[10px] text-slate-500">{al.strategy_name}</div>
                  </div>
                  <div className="text-right text-[10px] text-slate-400">
                    <div>₹{al.entry_price.toFixed(2)}</div>
                    <div>{new Date(al.last_updated).toLocaleTimeString()}</div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* 14. Data Freshness & Provider Status */}
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
          <div className="mb-2 border-b border-slate-800/80 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              14. Data Freshness &amp; Providers
            </h3>
            <p className="text-[10px] text-slate-500">
              Feed: {ov.data_source} · Status: {ov.freshness_status}
            </p>
          </div>
          <div className="space-y-1.5 text-[11px]">
            {dashboard.providers.map((p) => (
              <div
                key={p.provider_name}
                className="flex items-center justify-between rounded border border-slate-800/80 bg-[#0b0f17] px-2.5 py-1.5"
              >
                <div>
                  <div className="font-medium text-slate-200">{p.display_name}</div>
                  <div className="font-mono text-[9px] text-slate-500">
                    TF: {p.supported_timeframes.slice(0, 5).join(", ")} · {p.rate_limit_per_sec}/s
                  </div>
                </div>
                <span
                  className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${
                    p.configured
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : "border-slate-700 bg-slate-900 text-slate-400"
                  }`}
                >
                  {p.configured ? "ACTIVE" : p.freshness_class}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
