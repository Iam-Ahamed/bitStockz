"use client";

import { useEffect, useState, type ReactNode } from "react";
import { ArrowRight, Compass, RefreshCw, ShieldCheck, Sparkles, X } from "lucide-react";
import type { DashboardSummaryResponse, ScreenerItem, TerminalTab } from "@/types/market";
import {
  fmtIndex,
  fmtPct,
  fmtPrice,
  fmtTime,
  friendlyAction,
  friendlyAdxLabel,
  friendlyRegime,
  friendlySession,
  friendlyStrategy,
  friendlyVixLabel,
  humanize,
  toneBg,
  toneOf,
  toneText,
} from "@/lib/format";
import { HelpTip } from "./HelpTip";

interface MainDashboardViewProps {
  dashboard: DashboardSummaryResponse | null;
  loading: boolean;
  horizonsLoading?: boolean;
  onSelectStock: (symbol: string, exchange: string) => void;
  onNavigateTab: (tab: TerminalTab) => void;
  onRefresh: () => void;
}

/* ---------------------------------------------------------------- *
 * Building blocks
 * ---------------------------------------------------------------- */

function Panel({
  title,
  aside,
  children,
  className = "",
}: {
  title: string;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-xl border border-line bg-panel ${className}`}>
      <header className="flex items-center justify-between gap-3 px-4 pb-1 pt-3.5">
        <h2 className="text-sm font-semibold text-ink">{title}</h2>
        {aside && <div className="text-xs text-ink-3">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

function actionStyle(action: string): string {
  if (action === "BUY") return "bg-gain/15 text-gain";
  if (action === "SELL") return "bg-loss/15 text-loss";
  return "bg-warn/15 text-warn";
}

function SignalRow({
  item,
  onSelect,
}: {
  item: ScreenerItem;
  onSelect: (symbol: string, exchange: string) => void;
}) {
  const tone = toneOf(item.change_pct);
  const score = Math.min(100, Math.max(0, item.ranking_score));
  return (
    <button
      type="button"
      onClick={() => onSelect(item.symbol, item.exchange)}
      className="grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 px-4 py-2.5 text-left transition-colors hover:bg-raised/70 md:grid-cols-[minmax(0,1.6fr)_minmax(90px,1fr)_110px_76px]"
    >
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <span className="num text-[13px] font-semibold text-ink">{item.symbol}</span>
          <span className={`rounded-full px-2 py-px text-[10px] font-semibold tracking-wide ${actionStyle(item.action)}`}>
            {friendlyAction(item.action)}
          </span>
        </div>
        <p className="mt-0.5 truncate text-xs text-ink-3">
          {item.name || item.strategy_name}
          {item.sector ? ` · ${item.sector}` : ""}
        </p>
      </div>

      <div className="hidden items-center gap-2 md:flex" title={`Overall signal strength: ${score.toFixed(0)} out of 100`}>
        <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-raised">
          <span className="block h-full rounded-full bg-accent" style={{ width: `${score}%` }} />
        </span>
        <span className="num w-6 text-right text-xs text-ink-2">{score.toFixed(0)}</span>
      </div>

      <div className="text-right">
        <div className="num text-[13px] text-ink">{fmtPrice(item.last_price)}</div>
        <div className={`num text-xs ${toneText[tone]}`}>{fmtPct(item.change_pct)}</div>
      </div>

      <div className="hidden text-right md:block">
        {item.expected_return_pct !== null ? (
          <>
            <div className="num text-[13px] text-gain">+{item.expected_return_pct.toFixed(1)}%</div>
            <div className="text-[11px] text-ink-3">est. upside</div>
          </>
        ) : (
          <span className="text-xs text-ink-3">—</span>
        )}
      </div>
    </button>
  );
}

function SkeletonRows({ count = 5 }: { count?: number }) {
  return (
    <div className="space-y-3 px-4 py-3" aria-busy="true">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="flex items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="h-3 w-24 animate-pulse rounded bg-raised" />
            <div className="h-2.5 w-40 animate-pulse rounded bg-raised/70" />
          </div>
          <div className="h-3 w-16 animate-pulse rounded bg-raised" />
        </div>
      ))}
    </div>
  );
}

function DashboardSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading dashboard">
      <div className="h-[196px] animate-pulse rounded-xl border border-line bg-panel" />
      <div className="grid gap-4 xl:grid-cols-12">
        <div className="rounded-xl border border-line bg-panel xl:col-span-8">
          <SkeletonRows count={7} />
        </div>
        <div className="rounded-xl border border-line bg-panel xl:col-span-4">
          <SkeletonRows count={6} />
        </div>
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- *
 * Main view
 * ---------------------------------------------------------------- */

type OpportunityTabId = "short" | "bull" | "bear" | "intraday" | "swing" | "volume";

export function MainDashboardView({
  dashboard,
  loading,
  horizonsLoading = false,
  onSelectStock,
  onNavigateTab,
  onRefresh,
}: MainDashboardViewProps) {
  const [tab, setTab] = useState<OpportunityTabId>("short");
  const [showGuide, setShowGuide] = useState(true);

  // Remember when a user hides the starter guide so it does not come back on every visit.
  useEffect(() => {
    try {
      if (window.localStorage.getItem("bitstockz.guide.dismissed") === "1") {
        setShowGuide(false);
      }
    } catch {
      // Storage can be blocked. The guide stays visible in that case.
    }
  }, []);

  const dismissGuide = () => {
    setShowGuide(false);
    try {
      window.localStorage.setItem("bitstockz.guide.dismissed", "1");
    } catch {
      // Storage can be blocked. Dismiss for this visit only.
    }
  };

  if (loading && !dashboard) return <DashboardSkeleton />;

  if (!dashboard) {
    return (
      <section
        role="status"
        aria-labelledby="dashboard-empty-title"
        className="rounded-xl border border-line bg-panel px-5 py-10 text-center sm:px-8"
      >
        <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full bg-raised text-ink-2">
          <RefreshCw className="h-5 w-5" aria-hidden="true" />
        </div>
        <h2 id="dashboard-empty-title" className="mt-4 text-base font-semibold text-ink">
          Market overview unavailable
        </h2>
        <p className="mx-auto mt-1 max-w-md text-[13px] leading-relaxed text-ink-3">
          We couldn&apos;t load the latest market summary. Check the feed status above, then retry or
          continue to the screener.
        </p>
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex items-center gap-2 rounded-lg bg-accent px-3.5 py-2 text-[13px] font-semibold text-canvas transition hover:brightness-110"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            Retry
          </button>
          <button
            type="button"
            onClick={() => onNavigateTab("screener")}
            className="inline-flex items-center gap-2 rounded-lg border border-line bg-raised px-3.5 py-2 text-[13px] font-medium text-ink transition hover:border-accent/50"
          >
            Open screener
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </section>
    );
  }

  const ov = dashboard.overview;
  const [primary, ...otherBenchmarks] = ov.benchmarks;
  const primaryTone = toneOf(primary?.change_pct);
  const breadth = Math.min(100, Math.max(0, ov.breadth_advancing_pct));
  const risk = Math.min(100, Math.max(0, ov.risk_appetite_score));
  const vixTone = toneOf(ov.india_vix_change_pct === null ? null : -ov.india_vix_change_pct);

  const sortedSectors = [...(ov.sector_performance || [])].sort(
    (a, b) => (b.change_pct ?? -999) - (a.change_pct ?? -999)
  );
  const maxSectorMove = Math.max(0.5, ...sortedSectors.map((s) => Math.abs(s.change_pct ?? 0)));

  // Show clear bullish/bearish ideas before "wait" rows.
  const actionableFirst = (list: ScreenerItem[]) => [
    ...list.filter((i) => i.action === "BUY" || i.action === "SELL"),
    ...list.filter((i) => i.action !== "BUY" && i.action !== "SELL"),
  ];

  const tabs: {
    id: OpportunityTabId;
    label: string;
    hint: string;
    items: ScreenerItem[];
    empty: string;
    scanning?: boolean;
  }[] = [
    {
      id: "short",
      label: "Short-term",
      hint: "2–7 day stock ideas balanced for upside vs risk",
      items: actionableFirst(dashboard.short_term_signals),
      empty: "No short-term setups are active right now.",
    },
    {
      id: "bull",
      label: "Rising ideas",
      hint: "Highest-rated stocks showing buying strength",
      items: actionableFirst(dashboard.top_bullish),
      empty: "No strong buy ideas right now — waiting for clearer signals.",
    },
    {
      id: "bear",
      label: "Weak / avoid",
      hint: "Stocks showing selling pressure or weakness",
      items: actionableFirst(dashboard.top_bearish),
      empty: "No strong sell setups confirmed right now.",
    },
    {
      id: "intraday",
      label: "Same-day",
      hint: "Fast ideas meant to be opened and closed the same day",
      items: actionableFirst(dashboard.intraday_opportunities),
      empty: "No same-day setups are confirmed right now.",
      scanning: horizonsLoading,
    },
    {
      id: "swing",
      label: "Multi-week",
      hint: "1–8 week trend ideas on daily and weekly charts",
      items: actionableFirst(dashboard.swing_opportunities),
      empty: "No multi-week setups are confirmed right now.",
      scanning: horizonsLoading,
    },
    {
      id: "volume",
      label: "High activity",
      hint: "Stocks trading with much higher volume than usual",
      items: actionableFirst(dashboard.unusual_volume_stocks),
      empty: "No unusual trading spikes across scanned stocks.",
    },
  ];
  const current = tabs.find((t) => t.id === tab) ?? tabs[0];

  return (
    <div className="space-y-4">
      {showGuide && (
        <section className="card-soft relative overflow-hidden p-4 sm:px-5">
          <div className="pointer-events-none absolute -right-12 -top-12 h-32 w-32 rounded-full bg-accent/10 blur-2xl" />
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <div className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/15 text-accent">
                <Sparkles className="h-4 w-4" aria-hidden="true" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-ink">New here? Start in 3 simple steps</h2>
                <p className="mt-0.5 text-xs text-ink-3">
                  Plain-English market overview — hover any <span className="font-medium text-ink-2">?</span> icon for quick help.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={dismissGuide}
              aria-label="Hide beginner guide"
              className="rounded-md p-1 text-ink-3 transition-colors hover:bg-raised hover:text-ink"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-3 grid gap-2.5 sm:grid-cols-3">
            <div className="flex items-start gap-2.5 rounded-lg border border-line/80 bg-canvas/50 p-3">
              <Compass className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">1. Check the market mood</div>
                <p className="mt-0.5 text-ink-3">Uptrend &amp; calm fear (VIX &lt; 18) means easier trades.</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab("screener")}
              className="card-hover flex items-start gap-2.5 rounded-lg border border-line/80 bg-canvas/50 p-3 text-left"
            >
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-gain" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">2. Pick a clear idea</div>
                <p className="mt-0.5 text-ink-3">Click any stock below or scan the Screener for top picks.</p>
              </div>
            </button>
            <button
              type="button"
              onClick={() => onNavigateTab("portfolio")}
              className="card-hover flex items-start gap-2.5 rounded-lg border border-line/80 bg-canvas/50 p-3 text-left"
            >
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-warn" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">3. Protect with a safety exit</div>
                <p className="mt-0.5 text-ink-3">Always check the stop loss &amp; practice with paper trades first.</p>
              </div>
            </button>
          </div>
        </section>
      )}

      {/* ---------------- Market pulse ---------------- */}
      <section className="card-soft grid overflow-hidden lg:grid-cols-[1.35fr_1fr_1fr]">
        {/* Index */}
        <div className="p-5">
          <div className="flex items-center gap-2 text-[13px] text-ink-2">
            {primary?.name ?? "Index data"}
            <span className="rounded-full bg-raised px-2 py-px text-[11px] text-ink-3">
              {humanize(ov.market_status)}
            </span>
          </div>
          {primary ? (
            <div className="mt-1.5 flex flex-wrap items-baseline gap-x-3">
              <span className="num text-[40px] font-semibold leading-none tracking-tight text-ink">
                {primary.last_price ? fmtIndex(primary.last_price) : "—"}
              </span>
              <span className={`num text-lg font-medium ${toneText[primaryTone]}`}>
                {fmtPct(primary.change_pct)}
              </span>
            </div>
          ) : (
            <p className="mt-2 text-sm text-ink-3">Market index prices are unavailable right now.</p>
          )}

          {otherBenchmarks.length > 0 && (
            <div className="mt-5 grid grid-cols-3 gap-4">
              {otherBenchmarks.slice(0, 3).map((b) => (
                <div key={b.symbol} className="min-w-0">
                  <div className="truncate text-xs text-ink-3">{b.name}</div>
                  <div className="num mt-0.5 text-[13px] text-ink">
                    {b.last_price ? fmtIndex(b.last_price) : "—"}
                  </div>
                  <div className={`num text-xs ${toneText[toneOf(b.change_pct)]}`}>
                    {fmtPct(b.change_pct)}
                  </div>
                </div>
              ))}
            </div>
          )}

          <p className="mt-4 text-xs text-ink-3">
            {ov.ist_timestamp} · {friendlySession(ov.ict_killzone)}
          </p>
        </div>

        {/* Breadth */}
        <div className="border-t border-line p-5 lg:border-l lg:border-t-0">
          <div className="flex items-center gap-1.5">
            <h2 className="text-[13px] text-ink-2">Stocks rising vs falling</h2>
            <HelpTip text="Shows how broad the move is. If most stocks are rising, a market rally is healthier." />
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="num text-3xl font-semibold leading-none text-ink">
              {breadth.toFixed(0)}%
            </span>
            <span className="text-[13px] text-ink-3">going up today</span>
          </div>
          <div className="mt-4 flex h-2 overflow-hidden rounded-full bg-loss/50">
            <span className="block bg-gain transition-all duration-300" style={{ width: `${breadth}%` }} />
          </div>
          <div className="mt-1.5 flex justify-between text-xs text-ink-3">
            <span>Rising</span>
            <span>Falling</span>
          </div>
          <dl className="mt-4 space-y-1.5 text-[13px]">
            <div className="flex justify-between">
              <dt className="flex items-center gap-1 text-ink-3">
                Up vs down ratio
                <HelpTip text="Above 1.0 means more stocks went up than down. Below 1.0 means more fell." />
              </dt>
              <dd className="num text-ink">
                {ov.advance_decline_ratio !== null ? ov.advance_decline_ratio.toFixed(2) : "—"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-ink-3">Market mood</dt>
              <dd className="font-medium text-ink">{friendlyRegime(ov.regime)}</dd>
            </div>
          </dl>
        </div>

        {/* Risk */}
        <div className="border-t border-line p-5 lg:border-l lg:border-t-0">
          <div className="flex items-center gap-1.5">
            <h2 className="text-[13px] text-ink-2">Market calmness &amp; risk</h2>
            <HelpTip text="India VIX measures expected market swings. Lower means calmer; above 20 means bumpy days." />
          </div>
          <div className="mt-1.5 flex flex-wrap items-baseline gap-2">
            <span className="num text-3xl font-semibold leading-none text-ink">
              {ov.india_vix !== null ? ov.india_vix.toFixed(2) : "—"}
            </span>
            <span className="text-[13px] text-ink-3">{friendlyVixLabel(ov.india_vix)}</span>
            {ov.india_vix_change_pct !== null && (
              <span className={`num text-[13px] ${toneText[vixTone]}`}>
                {fmtPct(ov.india_vix_change_pct)}
              </span>
            )}
          </div>

          <div className="mt-4">
            <div className="flex justify-between text-xs">
              <span className="flex items-center gap-1 text-ink-3">
                Buyer confidence
                <HelpTip text="0 = very cautious market, 100 = strong appetite to buy stocks." />
              </span>
              <span className="num text-ink">{risk.toFixed(0)} / 100</span>
            </div>
            <div className="relative mt-1.5 h-2 rounded-full bg-raised">
              <span className="absolute inset-y-0 left-0 rounded-full bg-accent transition-all duration-300" style={{ width: `${risk}%` }} />
            </div>
          </div>

          <dl className="mt-4 space-y-1.5 text-[13px]">
            <div className="flex justify-between">
              <dt className="flex items-center gap-1 text-ink-3">
                Trend power
                <HelpTip text="Measures whether the market is actually trending or just moving sideways." />
              </dt>
              <dd className="num text-ink">
                {ov.trend_strength_adx.toFixed(1)}{" "}
                <span className="text-xs text-ink-3">· {friendlyAdxLabel(ov.trend_strength_adx)}</span>
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-ink-3">Typical yearly swing</dt>
              <dd className="num text-ink">{ov.volatility_annualized_pct.toFixed(1)}%</dd>
            </div>
          </dl>
          <p className="mt-3 text-xs text-ink-3">When fear (VIX) rises above 20, suggested position sizes shrink automatically to protect you.</p>
        </div>
      </section>

      {/* ---------------- Opportunities + side rail ---------------- */}
      <div className="grid gap-4 xl:grid-cols-12">
        <section className="rounded-xl border border-line bg-panel xl:col-span-8">
          <div className="flex items-end justify-between gap-3 border-b border-line px-4 pt-3.5">
            <div
              role="tablist"
              aria-label="Opportunity lists"
              className="no-scrollbar -mb-px flex gap-1 overflow-x-auto"
            >
              {tabs.map((t) => {
                const active = t.id === current.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setTab(t.id)}
                    className={`flex shrink-0 items-center gap-1.5 border-b-2 px-3 pb-2.5 text-[13px] transition-colors ${
                      active
                        ? "border-accent font-medium text-ink"
                        : "border-transparent text-ink-3 hover:text-ink-2"
                    }`}
                  >
                    {t.label}
                    <span
                      className={`num rounded px-1.5 text-[11px] ${
                        active ? "bg-accent/15 text-accent" : "bg-raised text-ink-3"
                      }`}
                    >
                      {t.items.length}
                    </span>
                  </button>
                );
              })}
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab("screener")}
              className="mb-2.5 hidden shrink-0 text-xs font-medium text-accent hover:underline sm:block"
            >
              Open screener
            </button>
          </div>

          <p className="px-4 pt-3 text-xs text-ink-3">{current.hint}</p>

          {current.items.length > 0 && (
            <div className="hidden grid-cols-[minmax(0,1.6fr)_minmax(90px,1fr)_110px_72px] gap-x-4 px-4 pb-1 pt-2 text-xs text-ink-3 md:grid">
              <span>Stock</span>
              <span>Confidence score</span>
              <span className="text-right">Price</span>
              <span className="text-right">Est. upside</span>
            </div>
          )}

          <div role="tabpanel" className="pb-2">
            {current.items.length === 0 ? (
              current.scanning ? (
                <div>
                  <p className="px-4 pt-3 text-[13px] text-ink-2">Scanning the NIFTY 200 in the background…</p>
                  <SkeletonRows count={4} />
                </div>
              ) : (
                <p className="px-4 py-10 text-center text-[13px] text-ink-3">{current.empty}</p>
              )
            ) : (
              <div className="divide-y divide-line/60">
                {current.items.map((item) => (
                  <SignalRow key={`${item.signal_id}-${item.symbol}`} item={item} onSelect={onSelectStock} />
                ))}
              </div>
            )}
          </div>
        </section>

        <div className="space-y-4 xl:col-span-4">
          {/* Sector rotation */}
          <Panel title="Sector rotation" aside="Today, NSE sectoral indices">
            <div className="space-y-2 px-4 pb-4 pt-2">
              {sortedSectors.length === 0 ? (
                <p className="py-4 text-center text-[13px] text-ink-3">Sector indices are unavailable.</p>
              ) : (
                sortedSectors.map((sec) => {
                  const chg = sec.change_pct;
                  const tone = toneOf(chg);
                  const half = chg === null ? 0 : (Math.abs(chg) / maxSectorMove) * 50;
                  return (
                    <div
                      key={sec.symbol}
                      className="grid grid-cols-[7.5rem_minmax(0,1fr)_3.5rem] items-center gap-2 text-xs"
                    >
                      <span className="truncate text-ink-2">{sec.sector}</span>
                      <div className="relative h-2" role="img" aria-label={`${sec.sector} ${fmtPct(chg)}`}>
                        <span className="absolute -inset-y-0.5 left-1/2 w-px bg-line" />
                        <span
                          className={`absolute inset-y-0 rounded-sm ${toneBg[tone]}`}
                          style={
                            chg !== null && chg < 0
                              ? { right: "50%", width: `${half}%` }
                              : { left: "50%", width: `${half}%` }
                          }
                        />
                      </div>
                      <span className={`num text-right ${toneText[tone]}`}>{chg === null ? "—" : fmtPct(chg)}</span>
                    </div>
                  );
                })
              )}
            </div>
          </Panel>

          {/* Alerts */}
          <Panel
            title="Recent alerts"
            aside={
              <button
                type="button"
                onClick={() => onNavigateTab("monitoring")}
                className="font-medium text-accent hover:underline"
              >
                All alerts
              </button>
            }
          >
            {dashboard.recent_alerts.length === 0 ? (
              <p className="px-4 pb-6 pt-3 text-center text-[13px] text-ink-3">
                No alerts yet. New buy and sell signals appear here as they trigger.
              </p>
            ) : (
              <ul className="divide-y divide-line/60 pb-1">
                {dashboard.recent_alerts.slice(0, 6).map((al) => (
                  <li key={al.signal_id}>
                    <button
                      type="button"
                      onClick={() => onSelectStock(al.symbol, al.exchange)}
                      className="flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left hover:bg-raised/70"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="num text-[13px] font-semibold text-ink">{al.symbol}</span>
                          <span className={`rounded px-1.5 py-px text-[11px] font-semibold ${actionStyle(al.direction)}`}>
                            {friendlyAction(al.direction)}
                          </span>
                          <span className="text-[11px] text-ink-3">{humanize(al.status)}</span>
                        </div>
                        <p className="mt-0.5 truncate text-xs text-ink-3">{friendlyStrategy(al.strategy_name)}</p>
                      </div>
                      <div className="shrink-0 text-right">
                        <div className="num text-[13px] text-ink">{fmtPrice(al.entry_price)}</div>
                        <div className="num text-xs text-ink-3">{fmtTime(al.last_updated)}</div>
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Panel>

          {/* Data sources (collapsed by default: useful, but not primary) */}
          <section className="rounded-xl border border-line bg-panel">
            <details className="group">
              <summary className="flex cursor-pointer list-none [&::-webkit-details-marker]:hidden items-center justify-between px-4 py-3.5">
                <div>
                  <h2 className="text-sm font-semibold text-ink">Data sources</h2>
                  <p className="mt-0.5 text-xs text-ink-3">
                    {ov.data_source} · {humanize(ov.freshness_status)} ·{" "}
                    {dashboard.providers.filter((p) => p.configured).length} of {dashboard.providers.length} active
                  </p>
                </div>
                <span className="text-xs text-ink-3 group-open:hidden">Show</span>
                <span className="hidden text-xs text-ink-3 group-open:inline">Hide</span>
              </summary>
              <ul className="space-y-1.5 px-4 pb-4">
                {dashboard.providers.map((p) => (
                  <li
                    key={p.provider_name}
                    className="flex items-center justify-between gap-3 rounded-md bg-raised/60 px-3 py-2"
                  >
                    <div className="min-w-0">
                      <div className="truncate text-[13px] text-ink">{p.display_name}</div>
                      <div className="num truncate text-[11px] text-ink-3">
                        {p.supported_timeframes.slice(0, 5).join(", ")} · {p.rate_limit_per_sec}/s
                      </div>
                    </div>
                    <span
                      className={`shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium ${
                        p.configured ? "bg-gain/15 text-gain" : "bg-raised text-ink-3"
                      }`}
                    >
                      {p.configured ? "Active" : "Not set up"}
                    </span>
                  </li>
                ))}
              </ul>
            </details>
          </section>
        </div>
      </div>
    </div>
  );
}
