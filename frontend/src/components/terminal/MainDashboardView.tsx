"use client";

import { useEffect, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Bell,
  CheckCircle2,
  ClipboardCheck,
  Compass,
  Database,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import type {
  DashboardSummaryResponse,
  FreshnessStatus,
  HealthResponse,
  TerminalTab,
} from "@/types/market";
import {
  FRESHNESS_LABEL,
  fmtDateTime,
  fmtIndex,
  fmtPct,
  fmtRupeesCompact,
  friendlyRegime,
  friendlySession,
  friendlyVixLabel,
  humanize,
  toneArrow,
  toneOf,
  toneText,
} from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import { TermTip } from "./TermTip";
import { useUiPreferences } from "./ThemeContext";

export interface MainDashboardViewProps {
  dashboard: DashboardSummaryResponse | null;
  forwardTest?: Record<string, unknown> | null;
  health?: HealthResponse | null;
  freshnessStatus?: FreshnessStatus;
  lastUpdated?: string | null;
  unackAlertsCount?: number;
  loading: boolean;
  horizonsLoading?: boolean;
  signalsLoading?: boolean;
  onSelectStock: (symbol: string, exchange: string) => void;
  onNavigateTab: (tab: TerminalTab) => void;
  onRefresh: () => void;
}

function Card({
  title,
  badge,
  aside,
  children,
  className = "",
}: {
  title: string;
  badge?: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card-soft p-4 sm:p-5 ${className}`}>
      <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-semibold text-ink">{title}</h2>
          {badge}
        </div>
        {aside && <div className="text-xs text-ink-3">{aside}</div>}
      </header>
      {children}
    </section>
  );
}

function ProvisionalBanner({ onOpenPaperTest }: { onOpenPaperTest: () => void }) {
  return (
    <div
      role="status"
      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warn/35 bg-warn/10 px-4 py-2.5 text-xs text-ink"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span className="inline-flex items-center gap-1 rounded-full bg-warn/20 px-2 py-0.5 font-semibold text-warn">
          <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
          PROVISIONAL: paper testing only
        </span>
        <span className="text-ink-2">
          No real trading. Auto-trading is <strong className="font-semibold text-ink">OFF</strong>.
        </span>
        <TermTip term={GLOSSARY.provisional.term} text={GLOSSARY.provisional.plain} />
      </div>
      <button
        type="button"
        onClick={onOpenPaperTest}
        className="inline-flex items-center gap-1 font-medium text-accent hover:underline"
      >
        Paper Test
        <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
    </div>
  );
}

function hasSavedPaperTestData(ft: Record<string, unknown> | null | undefined): boolean {
  if (!ft) return false;
  const runHistory = Array.isArray(ft.run_history) ? ft.run_history : [];
  const totalSignals = Number(ft.total_signals ?? 0);
  const completedTrades = Number(ft.completed_trades ?? 0);
  const openPositions = Number(ft.open_positions_count ?? 0);
  const pendingOrders = Number(ft.pending_orders_count ?? 0);
  return (
    runHistory.length > 0 ||
    totalSignals > 0 ||
    completedTrades > 0 ||
    openPositions > 0 ||
    pendingOrders > 0
  );
}

function RuleRow({ label, value, tip }: { label: string; value: string; tip?: { term: string; plain: string } }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/60 py-1.5 text-xs last:border-b-0">
      <span className="inline-flex items-center gap-1 text-ink-3">
        {label}
        {tip && <TermTip term={tip.term} text={tip.plain} />}
      </span>
      <span className="num text-right font-medium text-ink">{value}</span>
    </div>
  );
}

function AttentionItem({
  tone,
  icon: Icon,
  title,
  detail,
  actionLabel,
  onAction,
}: {
  tone: "warn" | "info" | "ok";
  icon: typeof AlertTriangle;
  title: string;
  detail: string;
  actionLabel?: string;
  onAction?: () => void;
}) {
  const style =
    tone === "warn"
      ? "border-warn/30 bg-warn/10 text-warn"
      : tone === "ok"
        ? "border-gain/30 bg-gain/10 text-gain"
        : "border-line bg-raised/60 text-accent";

  return (
    <div className="flex flex-wrap items-start justify-between gap-3 rounded-lg border border-line bg-canvas/50 p-3">
      <div className="flex min-w-0 flex-1 items-start gap-2.5">
        <span className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${style}`}>
          <Icon className="h-3.5 w-3.5" aria-hidden="true" />
        </span>
        <div className="min-w-0">
          <div className="text-xs font-semibold text-ink">{title}</div>
          <p className="mt-0.5 text-xs leading-relaxed text-ink-2">{detail}</p>
        </div>
      </div>
      {actionLabel && onAction && (
        <button
          type="button"
          onClick={onAction}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line bg-panel px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50 hover:text-accent"
        >
          {actionLabel}
          <ArrowRight className="h-3 w-3" aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

function HomeSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-label="Loading Home overview">
      <div className="h-11 animate-pulse rounded-xl border border-line bg-panel" />
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="h-52 animate-pulse rounded-xl border border-line bg-panel" />
        <div className="h-52 animate-pulse rounded-xl border border-line bg-panel" />
      </div>
      <div className="h-40 animate-pulse rounded-xl border border-line bg-panel" />
    </div>
  );
}

export function MainDashboardView({
  dashboard,
  forwardTest = null,
  health = null,
  freshnessStatus,
  lastUpdated = null,
  unackAlertsCount = 0,
  loading,
  onNavigateTab,
  onRefresh,
}: MainDashboardViewProps) {
  const { isExpert } = useUiPreferences();
  const [showGuide, setShowGuide] = useState(true);

  useEffect(() => {
    try {
      if (window.localStorage.getItem("bitstockz.guide.dismissed") === "1") {
        setShowGuide(false);
      }
    } catch {
      // Ignore storage errors
    }
  }, []);

  const dismissGuide = () => {
    setShowGuide(false);
    try {
      window.localStorage.setItem("bitstockz.guide.dismissed", "1");
    } catch {
      // Ignore storage errors
    }
  };

  if (loading && !dashboard) return <HomeSkeleton />;

  const ov = dashboard?.overview ?? null;
  const primary = ov?.benchmarks?.[0] ?? null;
  const otherBenchmarks = ov?.benchmarks?.slice(1, 4) ?? [];
  const primaryTone = toneOf(primary?.change_pct);
  const breadth = ov ? Math.min(100, Math.max(0, ov.breadth_advancing_pct)) : null;

  const updatedIso = lastUpdated ?? ov?.last_successful_update ?? null;
  const effectiveFreshness = freshnessStatus ?? ov?.freshness_status ?? "UNAVAILABLE";
  const freshLabel = FRESHNESS_LABEL[effectiveFreshness] ?? effectiveFreshness;

  const paperDataPresent = hasSavedPaperTestData(forwardTest);
  const frozenCfg = (forwardTest?.frozen_config as Record<string, unknown> | undefined) ?? null;
  const frozenParams = (frozenCfg?.parameters as Record<string, unknown> | undefined) ?? null;
  const durationDays = Number(frozenCfg?.forward_test_duration_days ?? 90);
  const runHistory = Array.isArray(forwardTest?.run_history)
    ? (forwardTest.run_history as Record<string, unknown>[])
    : [];
  const daysCompleted = runHistory.length;
  const completedTrades = Number(forwardTest?.completed_trades ?? 0);
  const pendingOrders = Number(forwardTest?.pending_orders_count ?? 0);
  const openPositions = Number(forwardTest?.open_positions_count ?? 0);
  const blockedSplits = Number(forwardTest?.blocked_split_signals_count ?? 0);
  const manualReviews = Number(forwardTest?.manual_review_flags_count ?? 0);

  const pgOffline = health !== null && !health.postgres.healthy;
  const feedWarnings = ov?.failed_provider_warnings ?? [];

  // Build "What needs your attention" honestly from real data only.
  const attentionItems: {
    id: string;
    tone: "warn" | "info" | "ok";
    icon: typeof AlertTriangle;
    title: string;
    detail: string;
    actionLabel?: string;
    onAction?: () => void;
  }[] = [];

  if (!dashboard) {
    attentionItems.push({
      id: "overview-offline",
      tone: "warn",
      icon: RefreshCw,
      title: "Market overview couldn't be loaded",
      detail: "Make sure the local backend server is running, then click Refresh to try again.",
      actionLabel: "Retry",
      onAction: onRefresh,
    });
  }

  if (!paperDataPresent) {
    attentionItems.push({
      id: "paper-missing",
      tone: "warn",
      icon: ClipboardCheck,
      title: "Paper-test data not available on this computer",
      detail:
        "No saved V3 paper-test history or orders were found here. Nothing was reset or started automatically.",
      actionLabel: "Open Paper Test",
      onAction: () => onNavigateTab("portfolio"),
    });
  } else if (pendingOrders > 0) {
    attentionItems.push({
      id: "pending-orders",
      tone: "info",
      icon: ClipboardCheck,
      title: `${pendingOrders} paper-test order${pendingOrders === 1 ? "" : "s"} waiting for next open`,
      detail: "These are simulated orders scheduled under the frozen V3 rules. No real money is used.",
      actionLabel: "Review",
      onAction: () => onNavigateTab("portfolio"),
    });
  }

  if (blockedSplits > 0 || manualReviews > 0) {
    attentionItems.push({
      id: "flags",
      tone: "warn",
      icon: AlertTriangle,
      title: "Price checks need review",
      detail: `${blockedSplits} split/bonus check${blockedSplits === 1 ? "" : "s"} blocked and ${manualReviews} large-move review flag${manualReviews === 1 ? "" : "s"} recorded.`,
      actionLabel: "View flags",
      onAction: () => onNavigateTab("portfolio"),
    });
  }

  if (pgOffline) {
    attentionItems.push({
      id: "db-offline",
      tone: "info",
      icon: Database,
      title: "Local database isn't connected",
      detail:
        "The app is running on saved local files. Some older history views may be limited until the database connection is fixed.",
      actionLabel: "Check status",
      onAction: () => onNavigateTab("monitoring"),
    });
  }

  if (feedWarnings.length > 0) {
    attentionItems.push({
      id: "feed-warn",
      tone: "warn",
      icon: AlertTriangle,
      title: "Some market feeds returned warnings",
      detail: "Showing the most recent saved prices while one or more external feeds are delayed or unavailable.",
    });
  }

  if (unackAlertsCount > 0) {
    attentionItems.push({
      id: "alerts",
      tone: "info",
      icon: Bell,
      title: `${unackAlertsCount > 99 ? "99+" : unackAlertsCount} unread alerts`,
      detail: "Automated scan and monitoring notes are waiting in Advanced → Monitoring & alerts.",
      actionLabel: "Open alerts",
      onAction: () => onNavigateTab("monitoring"),
    });
  }

  if (attentionItems.length === 0) {
    attentionItems.push({
      id: "all-calm",
      tone: "ok",
      icon: CheckCircle2,
      title: "Nothing urgent right now",
      detail: "No pending warnings or blocked checks. You can browse Ideas or inspect any Stock.",
    });
  }

  const sortedSectors = [...(ov?.sector_performance ?? [])].sort(
    (a, b) => (b.change_pct ?? -999) - (a.change_pct ?? -999)
  );
  const topSectors = sortedSectors.slice(0, 3);
  const bottomSectors = sortedSectors.slice(-3).reverse();

  return (
    <div className="space-y-4">
      <ProvisionalBanner onOpenPaperTest={() => onNavigateTab("portfolio")} />

      {/* First-visit guide */}
      {showGuide && (
        <section className="card-soft p-4 sm:p-5">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <span className="mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/15 text-accent">
                <Sparkles className="h-4 w-4" aria-hidden="true" />
              </span>
              <div>
                <h2 className="text-sm font-semibold text-ink">New here? How to read this app</h2>
                <p className="mt-0.5 text-xs text-ink-3">
                  Tap or hover any <span className="font-semibold text-ink-2">?</span> icon for a plain-English meaning.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={dismissGuide}
              aria-label="Hide first-visit guide"
              className="rounded-md p-1 text-ink-3 transition-colors hover:bg-raised hover:text-ink"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <div className="mt-3 grid gap-2.5 sm:grid-cols-3">
            <div className="flex items-start gap-2.5 rounded-lg border border-line bg-canvas/50 p-3">
              <Compass className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">1. Check the trend first</div>
                <p className="mt-0.5 text-ink-2">
                  The V3 strategy only takes a <strong className="font-medium text-ink">paper-test buy</strong> when the broad market is healthy.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab("screener")}
              className="card-hover flex items-start gap-2.5 rounded-lg border border-line bg-canvas/50 p-3 text-left"
            >
              <Sparkles className="mt-0.5 h-4 w-4 shrink-0 text-gain" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">2. Browse Ideas &amp; Stock</div>
                <p className="mt-0.5 text-ink-2">
                  Read each card&apos;s plain-English reason, entry, exit rule, and data timestamp.
                </p>
              </div>
            </button>
            <button
              type="button"
              onClick={() => onNavigateTab("portfolio")}
              className="card-hover flex items-start gap-2.5 rounded-lg border border-line bg-canvas/50 p-3 text-left"
            >
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-warn" aria-hidden="true" />
              <div className="text-xs">
                <div className="font-semibold text-ink">3. Paper test only</div>
                <p className="mt-0.5 text-ink-2">
                  Track results in Paper Test before trusting any strategy. No real money is used.
                </p>
              </div>
            </button>
          </div>
        </section>
      )}

      {/* Top row: Market trend today + Paper-test status */}
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Market trend today */}
        <Card
          title="Market trend today"
          aside={
            <span>
              {freshLabel}
              {updatedIso ? ` · ${fmtDateTime(updatedIso)} IST` : ""}
            </span>
          }
        >
          {ov ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <div className="text-xs text-ink-3">
                    {primary?.name ?? "Market benchmark"} · {humanize(ov.market_status)}
                  </div>
                  <div className="mt-1 flex flex-wrap items-baseline gap-2.5">
                    <span className="num text-3xl font-semibold tracking-tight text-ink">
                      {primary?.last_price ? fmtIndex(primary.last_price) : "—"}
                    </span>
                    <span className={`num text-sm font-semibold ${toneText[primaryTone]}`}>
                      {toneArrow(primary?.change_pct)} {fmtPct(primary?.change_pct)}
                    </span>
                  </div>
                </div>
                <span className="rounded-full border border-line bg-raised px-3 py-1 text-xs font-medium text-ink">
                  {friendlyRegime(ov.regime)}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-lg border border-line bg-canvas/50 p-3">
                  <div className="flex items-center gap-1 text-xs text-ink-3">
                    Market fear (VIX)
                    <TermTip term={GLOSSARY.vix.term} text={GLOSSARY.vix.plain} />
                  </div>
                  <div className="num mt-0.5 text-base font-semibold text-ink">
                    {ov.india_vix !== null ? ov.india_vix.toFixed(1) : "—"}
                  </div>
                  <div className="text-xs text-ink-2">{friendlyVixLabel(ov.india_vix)}</div>
                </div>
                <div className="rounded-lg border border-line bg-canvas/50 p-3">
                  <div className="flex items-center gap-1 text-xs text-ink-3">
                    Rising stocks
                    <TermTip term={GLOSSARY.breadth.term} text={GLOSSARY.breadth.plain} />
                  </div>
                  <div className="num mt-0.5 text-base font-semibold text-ink">
                    {breadth !== null ? `${breadth.toFixed(0)}%` : "—"}
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-loss/25">
                    <div
                      className="h-full rounded-full bg-gain"
                      style={{ width: `${breadth ?? 0}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line/60 pt-2.5 text-xs text-ink-3">
                <span>Session: {friendlySession(ov.ict_killzone)}</span>
                {isExpert && otherBenchmarks.length > 0 && (
                  <span className="num">
                    {otherBenchmarks
                      .map((b) => `${b.name} ${fmtPct(b.change_pct, 1)}`)
                      .join(" · ")}
                  </span>
                )}
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-line bg-canvas/50 px-4 py-6 text-center">
              <p className="text-sm font-medium text-ink">Market summary unavailable right now</p>
              <p className="mt-1 text-xs text-ink-3">
                We couldn&apos;t load today&apos;s index prices. Check the data server and try again.
              </p>
              <button
                type="button"
                onClick={onRefresh}
                className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-xs font-semibold text-white dark:text-[#0c1014]"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                Retry
              </button>
            </div>
          )}
        </Card>

        {/* Paper-test status (honest: never show zeros or ₹10 lakh when missing) */}
        <Card
          title="Paper-test status"
          badge={
            <span className="rounded-full bg-warn/15 px-2 py-0.5 text-[11px] font-semibold text-warn">
              {String(frozenCfg?.status ?? "PROVISIONAL")}
            </span>
          }
          aside={
            <span className="num">{String(frozenCfg?.strategy_id ?? "R_XSEC_RS_MONTHLY_V3")}</span>
          }
        >
          {!paperDataPresent ? (
            <div className="flex h-full min-h-[172px] flex-col items-start justify-center rounded-lg border border-dashed border-warn/40 bg-warn/5 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                <ClipboardCheck className="h-4 w-4 text-warn" aria-hidden="true" />
                Paper-test data not available on this computer
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-ink-2">
                No saved V3 paper-test log or orders were found in this copy of BitStockz. We don&apos;t show
                starting capital or trade counts as if a live test is running.
              </p>
              <div className="mt-3 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => onNavigateTab("portfolio")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-panel px-3 py-1.5 text-xs font-medium text-ink transition hover:border-accent/50"
                >
                  Open Paper Test
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-lg border border-line bg-canvas/50 p-3">
                  <div className="text-xs text-ink-3">Days tested</div>
                  <div className="num mt-0.5 text-xl font-semibold text-ink">
                    {daysCompleted} / {durationDays}
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-raised">
                    <div
                      className="h-full rounded-full bg-accent"
                      style={{ width: `${Math.min(100, (daysCompleted / Math.max(1, durationDays)) * 100)}%` }}
                    />
                  </div>
                </div>
                <div className="rounded-lg border border-line bg-canvas/50 p-3">
                  <div className="text-xs text-ink-3">Completed trades</div>
                  <div className="num mt-0.5 text-xl font-semibold text-ink">
                    {completedTrades} / 30
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-raised">
                    <div
                      className="h-full rounded-full bg-gain"
                      style={{ width: `${Math.min(100, (completedTrades / 30) * 100)}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div>
                  <div className="text-ink-3">Balance</div>
                  <div className="num font-semibold text-ink">
                    {fmtRupeesCompact(Number(forwardTest?.current_capital_inr ?? 0))}
                  </div>
                </div>
                <div>
                  <div className="inline-flex items-center gap-1 text-ink-3">
                    Max drop
                    <TermTip term={GLOSSARY.drawdown.term} text={GLOSSARY.drawdown.plain} />
                  </div>
                  <div className="num font-semibold text-loss">
                    {Number(forwardTest?.max_drawdown_pct ?? 0).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-ink-3">Pending</div>
                  <div className="num font-semibold text-ink">{pendingOrders}</div>
                </div>
                <div>
                  <div className="text-ink-3">Open</div>
                  <div className="num font-semibold text-ink">{openPositions}</div>
                </div>
              </div>

              <button
                type="button"
                onClick={() => onNavigateTab("portfolio")}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-accent hover:underline"
              >
                View full Paper Test report
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </Card>
      </div>

      {/* What needs your attention */}
      <Card
        title="What needs your attention"
        aside={<span>{attentionItems.length} item{attentionItems.length === 1 ? "" : "s"}</span>}
      >
        <div className="space-y-2.5">
          {attentionItems.map((item) => (
            <AttentionItem key={item.id} {...item} />
          ))}
        </div>
      </Card>

      {/* Bottom row: Frozen V3 rules (Expert mode) or short link (Simple mode) + quick market sectors */}
      <div className="grid gap-4 lg:grid-cols-2">
        {isExpert ? (
          <Card
            title="Frozen V3 strategy rules"
            badge={
              <span className="rounded-full bg-raised px-2 py-0.5 text-[11px] text-ink-2">
                v{String(frozenCfg?.version ?? "—")}
              </span>
            }
            aside={<span>Read-only config</span>}
          >
            {frozenCfg && frozenParams ? (
              <div>
                <RuleRow
                  label="Stock group"
                  value={String(frozenCfg.universe ?? "—")}
                  tip={GLOSSARY.nifty500}
                />
                <RuleRow
                  label="Market filter"
                  value={String(frozenParams.benchmark_filter ?? "—")}
                  tip={GLOSSARY.sma200}
                />
                <RuleRow
                  label="Stock filter"
                  value={String(frozenParams.stock_filter ?? "—")}
                  tip={GLOSSARY.sma50}
                />
                <RuleRow
                  label="Review schedule"
                  value={`Every ${String(frozenParams.rebalance_days ?? "—")} trading days`}
                  tip={GLOSSARY.rebalance}
                />
                <RuleRow
                  label="Hold top stocks"
                  value={`Top ${String(frozenParams.top_n ?? "—")} (exit past rank ${String(frozenParams.exit_rank ?? "—")})`}
                  tip={GLOSSARY.relative_strength}
                />
                <RuleRow
                  label="Lookback period"
                  value={`${String(frozenParams.lookback ?? "—")} trading days`}
                />
                <RuleRow
                  label="Exit if market turns down"
                  value={frozenParams.exit_on_bear ? "Yes" : "No"}
                />
                <RuleRow
                  label="Order pricing"
                  value={humanize(String(frozenParams.execution ?? "—"))}
                  tip={GLOSSARY.next_bar_open}
                />
                <RuleRow
                  label="Cost model"
                  value={humanize(String(frozenParams.cost_mode ?? "—"))}
                  tip={GLOSSARY.delivery_costs}
                />
                <p className="mt-2.5 text-[11px] text-ink-3">
                  Paper-test buy signals follow these frozen rules only. Auto-trading is{" "}
                  <strong className="font-medium text-ink-2">
                    {frozenCfg.auto_trading_enabled ? "ON" : "OFF"}
                  </strong>
                  .
                </p>
              </div>
            ) : (
              <p className="text-xs text-ink-3">
                Couldn&apos;t load the frozen V3 config from the local server. No rules are guessed here.
              </p>
            )}
          </Card>
        ) : (
          <Card title="How this strategy works">
            <p className="text-xs leading-relaxed text-ink-2">
              The V3 strategy runs as a frozen 90-day paper test with strict rules and no real money.
              See the full rule checklist and test status in Paper Test.
            </p>
            <button
              type="button"
              onClick={() => onNavigateTab("portfolio")}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-line bg-panel px-3 py-1.5 text-xs font-medium text-accent transition hover:border-accent/50"
            >
              How this strategy works
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </Card>
        )}

        <Card
          title="Sectors moving today"
          aside={
            <button
              type="button"
              onClick={() => onNavigateTab("screener")}
              className="font-medium text-accent hover:underline"
            >
              Browse Ideas →
            </button>
          }
        >
          {sortedSectors.length === 0 ? (
            <p className="text-xs text-ink-3">
              Sector movement data isn&apos;t available right now. Check back after refreshing.
            </p>
          ) : (
            <div className="space-y-3">
              <div>
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-ink-3">
                  Strongest
                </div>
                <div className="space-y-1.5">
                  {topSectors.map((sec) => (
                    <div key={`top-${sec.sector}`} className="flex items-center justify-between text-xs">
                      <span className="truncate text-ink">{sec.sector}</span>
                      <span className={`num font-medium ${toneText[toneOf(sec.change_pct)]}`}>
                        {toneArrow(sec.change_pct)} {fmtPct(sec.change_pct)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
              <div className="border-t border-line/60 pt-2.5">
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-ink-3">
                  Weakest
                </div>
                <div className="space-y-1.5">
                  {bottomSectors.map((sec) => (
                    <div key={`bot-${sec.sector}`} className="flex items-center justify-between text-xs">
                      <span className="truncate text-ink">{sec.sector}</span>
                      <span className={`num font-medium ${toneText[toneOf(sec.change_pct)]}`}>
                        {toneArrow(sec.change_pct)} {fmtPct(sec.change_pct)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
