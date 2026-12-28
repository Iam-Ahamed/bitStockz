"use client";

import { useState, type ReactNode } from "react";
import {
  AlertTriangle,
  Bookmark,
  ClipboardCheck,
  Info,
  ShieldCheck,
} from "lucide-react";
import type { PortfolioSummaryResponse } from "@/types/market";
import { fmtPct, fmtRupeesCompact, humanize } from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import { PortfolioWatchlistView } from "./PortfolioWatchlistView";
import { TermTip } from "./TermTip";

interface PaperTestViewProps {
  forwardTest?: Record<string, unknown> | null;
  portfolio: PortfolioSummaryResponse | null;
  loadingPortfolio: boolean;
  onSelectStock: (symbol: string, exchange: string) => void;
  onCreateWatchlist: (name: string) => Promise<void> | void;
  onDeleteWatchlist?: (watchlistId: string) => Promise<void> | void;
  onAddStock: (watchlistId: string, symbol: string, exchange: string) => Promise<void> | void;
  onRemoveStock: (watchlistId: string, symbol: string, exchange: string) => Promise<void> | void;
  onClosePaperTrade: (tradeId: string) => Promise<void> | void;
  onEvaluateOpenTrades?: () => Promise<void> | void;
  onOpenManualTrade: (payload: {
    symbol: string;
    exchange: string;
    side: "BUY" | "SELL";
    entry_price: number;
    quantity: number;
    stop_loss: number | null;
    target_1: number | null;
  }) => Promise<void> | void;
}

type PaperTabId = "v3" | "watchlists";

function hasSavedPaperTestData(ft: Record<string, unknown> | null | undefined): boolean {
  if (!ft) return false;
  const runHistory = Array.isArray(ft.run_history) ? ft.run_history : [];
  return (
    runHistory.length > 0 ||
    Number(ft.total_signals ?? 0) > 0 ||
    Number(ft.completed_trades ?? 0) > 0 ||
    Number(ft.open_positions_count ?? 0) > 0 ||
    Number(ft.pending_orders_count ?? 0) > 0
  );
}

function RuleRow({
  label,
  value,
  tip,
}: {
  label: string;
  value: string;
  tip?: { term: string; plain: string };
}) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/60 py-2 text-xs last:border-b-0">
      <span className="inline-flex items-center gap-1 text-ink-3">
        {label}
        {tip && <TermTip term={tip.term} text={tip.plain} />}
      </span>
      <span className="num text-right font-medium text-ink">{value}</span>
    </div>
  );
}

function BacktestCard({
  title,
  note,
  data,
}: {
  title: string;
  note: string;
  data: Record<string, unknown> | null;
}) {
  if (!data || Object.keys(data).length === 0) return null;
  const num = (v: unknown, suffix = "") =>
    typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(2)}${suffix}` : "—";

  return (
    <div className="rounded-xl border border-line bg-canvas/50 p-4">
      <div className="text-xs font-semibold text-ink">{title}</div>
      <div className="mt-0.5 text-[11px] text-ink-3">
        {note} · Window: <span className="num">{String(data.window ?? "—")}</span>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
        <div>
          <div className="text-ink-3">Trades</div>
          <div className="num font-semibold text-ink">{String(data.trades ?? "—")}</div>
        </div>
        <div>
          <div className="text-ink-3">Win rate</div>
          <div className="num font-semibold text-ink">{num(data.win_rate_pct, "%")}</div>
        </div>
        <div>
          <div className="text-ink-3">Net return</div>
          <div className="num font-semibold text-ink">
            {typeof data.net_return_pct === "number" ? fmtPct(data.net_return_pct) : "—"}
          </div>
        </div>
        <div>
          <div className="inline-flex items-center gap-1 text-ink-3">
            Max drop
            <TermTip term={GLOSSARY.drawdown.term} text={GLOSSARY.drawdown.plain} />
          </div>
          <div className="num font-semibold text-loss">{num(data.max_drawdown_pct, "%")}</div>
        </div>
      </div>
    </div>
  );
}

function SectionCard({
  title,
  badge,
  children,
}: {
  title: string;
  badge?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="card-soft p-4 sm:p-5">
      <header className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-semibold text-ink">{title}</h2>
          {badge}
        </div>
      </header>
      {children}
    </section>
  );
}

export function PaperTestView({
  forwardTest = null,
  portfolio,
  loadingPortfolio,
  onSelectStock,
  onCreateWatchlist,
  onDeleteWatchlist,
  onAddStock,
  onRemoveStock,
  onClosePaperTrade,
  onEvaluateOpenTrades,
  onOpenManualTrade,
}: PaperTestViewProps) {
  const [activeTab, setActiveTab] = useState<PaperTabId>("v3");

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
  const blockedSplits = Array.isArray(forwardTest?.blocked_split_signals)
    ? (forwardTest.blocked_split_signals as Record<string, unknown>[])
    : [];
  const manualFlags = Array.isArray(forwardTest?.manual_review_flags)
    ? (forwardTest.manual_review_flags as Record<string, unknown>[])
    : [];
  const btOos = (forwardTest?.backtest_expectations_oos as Record<string, unknown> | undefined) ?? null;
  const btTest = (forwardTest?.backtest_expectations_test as Record<string, unknown> | undefined) ?? null;
  const configCheck = (forwardTest?.config_verification as Record<string, unknown> | undefined) ?? null;

  return (
    <div className="space-y-4">
      {/* Sub-navigation: isolated V3 test vs personal watchlists/manual practice trades */}
      <div
        role="tablist"
        aria-label="Paper test sections"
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
          <span>V3 forward test (PROVISIONAL)</span>
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "watchlists"}
          onClick={() => setActiveTab("watchlists")}
          className={`flex flex-1 items-center justify-center gap-2 rounded-lg px-3 py-2 text-xs font-semibold transition-colors sm:flex-none sm:px-4 ${
            activeTab === "watchlists"
              ? "bg-raised text-ink ring-1 ring-line"
              : "text-ink-2 hover:bg-raised/60 hover:text-ink"
          }`}
        >
          <Bookmark className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
          <span>Personal watchlists &amp; practice trades</span>
        </button>
      </div>

      {/* ---------------- TAB 1: V3 FORWARD PAPER TEST ---------------- */}
      {activeTab === "v3" && (
        <div role="tabpanel" aria-label="V3 forward paper test" className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-warn/35 bg-warn/10 px-4 py-2.5 text-xs text-ink">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-warn/20 px-2 py-0.5 font-semibold text-warn">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                PROVISIONAL: paper testing only
              </span>
              <span className="text-ink-2">
                No real money. Auto-trading is <strong className="text-ink">OFF</strong>.
              </span>
              <TermTip term={GLOSSARY.paper_test.term} text={GLOSSARY.paper_test.plain} />
            </div>
            {configCheck && (
              <span
                className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                  configCheck.valid && !configCheck.drift_detected
                    ? "bg-gain/15 text-gain"
                    : "bg-loss/15 text-loss"
                }`}
              >
                {configCheck.valid && !configCheck.drift_detected
                  ? "Config verified (no drift)"
                  : "Config check failed"}
              </span>
            )}
          </div>

          {/* Progress & summary */}
          {!paperDataPresent ? (
            <SectionCard title="V3 paper-test progress">
              <div className="rounded-xl border border-dashed border-warn/40 bg-warn/5 p-5">
                <div className="flex items-center gap-2 text-sm font-semibold text-ink">
                  <ClipboardCheck className="h-5 w-5 text-warn" aria-hidden="true" />
                  Paper-test data not available on this computer
                </div>
                <p className="mt-2 max-w-2xl text-xs leading-relaxed text-ink-2">
                  The saved V3 forward-test log (`forward_test_state.json`) and 5-year history aren&apos;t
                  present in this copy of BitStockz. We don&apos;t display ₹10 lakh, zero trades, or a
                  Nifty 500 curve as if a test is running. Nothing was reset or started automatically.
                </p>
              </div>
            </SectionCard>
          ) : (
            <>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="card-soft p-4">
                  <div className="text-xs text-ink-3">Days tested</div>
                  <div className="num mt-1 text-2xl font-semibold text-ink">
                    {daysCompleted} / {durationDays}
                  </div>
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-raised">
                    <div
                      className="h-full rounded-full bg-accent"
                      style={{
                        width: `${Math.min(100, (daysCompleted / Math.max(1, durationDays)) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="card-soft p-4">
                  <div className="text-xs text-ink-3">Completed trades</div>
                  <div className="num mt-1 text-2xl font-semibold text-ink">
                    {completedTrades} / 30
                  </div>
                  <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-raised">
                    <div
                      className="h-full rounded-full bg-gain"
                      style={{ width: `${Math.min(100, (completedTrades / 30) * 100)}%` }}
                    />
                  </div>
                </div>

                <div className="card-soft p-4">
                  <div className="text-xs text-ink-3">Paper balance</div>
                  <div className="num mt-1 text-2xl font-semibold text-ink">
                    {fmtRupeesCompact(Number(forwardTest?.current_capital_inr ?? 0))}
                  </div>
                  <div className="mt-1 text-xs text-ink-3">
                    Pending: <span className="num text-ink">{pendingOrders}</span> · Open:{" "}
                    <span className="num text-ink">{openPositions}</span>
                  </div>
                </div>

                <div className="card-soft p-4">
                  <div className="inline-flex items-center gap-1 text-xs text-ink-3">
                    Max drawdown
                    <TermTip term={GLOSSARY.drawdown.term} text={GLOSSARY.drawdown.plain} />
                  </div>
                  <div className="num mt-1 text-2xl font-semibold text-loss">
                    {Number(forwardTest?.max_drawdown_pct ?? 0).toFixed(2)}%
                  </div>
                  <div className="mt-1 text-xs text-ink-3">
                    Profit factor: <span className="num text-ink">{Number(forwardTest?.profit_factor ?? 0).toFixed(2)}</span>
                  </div>
                </div>
              </div>

              {/* Honest note for detailed lists & Nifty 500 comparison not yet returned by API */}
              <div className="flex items-start gap-2.5 rounded-xl border border-line bg-panel p-4 text-xs text-ink-2">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
                <p className="leading-relaxed">
                  Detailed rows for <strong className="text-ink">pending orders</strong>,{" "}
                  <strong className="text-ink">open &amp; closed trades</strong>, and the{" "}
                  <strong className="text-ink">Nifty 500 comparison curve</strong> aren&apos;t returned by
                  the current summary API yet, so we don&apos;t show fabricated tables or charts here.
                </p>
              </div>
            </>
          )}

          {/* Safety flags (only shown if any exist) */}
          {(blockedSplits.length > 0 || manualFlags.length > 0) && (
            <SectionCard title="Price & corporate-action checks">
              <div className="space-y-2 text-xs text-ink-2">
                {blockedSplits.length > 0 && (
                  <div className="flex items-start gap-2 rounded-lg border border-warn/30 bg-warn/10 p-3">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warn" aria-hidden="true" />
                    <div>
                      <div className="font-semibold text-ink">
                        Blocked split/bonus checks ({blockedSplits.length})
                      </div>
                      <p className="mt-0.5">
                        Orders for these stocks were held back until split/bonus prices match official records.
                      </p>
                    </div>
                  </div>
                )}
                {manualFlags.length > 0 && (
                  <div className="rounded-lg border border-line bg-canvas/50 p-3">
                    <div className="font-semibold text-ink">
                      Manual review flags ({manualFlags.length})
                    </div>
                    <p className="mt-0.5 text-ink-3">
                      Unusually large price moves flagged for human inspection (exits are not blocked).
                    </p>
                  </div>
                )}
              </div>
            </SectionCard>
          )}

          {/* Full frozen V3 rules (linked from Home's "How this strategy works") */}
          <SectionCard
            title="How this strategy works (frozen V3 rules)"
            badge={
              <span className="rounded-full bg-raised px-2 py-0.5 text-[11px] text-ink-2">
                v{String(frozenCfg?.version ?? "—")}
              </span>
            }
          >
            {frozenCfg && frozenParams ? (
              <div>
                <RuleRow label="Strategy ID" value={String(frozenCfg.strategy_id ?? "—")} />
                <RuleRow
                  label="Stock group"
                  value={String(frozenCfg.universe ?? "—")}
                  tip={GLOSSARY.nifty500}
                />
                <RuleRow
                  label="Market trend filter"
                  value={String(frozenParams.benchmark_filter ?? "—")}
                  tip={GLOSSARY.sma200}
                />
                <RuleRow
                  label="Stock trend filter"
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
                <RuleRow
                  label="Cash rule"
                  value={humanize(String(frozenCfg.cash_constraint ?? "no_negative_cash"))}
                />
                <RuleRow
                  label="ML probabilities"
                  value={frozenCfg.ml_enabled ? "Enabled" : "Disabled (none shown)"}
                />
                <RuleRow
                  label="Auto-trading"
                  value={frozenCfg.auto_trading_enabled ? "ON" : "OFF (safe mode)"}
                  tip={GLOSSARY.auto_trading_off}
                />
              </div>
            ) : (
              <p className="text-xs text-ink-3">
                Couldn&apos;t load the frozen V3 config from the local server. No rules are guessed here.
              </p>
            )}
          </SectionCard>

          {/* Historical backtest reference */}
          {(btOos || btTest) && (
            <SectionCard title="Past backtest reference (not a guarantee)">
              <p className="mb-3 text-xs text-ink-3">
                These numbers are from past historical simulations, not live trading. The 90-day paper
                test checks whether real-world results look similar.
              </p>
              <div className="grid gap-3 lg:grid-cols-2">
                <BacktestCard
                  title="Out-of-sample combined (Val + Test)"
                  note="Historical simulation"
                  data={btOos}
                />
                <BacktestCard
                  title="Recent test period"
                  note="Previously inspected in Phase 3"
                  data={btTest}
                />
              </div>
            </SectionCard>
          )}
        </div>
      )}

      {/* ---------------- TAB 2: PERSONAL WATCHLISTS & MANUAL PRACTICE TRADES ---------------- */}
      {activeTab === "watchlists" && (
        <div role="tabpanel" aria-label="Personal watchlists and practice trades">
          <PortfolioWatchlistView
            portfolio={portfolio}
            loading={loadingPortfolio}
            onSelectStock={onSelectStock}
            onCreateWatchlist={onCreateWatchlist}
            onDeleteWatchlist={onDeleteWatchlist}
            onAddStock={onAddStock}
            onRemoveStock={onRemoveStock}
            onClosePaperTrade={onClosePaperTrade}
            onEvaluateOpenTrades={onEvaluateOpenTrades}
            onOpenManualTrade={onOpenManualTrade}
          />
        </div>
      )}
    </div>
  );
}
