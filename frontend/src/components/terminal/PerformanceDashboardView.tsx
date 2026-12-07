"use client";

import { useEffect, useState } from "react";
import { quantApi } from "@/lib/api";
import type {
  HorizonType,
  OptunaOptimizeResponse,
  PerformanceMetricsBlock,
  PerformanceSummaryResponse,
  ValidationReportResponse,
} from "@/types/market";

interface PerformanceDashboardViewProps {
  performance: PerformanceSummaryResponse | null;
  symbol: string;
  exchange?: string;
  horizon: HorizonType;
  loading: boolean;
  onReload: (symbol: string, horizon: HorizonType) => void;
}

const VALIDATION_TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk"];

function MetricsGrid({ block, accentClass }: { block: PerformanceMetricsBlock; accentClass: string }) {
  const kpis = [
    { label: "Win Rate", val: `${block.win_rate_pct.toFixed(2)}%` },
    { label: "Profit Factor", val: block.profit_factor.toFixed(2) },
    { label: "Expectancy", val: `${block.expectancy_pct >= 0 ? "+" : ""}${block.expectancy_pct.toFixed(2)}%` },
    { label: "Max Drawdown", val: `${block.max_drawdown_pct.toFixed(2)}%` },
    { label: "Avg Win / Loss", val: `+${(block.avg_winning_trade_pct ?? block.avg_return_pct).toFixed(2)}% / -${block.avg_loss_pct.toFixed(2)}%` },
    { label: "Sharpe / Sortino", val: `${block.sharpe_ratio.toFixed(2)} / ${block.sortino_ratio.toFixed(2)}` },
    { label: "Calmar Ratio", val: (block.calmar_ratio ?? 0).toFixed(2) },
    { label: "Consec Losses / Hold", val: `${block.max_consecutive_losses ?? 0} / ${(block.avg_holding_bars ?? 0).toFixed(1)}b` },
    { label: "Gross vs Net Ret", val: `${(block.gross_return_pct ?? block.total_return_pct).toFixed(2)}% → ${block.total_return_pct.toFixed(2)}%` },
    { label: "Execution Costs", val: `₹${(block.total_execution_costs_inr ?? 0).toLocaleString("en-IN", { maximumFractionDigits: 0 })}` },
    { label: "Independent Trades", val: String(block.independent_trades ?? block.total_trades) },
    { label: "Gap-Through Stops", val: String(block.gap_through_stop_count ?? 0) },
  ];

  const costEntries = Object.entries(block.cost_breakdown || {}).filter(([k]) => k !== "total_cost_inr");

  return (
    <div className="space-y-3 rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
        <div>
          <h3 className={`text-xs font-semibold uppercase tracking-wider ${accentClass}`}>
            {block.source_label}
          </h3>
          <p className="text-[11px] text-slate-500">{block.note}</p>
        </div>
        <div className="flex items-center gap-2 font-mono text-[11px]">
          <span className="rounded bg-slate-900 px-2 py-0.5 text-slate-300">
            Trades: {block.total_trades}
          </span>
          {block.bars_evaluated > 0 && (
            <span className="rounded bg-slate-900 px-2 py-0.5 text-slate-400">
              Bars: {block.bars_evaluated}
            </span>
          )}
          <span
            className={`rounded px-2 py-0.5 font-semibold ${
              block.total_return_pct >= 0
                ? "bg-emerald-500/15 text-emerald-300"
                : "bg-rose-500/15 text-rose-300"
            }`}
          >
            Net {block.total_return_pct >= 0 ? "+" : ""}
            {block.total_return_pct.toFixed(2)}%
          </span>
        </div>
      </div>

      {/* 12 Core Quantitative Metrics */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-6">
        {kpis.map((k) => (
          <div key={k.label} className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
            <div className="text-[9px] uppercase text-slate-500">{k.label}</div>
            <div className="mt-0.5 font-mono text-xs font-semibold tabular-nums text-slate-100">
              {k.val}
            </div>
          </div>
        ))}
      </div>

      {/* Indian Statutory & Execution Friction Cost Breakdown */}
      {costEntries.length > 0 && (
        <div className="flex flex-wrap gap-2 rounded border border-slate-800 bg-[#0b0f17] px-3 py-2 font-mono text-[10px] text-slate-400">
          <span className="font-sans font-semibold text-amber-300">Cost Breakdown:</span>
          {costEntries.map(([k, v]) => (
            <span key={k}>
              {k.replace("_inr", "").replaceAll("_", " ")}: <span className="text-slate-200">₹{Number(v).toFixed(0)}</span>
            </span>
          ))}
        </div>
      )}

      {/* Monthly, Strategy-Wise, Regime Breakdowns */}
      <div className="grid grid-cols-1 gap-3 xl:grid-cols-3">
        <div className="rounded border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Monthly Performance
          </div>
          {block.monthly_performance.length === 0 ? (
            <div className="py-4 text-center text-[11px] text-slate-500">No monthly data</div>
          ) : (
            <div className="max-h-48 overflow-y-auto">
              <table className="w-full font-mono text-[10px] tabular-nums">
                <thead className="border-b border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-1 text-left">Month</th>
                    <th className="py-1 text-right">Tr</th>
                    <th className="py-1 text-right">Win%</th>
                    <th className="py-1 text-right">Ret%</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {block.monthly_performance.map((m) => (
                    <tr key={m.month}>
                      <td className="py-1 text-slate-300">{m.month}</td>
                      <td className="py-1 text-right text-slate-400">{m.trades}</td>
                      <td className="py-1 text-right text-slate-200">{m.win_rate_pct.toFixed(0)}%</td>
                      <td className={`py-1 text-right ${m.return_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                        {m.return_pct >= 0 ? "+" : ""}
                        {m.return_pct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="rounded border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Strategy-Wise Performance
          </div>
          {block.strategy_performance.length === 0 ? (
            <div className="py-4 text-center text-[11px] text-slate-500">No strategy trades</div>
          ) : (
            <div className="max-h-48 overflow-y-auto">
              <table className="w-full font-mono text-[10px] tabular-nums">
                <thead className="border-b border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-1 text-left">Strategy</th>
                    <th className="py-1 text-right">Tr</th>
                    <th className="py-1 text-right">Win%</th>
                    <th className="py-1 text-right">PF</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {block.strategy_performance.map((s) => (
                    <tr key={s.strategy_name}>
                      <td className="max-w-[130px] truncate py-1 font-sans text-slate-300" title={s.strategy_name}>
                        {s.strategy_name}
                      </td>
                      <td className="py-1 text-right text-slate-400">{s.trades}</td>
                      <td className="py-1 text-right text-slate-200">{s.win_rate_pct.toFixed(0)}%</td>
                      <td className="py-1 text-right text-sky-300">{s.profit_factor.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="rounded border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Performance by Market Regime
          </div>
          {block.regime_performance.length === 0 ? (
            <div className="py-4 text-center text-[11px] text-slate-500">No regime trades</div>
          ) : (
            <div className="max-h-48 overflow-y-auto">
              <table className="w-full font-mono text-[10px] tabular-nums">
                <thead className="border-b border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-1 text-left">Regime</th>
                    <th className="py-1 text-right">Tr</th>
                    <th className="py-1 text-right">Win%</th>
                    <th className="py-1 text-right">Avg%</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {block.regime_performance.map((r) => (
                    <tr key={r.regime}>
                      <td className="max-w-[130px] truncate py-1 text-slate-300" title={r.regime}>
                        {r.regime}
                      </td>
                      <td className="py-1 text-right text-slate-400">{r.trades}</td>
                      <td className="py-1 text-right text-slate-200">{r.win_rate_pct.toFixed(0)}%</td>
                      <td className={`py-1 text-right ${r.avg_return_pct >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                        {r.avg_return_pct >= 0 ? "+" : ""}
                        {r.avg_return_pct.toFixed(2)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function PerformanceDashboardView({
  performance,
  symbol,
  exchange = "NSE",
  horizon,
  loading,
  onReload,
}: PerformanceDashboardViewProps) {
  const [valTimeframe, setValTimeframe] = useState("1d");
  const [strategyList, setStrategyList] = useState<string[]>([]);
  const [selectedStrategy, setSelectedStrategy] = useState("");
  const [minExpectancy, setMinExpectancy] = useState(0.05);
  const [maxDdCap, setMaxDdCap] = useState(18.0);
  const [minTrades, setMinTrades] = useState(12);
  const [slippageBps, setSlippageBps] = useState(3.0);

  const [valReport, setValReport] = useState<ValidationReportResponse | null>(null);
  const [optReport, setOptReport] = useState<OptunaOptimizeResponse | null>(null);
  const [runningVal, setRunningVal] = useState(false);
  const [runningOpt, setRunningOpt] = useState(false);
  const [labError, setLabError] = useState<string | null>(null);

  useEffect(() => {
    quantApi
      .getStrategyCatalog()
      .then((cat) => {
        const list = (cat.horizons[horizon] || []).map((s) => s.strategy_name);
        setStrategyList(list);
        if (list.length > 0) setSelectedStrategy(list[0]);
      })
      .catch(() => {});
  }, [horizon]);

  const handleRunValidation = async () => {
    setRunningVal(true);
    setLabError(null);
    try {
      const res = await quantApi.validateStrategy({
        symbol,
        exchange,
        horizon,
        timeframe: valTimeframe,
        strategy_name: selectedStrategy || undefined,
        min_net_expectancy_pct: minExpectancy,
        max_drawdown_pct: maxDdCap,
        min_independent_trades: minTrades,
        base_slippage_bps: slippageBps,
      });
      setValReport(res);
    } catch (err) {
      setLabError(err instanceof Error ? err.message : "Validation run failed");
    } finally {
      setRunningVal(false);
    }
  };

  const handleRunOptimize = async () => {
    setRunningOpt(true);
    setLabError(null);
    try {
      const res = await quantApi.optimizeStrategy({
        symbol,
        exchange,
        horizon,
        timeframe: valTimeframe,
        strategy_name: selectedStrategy || undefined,
        min_net_expectancy_pct: minExpectancy,
        max_drawdown_pct: maxDdCap,
        min_independent_trades: minTrades,
        base_slippage_bps: slippageBps,
        n_trials: 16,
      });
      setOptReport(res);
    } catch (err) {
      setLabError(err instanceof Error ? err.message : "Optuna optimization failed");
    } finally {
      setRunningOpt(false);
    }
  };

  const cmp = performance?.live_vs_backtest_comparison as Record<string, unknown> | undefined;

  return (
    <div className="space-y-4">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#0f1623] px-4 py-2.5">
        <div>
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Performance, Statistical Validation &amp; Optuna Optimization Lab
          </h2>
          <p className="text-[11px] text-slate-500">
            Walk-forward execution includes Indian statutory costs, slippage, impact &amp; gap-through-stop fills. Strategies failing acceptance rules are explicitly rejected.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onReload(symbol, horizon)}
          disabled={loading}
          className="rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1 text-xs text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
        >
          {loading ? "Running Walk-Forward..." : `Re-Evaluate ${symbol} (${horizon})`}
        </button>
      </div>

      {/* Live vs Backtest Expectation Comparison */}
      {cmp && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-[#0f1623] px-4 py-2 text-xs">
          <div className="flex items-center gap-2">
            <span className="font-semibold uppercase text-slate-300">Live vs Backtest Tracking:</span>
            <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-sky-300">
              {String(cmp.status || "NO_LIVE_PAPER_TRADES")}
            </span>
          </div>
          <span className="text-[11px] text-slate-400">{String(cmp.note || "")}</span>
        </div>
      )}

      {/* Strategy Acceptance, Purged CV, Monte Carlo & Optuna Lab */}
      <div className="space-y-3 rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-amber-300">
              Strategy Validation, Acceptance Rules &amp; Optuna Walk-Forward
            </h3>
            <p className="text-[11px] text-slate-500">
              Configurable minimum statistical thresholds (never ranked by win rate alone, never randomly split)
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleRunValidation}
              disabled={runningVal}
              className="rounded border border-emerald-500/40 bg-emerald-500/15 px-3 py-1 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
            >
              {runningVal ? "Validating..." : "Run Purged CV, MC & Acceptance Audit"}
            </button>
            <button
              type="button"
              onClick={handleRunOptimize}
              disabled={runningOpt}
              className="rounded border border-amber-500/40 bg-amber-500/15 px-3 py-1 text-xs font-medium text-amber-300 hover:bg-amber-500/25 disabled:opacity-40"
            >
              {runningOpt ? "Optimizing (Optuna)..." : "Run Optuna Walk-Forward Optimize"}
            </button>
          </div>
        </div>

        {/* Configurable Validation Controls */}
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Strategy
            <select
              value={selectedStrategy}
              onChange={(e) => setSelectedStrategy(e.target.value)}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            >
              {strategyList.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Timeframe
            <select
              value={valTimeframe}
              onChange={(e) => setValTimeframe(e.target.value)}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            >
              {VALIDATION_TIMEFRAMES.map((tf) => (
                <option key={tf} value={tf}>
                  {tf}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Min Expectancy (%)
            <input
              type="number"
              step={0.05}
              value={minExpectancy}
              onChange={(e) => setMinExpectancy(Number(e.target.value) || 0)}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Max Drawdown Cap (%)
            <input
              type="number"
              step={1}
              value={maxDdCap}
              onChange={(e) => setMaxDdCap(Number(e.target.value) || 15)}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Min Indep. Trades
            <input
              type="number"
              step={1}
              value={minTrades}
              onChange={(e) => setMinTrades(Math.max(1, Number(e.target.value) || 5))}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            />
          </label>
          <label className="flex flex-col gap-0.5 text-[10px] text-slate-400">
            Base Slippage (bps)
            <input
              type="number"
              step={0.5}
              value={slippageBps}
              onChange={(e) => setSlippageBps(Math.max(0, Number(e.target.value) || 0))}
              className="rounded border border-slate-700 bg-[#0b0f17] px-2 py-1 font-mono text-[11px] text-slate-200"
            />
          </label>
        </div>

        {labError && (
          <div className="rounded border border-rose-500/30 bg-rose-500/10 p-2 text-xs text-rose-300">
            {labError}
          </div>
        )}

        {/* Validation Report Display */}
        {valReport && (
          <div className="space-y-3 border-t border-slate-800 pt-3">
            {/* Explicit Strategy Acceptance Verdict */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-[#0b0f17] p-3">
              <div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs font-bold text-slate-100">
                    {valReport.strategy_name}
                  </span>
                  <span
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] font-bold ${
                      valReport.acceptance_report.accepted
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {valReport.acceptance_report.validation_status}
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">
                    Validation Score: {valReport.acceptance_report.composite_validation_score}/100
                  </span>
                </div>
                <div className="mt-1 text-[10px] text-slate-400">
                  {valReport.probability_calibration_summary} · Paper Alignment:{" "}
                  <span className="font-mono text-slate-200">
                    {valReport.acceptance_report.paper_alignment_status}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap gap-1 font-mono text-[9px]">
                {Object.entries(valReport.bias_audit).map(([k, ok]) => {
                  const isGood =
                    k === "random_split_used" || k === "static_constituent_universe_warning"
                      ? !ok
                      : Boolean(ok);
                  return (
                    <span
                      key={k}
                      className={`rounded border px-1.5 py-0.5 ${
                        isGood
                          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                          : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                      }`}
                    >
                      {isGood ? "✓" : "⚠"} {k.replaceAll("_", " ")}: {String(ok)}
                    </span>
                  );
                })}
              </div>
            </div>

            {/* Passed vs Failed Rules */}
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
              <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
                <div className="mb-1 text-[10px] font-semibold uppercase text-rose-300">
                  Failed Acceptance Rules ({valReport.acceptance_report.failed_rules.length})
                </div>
                {valReport.acceptance_report.failed_rules.length === 0 ? (
                  <div className="text-emerald-400">All statistical acceptance rules passed.</div>
                ) : (
                  <ul className="space-y-1 text-rose-300">
                    {valReport.acceptance_report.failed_rules.map((r, idx) => (
                      <li key={idx}>✗ {r}</li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
                <div className="mb-1 text-[10px] font-semibold uppercase text-emerald-300">
                  Passed Acceptance Rules ({valReport.acceptance_report.passed_rules.length})
                </div>
                <ul className="space-y-1 text-emerald-300">
                  {valReport.acceptance_report.passed_rules.map((r, idx) => (
                    <li key={idx}>✓ {r}</li>
                  ))}
                </ul>
              </div>
            </div>

            {/* Chronological Split, Purged CV, Monte Carlo & Sensitivity */}
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 font-mono text-[11px]">
                <div className="mb-1.5 font-sans text-[10px] font-semibold uppercase text-sky-300">
                  Chronological Split &amp; Purged CV ({valReport.walk_forward_purged_cv.folds_count} folds)
                </div>
                <div>IS Ret: {valReport.chronological_split.in_sample.net_return_pct}%</div>
                <div>OOS Ret: {valReport.chronological_split.out_of_sample.net_return_pct}%</div>
                <div>WF Agg OOS Ret: {valReport.walk_forward_purged_cv.aggregate_oos.net_return_pct}%</div>
                <div className="text-slate-400">
                  Purged/Embargo Bars: {valReport.walk_forward_purged_cv.total_purged_embargo_bars}
                </div>
              </div>

              <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 font-mono text-[11px]">
                <div className="mb-1.5 font-sans text-[10px] font-semibold uppercase text-amber-300">
                  Monte Carlo ({valReport.monte_carlo.simulations} runs)
                </div>
                <div>p5 / p50 / p95 Ret: {valReport.monte_carlo.p5_return_pct}% / {valReport.monte_carlo.p50_return_pct}% / {valReport.monte_carlo.p95_return_pct}%</div>
                <div>p95 Max Drawdown: {valReport.monte_carlo.p95_max_drawdown_pct}%</div>
                <div>P(Positive Return): {(valReport.monte_carlo.prob_positive_profit * 100).toFixed(1)}%</div>
              </div>

              <div className="rounded border border-slate-800 bg-[#0b0f17] p-3 font-mono text-[11px]">
                <div className="mb-1.5 font-sans text-[10px] font-semibold uppercase text-emerald-300">
                  Parameter Sensitivity &amp; Cross-Stock
                </div>
                <div>
                  Stability: {valReport.parameter_sensitivity.positive_grid_points}/{valReport.parameter_sensitivity.grid_points} positive ({(valReport.parameter_sensitivity.stability_ratio * 100).toFixed(0)}%)
                </div>
                <div className="mt-1 text-[10px] text-slate-400">
                  Stocks: {valReport.stock_performance.map((s) => `${s.symbol}:${s.net_return_pct}%`).join(" · ")}
                </div>
                <div className="text-[10px] text-slate-400">
                  Sectors: {valReport.sector_performance.map((s) => `${s.sector}:${s.avg_net_return_pct}%`).join(" · ")}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Optuna Optimization Output */}
        {optReport && (
          <div className="rounded border border-amber-500/30 bg-[#0b0f17] p-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="font-mono font-bold text-amber-300">
                  Optuna Optimization ({optReport.trials_run ?? 0} trials)
                </span>
                <span
                  className={`rounded border px-2 py-0.5 font-mono text-[10px] font-bold ${
                    optReport.auto_deploy_approved
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                      : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                  }`}
                >
                  {optReport.auto_deploy_approved ? "AUTO-DEPLOY APPROVED" : "AUTO-DEPLOY BLOCKED"}
                </span>
              </div>
              {optReport.best_params && (
                <span className="font-mono text-[11px] text-slate-300">
                  Best IS Params: ATR×{optReport.best_params.atr_stop_mult} · Target {optReport.best_params.target_return_pct}% · Hold {optReport.best_params.max_holding_bars}b
                </span>
              )}
            </div>
            <div className="mt-1.5 font-mono text-[11px] text-slate-400">
              IS Return: {optReport.in_sample?.net_return_pct ?? 0}% (PF {optReport.in_sample?.profit_factor ?? 0}) · OOS Return: {optReport.out_of_sample?.net_return_pct ?? 0}% (PF {optReport.out_of_sample?.profit_factor ?? 0})
            </div>
            <div className="mt-1 text-[11px] text-amber-200">{optReport.deployment_gate_reason}</div>
          </div>
        )}
      </div>

      {/* Backtested vs Live Paper Trading Panels */}
      {loading && !performance ? (
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-400">
          Computing Sharpe, Sortino, Calmar, Expectancy, Costs, Monthly, Strategy &amp; Regime metrics...
        </div>
      ) : performance ? (
        <div className="space-y-4">
          <MetricsGrid block={performance.backtested} accentClass="text-sky-300" />
          <MetricsGrid block={performance.paper_trading} accentClass="text-emerald-300" />
        </div>
      ) : (
        <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-500">
          Unable to load performance summary.
        </div>
      )}
    </div>
  );
}
