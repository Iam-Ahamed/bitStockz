"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  FlaskConical,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Trophy,
  XCircle,
} from "lucide-react";
import { quantApi } from "@/lib/api";
import type {
  HorizonType,
  ResearchExperiment,
  ResearchLeaderboardRow,
  ResearchMetrics,
  ResearchOverview,
} from "@/types/market";

interface ResearchLabViewProps {
  onToast: (msg: string) => void;
}

const DEFAULT_SYMBOLS = "HDFCBANK,RELIANCE,ICICIBANK,INFY,SBIN,TCS,LT,ITC";

function pct(value: number | undefined | null, sign = true): string {
  if (value === undefined || value === null || Number.isNaN(value)) return "—";
  const s = sign && value > 0 ? "+" : "";
  return `${s}${value.toFixed(2)}%`;
}

function num(value: number | undefined | null, digits = 2): string {
  if (value === undefined || value === null || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

function statusPill(status: string): string {
  switch ((status || "").toUpperCase()) {
    case "CHAMPION":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "CHALLENGER":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "REJECTED":
      return "border-rose-500/40 bg-rose-500/15 text-rose-300";
    default:
      return "border-slate-600/50 bg-slate-700/20 text-slate-300";
  }
}

function karmaColor(value: number | undefined | null): string {
  if (value === undefined || value === null) return "text-slate-300";
  return value > 0 ? "text-emerald-400" : value < 0 ? "text-red-400" : "text-slate-300";
}

function fmtTs(ts?: string | null): string {
  if (!ts) return "—";
  try {
    return new Date(ts).toLocaleString();
  } catch {
    return ts;
  }
}

const METRIC_ROWS: { key: keyof ResearchMetrics; label: string; render: (v: number | undefined) => string }[] = [
  { key: "trades", label: "Trades", render: (v) => (v === undefined ? "—" : String(v)) },
  { key: "win_rate_pct", label: "Win rate", render: (v) => pct(v, false) },
  { key: "expectancy_pct", label: "Expectancy", render: (v) => pct(v) },
  { key: "profit_factor", label: "Profit factor", render: (v) => num(v) },
  { key: "net_return_pct", label: "Net return", render: (v) => pct(v) },
  { key: "max_drawdown_pct", label: "Max drawdown", render: (v) => pct(v, false) },
  { key: "sharpe_ratio", label: "Sharpe", render: (v) => num(v) },
  { key: "target_before_stop_pct", label: "Target-before-stop", render: (v) => pct(v, false) },
  { key: "avg_cost_bps", label: "Avg cost (bps)", render: (v) => num(v) },
  { key: "signal_frequency_per_100_bars", label: "Signals / 100 bars", render: (v) => num(v) },
];

export function ResearchLabView({ onToast }: ResearchLabViewProps) {
  const [overview, setOverview] = useState<ResearchOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [hypothesisId, setHypothesisId] = useState("");
  const [symbolsText, setSymbolsText] = useState(DEFAULT_SYMBOLS);
  const [horizon, setHorizon] = useState<HorizonType>("short_term");
  const [approver, setApprover] = useState("research.lead");
  const [selected, setSelected] = useState<ResearchExperiment | null>(null);
  const [reports, setReports] = useState<string | null>(null);
  const [showReports, setShowReports] = useState(false);
  const [patternSymbol, setPatternSymbol] = useState("RELIANCE");
  const [patternMatches, setPatternMatches] = useState<
    Array<{ start_date: string; end_date: string; similarity: number; forward_return_pct: number }>
  >([]);
  const [patternLoading, setPatternLoading] = useState(false);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    try {
      const data = await quantApi.getResearchOverview();
      setOverview(data);
      setError(null);
      if (!hypothesisId && data.hypotheses && data.hypotheses.length > 0) {
        setHypothesisId(data.hypotheses[0].hypothesis_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [hypothesisId]);

  useEffect(() => {
    void loadOverview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refresh = useCallback(async () => {
    await loadOverview();
    if (selected) {
      try {
        const fresh = await quantApi.getResearchExperiment(selected.experiment_id);
        setSelected(fresh);
      } catch {
        /* keep stale selection */
      }
    }
  }, [loadOverview, selected]);

  const runExperiment = useCallback(async () => {
    if (!hypothesisId) {
      onToast("Select a hypothesis first");
      return;
    }
    setBusy("experiment");
    try {
      const symbols = symbolsText
        .split(",")
        .map((s) => s.trim().toUpperCase())
        .filter(Boolean);
      const exp = await quantApi.runResearchExperiment({
        hypothesis_id: hypothesisId,
        symbols,
        horizon,
      });
      setSelected(exp);
      onToast(`Experiment ${exp.experiment_id} → ${exp.status}`);
      await loadOverview();
    } catch (err) {
      onToast(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }, [hypothesisId, symbolsText, horizon, loadOverview, onToast]);

  const runCycle = useCallback(async () => {
    setBusy("cycle");
    try {
      const report = await quantApi.runResearchCycle({});
      onToast(
        `Cycle done: ${(report.results as unknown[] | undefined)?.length ?? 0} experiments, ` +
          `${(report.errors as unknown[] | undefined)?.length ?? 0} errors`
      );
      await loadOverview();
    } catch (err) {
      onToast(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }, [loadOverview, onToast]);

  const promote = useCallback(
    async (experimentId: string) => {
      setBusy(`promote:${experimentId}`);
      try {
        const exp = await quantApi.promoteResearchExperiment(experimentId, approver, "Approved from Research Lab dashboard");
        onToast(`Promoted ${exp.experiment_id} to champion`);
        setSelected(exp);
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : String(err));
      } finally {
        setBusy(null);
      }
    },
    [approver, loadOverview, onToast]
  );

  const reject = useCallback(
    async (experimentId: string) => {
      setBusy(`reject:${experimentId}`);
      try {
        await quantApi.rejectResearchExperiment(experimentId, approver, "Rejected from Research Lab dashboard");
        onToast(`Rejected ${experimentId}`);
        await loadOverview();
      } catch (err) {
        onToast(err instanceof Error ? err.message : String(err));
      } finally {
        setBusy(null);
      }
    },
    [approver, loadOverview, onToast]
  );

  const rollback = useCallback(async () => {
    setBusy("rollback");
    try {
      const champ = await quantApi.rollbackResearchChampion(approver);
      onToast(`Rolled back to ${champ.experiment_id}`);
      await loadOverview();
    } catch (err) {
      onToast(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }, [approver, loadOverview, onToast]);

  const openExperiment = useCallback(async (experimentId: string) => {
    try {
      const exp = await quantApi.getResearchExperiment(experimentId);
      setSelected(exp);
    } catch (err) {
      onToast(err instanceof Error ? err.message : String(err));
    }
  }, [onToast]);

  const loadReports = useCallback(async () => {
    setBusy("reports");
    try {
      const data = await quantApi.getResearchReports();
      setReports(data.markdown);
      setShowReports(true);
    } catch (err) {
      onToast(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }, [onToast]);

  if (loading && !overview) {
    return (
      <div className="rounded-lg border border-slate-800 bg-[#0f1623] p-8 text-center text-xs text-slate-400">
        Loading Research Lab: hypotheses, experiments, champion state &amp; paper monitor...
      </div>
    );
  }

  const champion = overview?.champion ?? null;
  const health = overview?.model_health;
  const hypotheses = overview?.hypotheses ?? [];
  const leaderboard = overview?.leaderboard ?? [];
  const paperMonitor = overview?.paper_monitor;
  const counts = overview?.counts ?? {};
  const rejected = leaderboard.filter((r) => (r.status || "").toUpperCase() === "REJECTED");

  return (
    <div className="space-y-4">
      {/* Safety + health banner */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
          <div>
            <h2 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
              <FlaskConical className="h-3.5 w-3.5 text-sky-400" />
              Autonomous Quant Strategy Research Lab
            </h2>
            <p className="text-[11px] text-amber-300">
              Research-only surface: no live orders, no automatic promotion, every result is deterministic
              Python. Champion changes require explicit human approval.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
              LIVE CONFIG: UNCHANGED
            </span>
            <button
              type="button"
              onClick={refresh}
              className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-sky-500/50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} /> Refresh
            </button>
            <button
              type="button"
              onClick={loadReports}
              disabled={busy === "reports"}
              className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-sky-500/50 disabled:opacity-50"
            >
              <FileText className="h-3.5 w-3.5" /> Report
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-2 flex items-center gap-2 rounded border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-300">
            <AlertTriangle className="h-3.5 w-3.5" /> {error}
          </div>
        )}

        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          <Stat label="Code version" value={health?.code_version ?? "—"} mono />
          <Stat label="Dataset bars" value={String((health?.dataset as Record<string, unknown>)?.total_bars ?? "—")} />
          <Stat label="Research cycles" value={health?.cycle_enabled ? "ENABLED" : "DISABLED"} />
          <Stat label="LLM analyst" value={health?.llm_enabled ? `${health.llm_provider}` : "deterministic"} />
          <Stat label="Total experiments" value={String(overview?.total_experiments ?? 0)} />
          <Stat
            label="Awaiting approval"
            value={String(overview?.eligible_waiting_approval ?? 0)}
            highlight={(overview?.eligible_waiting_approval ?? 0) > 0}
          />
        </div>
      </div>

      {/* Champion */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <div className="mb-2 flex items-center gap-2 border-b border-slate-800 pb-2">
          <Trophy className="h-3.5 w-3.5 text-amber-300" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Production Champion</h3>
          {champion && (
            <button
              type="button"
              onClick={rollback}
              disabled={busy === "rollback"}
              className="ml-auto flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 hover:border-amber-500/50 disabled:opacity-50"
            >
              <RotateCcw className="h-3 w-3" /> Rollback
            </button>
          )}
        </div>
        {champion ? (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Experiment" value={champion.experiment_id} mono />
            <Stat label="Hypothesis" value={champion.hypothesis_id ?? "—"} />
            <Stat label="OOS expectancy" value={pct(champion.oos_metrics?.expectancy_pct)} />
            <Stat label="OOS profit factor" value={num(champion.oos_metrics?.profit_factor)} />
            <Stat label="Promoted at" value={fmtTs(champion.promoted_at ?? champion.restored_at)} />
            <Stat label="Promoted by" value={champion.promoted_by ?? champion.restored_by ?? "—"} />
            <Stat label="OOS max DD" value={pct(champion.oos_metrics?.max_drawdown_pct, false)} />
            <Stat label="Paper replay trades" value={String(champion.paper_replay?.trades ?? "—")} />
          </div>
        ) : (
          <p className="text-[11px] text-slate-400">
            No champion promoted. The live trading configuration is retained unchanged. This is the expected
            outcome when no challenger clears the predefined out-of-sample and paper gates.
          </p>
        )}
      </div>

      {/* Runner */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <h3 className="mb-2 border-b border-slate-800 pb-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
          Run Bounded Experiment (Train → OOS → Paper replay)
        </h3>
        <div className="grid gap-2 md:grid-cols-12">
          <label className="md:col-span-3">
            <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-500">Hypothesis</span>
            <select
              value={hypothesisId}
              onChange={(e) => setHypothesisId(e.target.value)}
              className="w-full rounded border border-slate-700 bg-[#0b0f17] px-2 py-1.5 text-xs text-slate-200"
            >
              {hypotheses.map((h) => (
                <option key={h.hypothesis_id} value={h.hypothesis_id}>
                  {h.category} · {h.title}
                </option>
              ))}
            </select>
          </label>
          <label className="md:col-span-5">
            <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-500">Symbols (comma separated)</span>
            <input
              value={symbolsText}
              onChange={(e) => setSymbolsText(e.target.value)}
              className="w-full rounded border border-slate-700 bg-[#0b0f17] px-2 py-1.5 font-mono text-xs text-slate-200"
            />
          </label>
          <label className="md:col-span-2">
            <span className="mb-1 block text-[10px] uppercase tracking-wider text-slate-500">Horizon</span>
            <select
              value={horizon}
              onChange={(e) => setHorizon(e.target.value as HorizonType)}
              className="w-full rounded border border-slate-700 bg-[#0b0f17] px-2 py-1.5 text-xs text-slate-200"
            >
              <option value="scalping">scalping</option>
              <option value="intraday">intraday</option>
              <option value="short_term">short_term</option>
              <option value="swing">swing</option>
            </select>
          </label>
          <div className="flex items-end gap-2 md:col-span-2">
            <button
              type="button"
              onClick={runExperiment}
              disabled={busy === "experiment"}
              className="flex flex-1 items-center justify-center gap-1 rounded border border-sky-500/40 bg-sky-500/10 px-2 py-1.5 text-xs font-medium text-sky-300 hover:bg-sky-500/20 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" /> Run
            </button>
            <button
              type="button"
              onClick={runCycle}
              disabled={busy === "cycle"}
              title="Run the bounded scheduled cycle across the configured hypotheses"
              className="rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-300 hover:border-sky-500/50 disabled:opacity-50"
            >
              Cycle
            </button>
          </div>
        </div>
        <p className="mt-2 text-[10px] text-slate-500">
          Parameters are searched only on the train slice (capped), the winner is validated out-of-sample, then
          replayed on an untouched paper slice. In-sample results never gate promotion.
        </p>
      </div>

      {/* Leaderboard */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Out-of-Sample Leaderboard
          </h3>
          <label className="flex items-center gap-1 text-[10px] text-slate-500">
            Approver
            <input
              value={approver}
              onChange={(e) => setApprover(e.target.value)}
              className="w-36 rounded border border-slate-700 bg-[#0b0f17] px-2 py-0.5 text-[11px] text-slate-200"
            />
          </label>
        </div>
        {leaderboard.length === 0 ? (
          <p className="text-[11px] text-slate-400">No experiments yet. Run one above.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[900px] text-left text-[11px]">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr className="border-b border-slate-800">
                  <th className="py-1.5 pr-2">Hypothesis</th>
                  <th className="py-1.5 pr-2">Status</th>
                  <th className="py-1.5 pr-2 text-right">OOS trades</th>
                  <th className="py-1.5 pr-2 text-right">OOS exp.</th>
                  <th className="py-1.5 pr-2 text-right">PF</th>
                  <th className="py-1.5 pr-2 text-right">Max DD</th>
                  <th className="py-1.5 pr-2 text-right">Score</th>
                  <th className="py-1.5 pr-2">Gate</th>
                  <th className="py-1.5 pr-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((row: ResearchLeaderboardRow) => {
                  const status = (row.status || "").toUpperCase();
                  return (
                    <tr key={row.experiment_id} className="border-b border-slate-900/70 hover:bg-slate-900/30">
                      <td className="py-1.5 pr-2">
                        <button
                          type="button"
                          onClick={() => openExperiment(row.experiment_id)}
                          className="text-left text-slate-200 hover:text-sky-300"
                          title={row.experiment_id}
                        >
                          {row.hypothesis_id}
                        </button>
                        <div className="font-mono text-[9px] text-slate-600">{row.category}</div>
                      </td>
                      <td className="py-1.5 pr-2">
                        <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${statusPill(status)}`}>
                          {status || "—"}
                        </span>
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">{row.oos_trades}</td>
                      <td className={`py-1.5 pr-2 text-right font-mono tabular-nums ${karmaColor(row.oos_expectancy_pct)}`}>
                        {pct(row.oos_expectancy_pct)}
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                        {num(row.oos_profit_factor)}
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                        {pct(row.oos_max_drawdown_pct, false)}
                      </td>
                      <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                        {num(row.composite_score)}
                      </td>
                      <td className="py-1.5 pr-2">
                        {row.eligible ? (
                          <span className="flex items-center gap-1 text-emerald-300">
                            <CheckCircle2 className="h-3 w-3" /> eligible
                          </span>
                        ) : (
                          <span className="flex items-center gap-1 text-rose-300">
                            <XCircle className="h-3 w-3" /> rejected
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 pr-2 text-right">
                        <div className="flex items-center justify-end gap-1">
                          <button
                            type="button"
                            onClick={() => openExperiment(row.experiment_id)}
                            className="rounded border border-slate-700 px-1.5 py-0.5 text-[10px] text-slate-300 hover:border-sky-500/50"
                          >
                            View
                          </button>
                          {status === "CHALLENGER" && row.eligible && (
                            <>
                              <button
                                type="button"
                                onClick={() => promote(row.experiment_id)}
                                disabled={busy === `promote:${row.experiment_id}`}
                                className="rounded border border-emerald-500/40 bg-emerald-500/10 px-1.5 py-0.5 text-[10px] text-emerald-300 hover:bg-emerald-500/20 disabled:opacity-50"
                              >
                                Approve
                              </button>
                              <button
                                type="button"
                                onClick={() => reject(row.experiment_id)}
                                disabled={busy === `reject:${row.experiment_id}`}
                                className="rounded border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 text-[10px] text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                              >
                                Reject
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Selected experiment detail */}
      {selected && (
        <ExperimentDetail experiment={selected} onClose={() => setSelected(null)} />
      )}

      {/* Paper monitor */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <h3 className="mb-1 border-b border-slate-800 pb-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
          Paper-Trading Monitor (Replay — not live)
        </h3>
        <p className="mb-2 text-[10px] text-slate-500">{paperMonitor?.mode_note}</p>
        <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px]">
          <ShieldCheck className="h-3.5 w-3.5 text-slate-500" />
          <span className="text-slate-400">Champion health:</span>
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
              paperMonitor?.deterioration?.degraded
                ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                : "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
            }`}
          >
            {paperMonitor?.deterioration?.status ?? "—"}
          </span>
          {(paperMonitor?.deterioration?.reasons ?? []).map((r) => (
            <span key={r} className="text-[10px] text-slate-500">
              {r}
            </span>
          ))}
        </div>
        {(paperMonitor?.rows ?? []).length === 0 ? (
          <p className="text-[11px] text-slate-400">No paper observations yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[820px] text-left text-[11px]">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr className="border-b border-slate-800">
                  <th className="py-1.5 pr-2">Hypothesis</th>
                  <th className="py-1.5 pr-2">Mode</th>
                  <th className="py-1.5 pr-2 text-right">Trades</th>
                  <th className="py-1.5 pr-2 text-right">Expectancy</th>
                  <th className="py-1.5 pr-2 text-right">PF</th>
                  <th className="py-1.5 pr-2 text-right">Target-first</th>
                  <th className="py-1.5 pr-2 text-right">BT↔Paper Δ</th>
                  <th className="py-1.5 pr-2 text-right">Cost drag</th>
                  <th className="py-1.5 pr-2">Sufficient</th>
                </tr>
              </thead>
              <tbody>
                {(paperMonitor?.rows ?? []).map((row) => (
                  <tr key={row.experiment_id} className="border-b border-slate-900/70">
                    <td className="py-1.5 pr-2 text-slate-200">{row.hypothesis_id}</td>
                    <td className="py-1.5 pr-2 font-mono text-[10px] text-slate-400">{row.mode}</td>
                    <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">{row.trades ?? 0}</td>
                    <td className={`py-1.5 pr-2 text-right font-mono tabular-nums ${karmaColor(row.expectancy_pct)}`}>
                      {pct(row.expectancy_pct)}
                    </td>
                    <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                      {num(row.profit_factor)}
                    </td>
                    <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                      {pct(row.target_before_stop_pct, false)}
                    </td>
                    <td className={`py-1.5 pr-2 text-right font-mono tabular-nums ${karmaColor(row.expectancy_divergence_pct)}`}>
                      {pct(row.expectancy_divergence_pct)}
                    </td>
                    <td className="py-1.5 pr-2 text-right font-mono tabular-nums text-slate-300">
                      {num(row.cost_drag_bps)} bps
                    </td>
                    <td className="py-1.5 pr-2">
                      {row.sufficient_observations ? (
                        <span className="text-emerald-300">yes</span>
                      ) : (
                        <span className="text-amber-300">insufficient</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Rejected strategies */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <h3 className="mb-2 border-b border-slate-800 pb-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
          Rejected Strategies (kept for the record)
        </h3>
        {rejected.length === 0 ? (
          <p className="text-[11px] text-slate-400">No rejected strategies yet.</p>
        ) : (
          <ul className="space-y-1.5 text-[11px]">
            {rejected.map((row) => (
              <li key={row.experiment_id} className="flex flex-wrap items-center gap-2 text-slate-400">
                <span className="text-rose-300">✕</span>
                <button
                  type="button"
                  onClick={() => openExperiment(row.experiment_id)}
                  className="text-slate-200 hover:text-sky-300"
                >
                  {row.hypothesis_id}
                </button>
                <span className="font-mono text-[10px] text-slate-500">
                  OOS {pct(row.oos_expectancy_pct)} / {row.oos_trades} trades / PF {num(row.oos_profit_factor)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {/* Reports */}
      {showReports && reports && (
        <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
          <div className="mb-2 flex items-center justify-between border-b border-slate-800 pb-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">Research Report</h3>
            <button
              type="button"
              onClick={() => setShowReports(false)}
              className="rounded border border-slate-700 px-2 py-0.5 text-[10px] text-slate-300"
            >
              Close
            </button>
          </div>
          <pre className="max-h-96 overflow-auto whitespace-pre-wrap font-mono text-[10.5px] leading-relaxed text-slate-300">
            {reports}
          </pre>
        </div>
      )}

      {/* Historical Pattern Matcher (Research-only diagnostic) */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Historical Pattern Matcher (Research Only)
            </h3>
            <p className="text-[11px] text-slate-400">
              Finds top historical 20-bar return windows by cosine similarity (diagnostic only).
            </p>
          </div>
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={patternSymbol}
              onChange={(e) => setPatternSymbol(e.target.value.toUpperCase())}
              aria-label="Pattern match symbol"
              className="w-28 rounded border border-slate-700 bg-slate-900 px-2 py-1 font-mono text-xs text-slate-100"
            />
            <button
              type="button"
              disabled={patternLoading || !patternSymbol.trim()}
              onClick={async () => {
                setPatternLoading(true);
                try {
                  const res = await quantApi.getResearchPatternMatch(patternSymbol.trim());
                  setPatternMatches(res.matches || []);
                } catch (err) {
                  onToast(err instanceof Error ? err.message : "Pattern match failed");
                } finally {
                  setPatternLoading(false);
                }
              }}
              className="rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-xs font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
            >
              {patternLoading ? "Scanning..." : "Find Analogs"}
            </button>
          </div>
        </div>
        {patternMatches.length === 0 ? (
          <p className="text-[11px] text-slate-500">
            Enter an NSE symbol and click Find Analogs to inspect similar historical price windows.
          </p>
        ) : (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
            {patternMatches.map((m) => (
              <div key={`${m.start_date}-${m.end_date}`} className="rounded border border-slate-800 bg-slate-900/70 p-2 text-[11px]">
                <div className="font-mono text-slate-200">
                  {m.start_date} → {m.end_date}
                </div>
                <div className="mt-1 flex justify-between text-slate-400">
                  <span>Sim {(m.similarity * 100).toFixed(1)}%</span>
                  <span className={karmaColor(m.forward_return_pct)}>{pct(m.forward_return_pct)}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function Stat({
  label,
  value,
  mono = false,
  highlight = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
  highlight?: boolean;
}) {
  return (
    <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
      <div className="text-[9px] uppercase tracking-wider text-slate-500">{label}</div>
      <div
        className={`truncate text-[11px] font-medium ${mono ? "font-mono" : ""} ${
          highlight ? "text-amber-300" : "text-slate-200"
        }`}
        title={value}
      >
        {value}
      </div>
    </div>
  );
}

function ExperimentDetail({ experiment, onClose }: { experiment: ResearchExperiment; onClose: () => void }) {
  const is_ = experiment.metrics_is ?? {};
  const oos = experiment.metrics_oos ?? {};
  const paper = experiment.metrics_paper_replay ?? {};
  const promo = experiment.promotion_check ?? {};
  const acceptance = experiment.acceptance ?? {};
  const dataset = (experiment.dataset ?? {}) as Record<string, unknown>;
  const splits = (experiment.splits ?? {}) as Record<string, unknown>;

  return (
    <div className="rounded-lg border border-sky-500/30 bg-[#0f1623] p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div>
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-200">
            Experiment Detail
            <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${statusPill(experiment.status)}`}>
              {experiment.status}
            </span>
          </h3>
          <p className="font-mono text-[10px] text-slate-500">{experiment.experiment_id}</p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded border border-slate-700 px-2 py-0.5 text-[10px] text-slate-300"
        >
          Close
        </button>
      </div>

      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Hypothesis" value={experiment.hypothesis_id} />
        <Stat label="Category" value={experiment.category ?? "—"} />
        <Stat label="Code version" value={experiment.code_version ?? "—"} mono />
        <Stat label="Dataset fingerprint" value={String(dataset.fingerprint_sha256 ?? "—").slice(0, 16) + "…"} mono />
        <Stat label="Symbols" value={String((dataset.symbols as unknown[] | undefined)?.length ?? "—")} />
        <Stat label="Date range" value={`${dataset.start_date ?? "—"} → ${dataset.end_date ?? "—"}`} />
        <Stat
          label="Split (train/OOS/paper)"
          value={`${String(splits.train_ratio ?? "—")} / ${String(splits.oos_ratio ?? "—")} / ${String(splits.paper_ratio ?? "—")}`}
        />
        <Stat label="Param combos" value={String(experiment.param_grid_size ?? "—")} />
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {Object.entries(experiment.params ?? {}).map(([k, v]) => (
          <Stat key={k} label={`param · ${k}`} value={String(v)} mono />
        ))}
      </div>

      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-[11px]">
          <thead className="text-[10px] uppercase tracking-wider text-slate-500">
            <tr className="border-b border-slate-800">
              <th className="py-1.5 pr-2">Metric</th>
              <th className="py-1.5 pr-2 text-right">In-sample (train)</th>
              <th className="py-1.5 pr-2 text-right">Out-of-sample</th>
              <th className="py-1.5 pr-2 text-right">Paper replay</th>
            </tr>
          </thead>
          <tbody>
            {METRIC_ROWS.map((row) => (
              <tr key={row.key as string} className="border-b border-slate-900/70">
                <td className="py-1 pr-2 text-slate-400">{row.label}</td>
                <td className="py-1 pr-2 text-right font-mono tabular-nums text-slate-400">
                  {row.render(is_[row.key] as number | undefined)}
                </td>
                <td className="py-1 pr-2 text-right font-mono tabular-nums text-slate-200">
                  {row.render(oos[row.key] as number | undefined)}
                </td>
                <td className="py-1 pr-2 text-right font-mono tabular-nums text-slate-300">
                  {row.render(paper[row.key] as number | undefined)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-3 grid gap-2 lg:grid-cols-2">
        <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
          <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Out-of-sample promotion gate</div>
          <div className={`text-[11px] font-semibold ${promo.eligible ? "text-emerald-300" : "text-rose-300"}`}>
            {promo.eligible ? "ALL PREDEFINED RULES PASSED" : "NOT ELIGIBLE"}
          </div>
          <ul className="mt-1 space-y-0.5 text-[10.5px]">
            {(promo.failed_rules ?? []).map((r) => (
              <li key={r} className="text-rose-300">✕ {r}</li>
            ))}
            {(promo.passed_rules ?? []).map((r) => (
              <li key={r} className="text-emerald-300">✓ {r}</li>
            ))}
          </ul>
        </div>
        <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
          <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Feature ablation (train)</div>
          {(experiment.feature_ablation ?? []).length === 0 ? (
            <p className="text-[10.5px] text-slate-500">No toggles to ablate.</p>
          ) : (
            <ul className="space-y-0.5 text-[10.5px]">
              {(experiment.feature_ablation ?? []).map((a) => (
                <li key={a.toggle} className="text-slate-400">
                  <span className="font-mono text-slate-300">{a.toggle}</span> off →{" "}
                  <span className={karmaColor(a.objective_delta)}>
                    {(a.objective_delta ?? 0) > 0 ? "+" : ""}
                    {(a.objective_delta ?? 0).toFixed(3)}
                  </span>{" "}
                  objective ({a.trades ?? 0} trades)
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="mt-3 rounded border border-slate-800 bg-[#0b0f17] p-2.5">
        <div className="mb-1 flex items-center gap-2 text-[10px] uppercase tracking-wider text-slate-500">
          Analyst commentary
          <span className="rounded border border-slate-700 px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
            {experiment.analyst?.provider ?? "deterministic"}
          </span>
        </div>
        <p className="text-[11px] leading-relaxed text-slate-300">{experiment.analyst?.summary ?? "—"}</p>
        {experiment.decision_reasons && experiment.decision_reasons.length > 0 && (
          <ul className="mt-1 space-y-0.5 text-[10.5px] text-slate-500">
            {experiment.decision_reasons.map((r) => (
              <li key={r}>• {r}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
