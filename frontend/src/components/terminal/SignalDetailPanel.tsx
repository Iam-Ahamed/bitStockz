"use client";

import { useState } from "react";
import { quantApi } from "@/lib/api";
import { friendlyAction } from "@/lib/format";
import type { PositionSizeAuditResponse, RiskPlan, SignalOut } from "@/types/market";

interface SignalDetailPanelProps {
  signal: SignalOut | null;
  smc: Record<string, unknown> | null;
  ict: Record<string, unknown> | null;
  mlPrediction?: Record<string, unknown> | null;
  mtfQuality?: string;
  mtfWeightedScore?: number;
  selectedStrategyName?: string | null;
  loading: boolean;
  onExecutePaperTrade?: (qty: number) => void;
  onSaveToWatchlist?: (symbol: string, exchange: string) => void;
}

function formatINR(val: number | null | undefined): string {
  if (val === null || val === undefined) return "—";
  return `₹${val.toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function RiskRow({
  label,
  value,
  tone = "default",
}: {
  label: string;
  value: string;
  tone?: "default" | "bull" | "bear" | "accent";
}) {
  const color =
    tone === "bull"
      ? "text-emerald-400"
      : tone === "bear"
        ? "text-red-400"
        : tone === "accent"
          ? "text-sky-400"
          : "text-slate-200";
  return (
    <div className="flex items-center justify-between py-1 text-xs">
      <span className="text-slate-400">{label}</span>
      <span className={`font-mono font-medium tabular-nums ${color}`}>{value}</span>
    </div>
  );
}

export function SignalDetailPanel({
  signal,
  smc,
  ict,
  mlPrediction,
  mtfQuality,
  mtfWeightedScore,
  selectedStrategyName,
  loading,
  onExecutePaperTrade,
  onSaveToWatchlist,
}: SignalDetailPanelProps) {
  const [capitalInr, setCapitalInr] = useState(100000);
  const [riskPct, setRiskPct] = useState(1.0);
  const [serverAudit, setServerAudit] = useState<PositionSizeAuditResponse | null>(null);
  const [auditingSize, setAuditingSize] = useState(false);

  if (loading && !signal) {
    return (
      <div className="flex h-full items-center justify-center rounded-lg border border-slate-800 bg-[#0f1623] p-6 text-xs text-slate-400">
        Running quantitative engines...
      </div>
    );
  }

  if (!signal) {
    return (
      <div className="flex h-full items-center justify-center rounded-lg border border-slate-800 bg-[#0f1623] p-6 text-xs text-slate-500">
        Select an equity to inspect signal intelligence.
      </div>
    );
  }

  const badgeStyle =
    signal.action === "BUY"
      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
      : signal.action === "SELL"
        ? "border-red-500/40 bg-red-500/15 text-red-400"
        : "border-amber-500/40 bg-amber-500/15 text-amber-300";

  const rp: RiskPlan = signal.risk_plan;
  const shapEntries = Object.entries(signal.shap_drivers || {});
  const compEntries = Object.entries(signal.component_scores || {});

  const stopDist = rp.stop_loss ? Math.abs(rp.entry_price - rp.stop_loss) : rp.entry_price * 0.02;
  const sizeMult = rp.position_size_multiplier ?? 1.0;
  const riskBudgetInr = ((capitalInr * riskPct) / 100) * sizeMult;
  const calcQty = stopDist > 0 ? Math.max(0, Math.floor(riskBudgetInr / stopDist)) : 0;
  const calcAllocInr = calcQty * rp.entry_price;
  const calcMaxLossInr = calcQty * stopDist;

  const bullProb =
    mlPrediction?.bullish_probability !== null && mlPrediction?.bullish_probability !== undefined
      ? Number(mlPrediction.bullish_probability)
      : signal.ml_probability;
  const bearProb =
    mlPrediction?.bearish_probability !== null && mlPrediction?.bearish_probability !== undefined
      ? Number(mlPrediction.bearish_probability)
      : bullProb !== null
        ? 1 - bullProb
        : null;

  const mlProdReady = Boolean(mlPrediction?.production_ready);
  const mlConflictsSignal =
    bullProb !== null &&
    ((signal.action === "BUY" && bullProb < 0.5) || (signal.action === "SELL" && bullProb >= 0.5));
  const mlBadgeText = !mlProdReady
    ? "NOT PROD READY"
    : bullProb === null
      ? "ML READY"
      : mlConflictsSignal
        ? "ML CONFLICT"
        : bullProb >= 0.55
          ? "ML VALIDATED (BULL)"
          : bearProb !== null && bearProb >= 0.55
            ? "ML VALIDATED (BEAR)"
            : "ML NEUTRAL";
  const mlBadgeStyle = !mlProdReady || mlBadgeText === "ML NEUTRAL"
    ? "bg-amber-500/15 text-amber-300"
    : mlConflictsSignal
      ? "bg-rose-500/15 text-rose-300"
      : bullProb !== null && bullProb >= 0.55
        ? "bg-emerald-500/15 text-emerald-400"
        : "bg-rose-500/15 text-rose-300";

  const canonicalStrategy = selectedStrategyName || signal.strategy_id || signal.strategy_name || "Multi-Engine";

  return (
    <aside className="flex h-full flex-col gap-3 overflow-y-auto rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
      {/* Header & Quick Actions */}
      <div className="flex items-start justify-between border-b border-slate-800/80 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-base font-bold text-slate-100">{signal.symbol}</span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
              {signal.horizon.toUpperCase()}
            </span>
            {(signal.is_stale || signal.is_delayed_data) && (
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                  signal.is_stale
                    ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                    : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                }`}
              >
                {signal.data_freshness_label || (signal.is_stale ? "STALE_BLOCKED" : "DELAYED_EOD")}
              </span>
            )}
          </div>
          {signal.company_name && (
            <div className="text-[11px] text-slate-400">{signal.company_name}</div>
          )}
          <div className="mt-1 flex flex-wrap gap-1.5">
            {onSaveToWatchlist && (
              <button
                type="button"
                onClick={() => onSaveToWatchlist(signal.symbol, signal.exchange)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 hover:border-sky-500/50 hover:text-sky-300"
              >
                + Save to Watchlist
              </button>
            )}
            {onExecutePaperTrade && signal.action !== "WAIT" && rp.approved && rp.entry_price > 0 ? (
              <button
                type="button"
                onClick={() => onExecutePaperTrade(Math.max(1, calcQty || rp.suggested_quantity || 1))}
                className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300 hover:bg-emerald-500/25"
              >
                Paper {friendlyAction(signal.action)}
              </button>
            ) : onExecutePaperTrade ? (
              <span className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-500">
                Paper Entry Blocked ({signal.action === "WAIT" ? "WAIT Signal" : "Risk Gate Unapproved"})
              </span>
            ) : null}
          </div>
        </div>
        <div className={`rounded-md border px-3 py-1 font-mono text-xs font-bold ${badgeStyle}`}>
          {friendlyAction(signal.action)}
        </div>
      </div>

      {/* D. AI Analysis Panel (12 Metrics) */}
      <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-sky-300">
            AI Analysis Summary
          </span>
          <span className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${mlBadgeStyle}`}>
            {mlBadgeText}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] tabular-nums">
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">BULLISH PROB</div>
            <div className="text-emerald-400">
              {bullProb !== null && bullProb !== undefined ? `${(bullProb * 100).toFixed(1)}%` : "N/A"}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">BEARISH PROB</div>
            <div className="text-rose-400">
              {bearProb !== null && bearProb !== undefined ? `${(bearProb * 100).toFixed(1)}%` : "N/A"}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">MODEL AGREEMENT</div>
            <div className="text-slate-200">
              {signal.model_agreement !== null && signal.model_agreement !== undefined
                ? `${(signal.model_agreement * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">UNCERTAINTY</div>
            <div className="text-amber-300">
              {signal.prediction_uncertainty !== null && signal.prediction_uncertainty !== undefined
                ? `${(signal.prediction_uncertainty * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">LEDGER SAMPLE</div>
            <div className="text-slate-200">
              {signal.evidence_sample_size != null && signal.evidence_sample_size > 0
                ? `n=${signal.evidence_sample_size}`
                : "n=0 (unvalidated)"}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">95% WILSON CI</div>
            <div className="text-slate-200">
              {signal.evidence_ci_low_pct != null && signal.evidence_ci_high_pct != null
                ? `${signal.evidence_ci_low_pct.toFixed(1)}%–${signal.evidence_ci_high_pct.toFixed(1)}%`
                : "N/A"}
            </div>
          </div>
        </div>

        <p className="mt-2 rounded border border-slate-800 bg-slate-950/60 p-2 text-[10px] leading-relaxed text-slate-400">
          <span className="font-semibold text-slate-300">How to read these signals:</span> Setups
          are research-stage quantitative estimates with no validated edge and are not investment
          advice. Review ledger sample size (<code className="font-mono">n</code>), 95% Wilson CI,
          and prediction uncertainty alongside the{" "}
          <a
            href="/docs/edge_validation_report.md"
            target="_blank"
            rel="noreferrer"
            className="text-sky-400 underline hover:text-sky-300"
          >
            evidence summary
          </a>
          .
        </p>

        <div className="mt-2 space-y-1 text-[11px] text-slate-300">
          <div className="flex justify-between">
            <span className="text-slate-500">Strategy:</span>
            <span className="font-mono text-slate-200">{canonicalStrategy}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-500">Market Regime:</span>
            <span className="font-mono text-sky-300">{signal.regime}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-slate-500">HTF Confirmation:</span>
            <span className="font-mono text-slate-200">
              {mtfQuality || signal.mtf_alignment_summary || "N/A"}
              {mtfWeightedScore !== undefined ? ` (${mtfWeightedScore.toFixed(1)})` : ""}
            </span>
          </div>
        </div>

        {(Boolean(mlPrediction?.readiness_reason) ||
          Boolean(rp.rejection_reason) ||
          (signal.blocking_reasons?.length ?? 0) > 0 ||
          (rp.risk_warnings?.length ?? 0) > 0) && (
          <div className="mt-2 space-y-1">
            {typeof mlPrediction?.readiness_reason === "string" && !mlPrediction?.production_ready && (
              <div className="rounded border border-amber-500/25 bg-amber-500/10 p-1.5 text-[10px] text-amber-300">
                Warning: {mlPrediction.readiness_reason}
              </div>
            )}
            {(rp.risk_warnings ?? []).map((w, idx) => (
              <div key={idx} className="rounded border border-amber-500/25 bg-amber-500/10 p-1.5 text-[10px] text-amber-300">
                Risk Notice: {w}
              </div>
            ))}
            {rp.rejection_reason && (
              <div className="rounded border border-rose-500/25 bg-rose-500/10 p-1.5 text-[10px] text-rose-300">
                Risk Gate: {rp.rejection_reason}
              </div>
            )}
          </div>
        )}
      </div>

      {/* E2. Arbitration Trace & Lifecycle (why the signal is WAIT or directional) */}
      {((signal.stage_trace?.length ?? 0) > 0 || signal.lifecycle_state) && (
        <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-300">
              Arbitration Trace
            </span>
            {signal.lifecycle_state && (
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  ["TARGET_HIT", "ACTIVE", "TRIGGERED"].includes(signal.lifecycle_state)
                    ? "bg-emerald-500/15 text-emerald-300"
                    : ["STOP_HIT", "INVALIDATED", "EXPIRED"].includes(signal.lifecycle_state)
                      ? "bg-rose-500/15 text-rose-300"
                      : "bg-slate-700/40 text-slate-300"
                }`}
              >
                {signal.lifecycle_state}
              </span>
            )}
          </div>
          <div className="space-y-1">
            {(signal.stage_trace ?? []).map((step, idx) => (
              <div key={idx} className="flex items-start gap-2 text-[10px]">
                <span
                  className={`mt-0.5 inline-block h-1.5 w-1.5 shrink-0 rounded-full ${
                    step.skipped
                      ? "bg-slate-600"
                      : step.passed
                        ? "bg-emerald-400"
                        : "bg-rose-400"
                  }`}
                />
                <div className="min-w-0">
                  <span className="font-mono text-slate-300">{step.stage}</span>
                  <span className="text-slate-500"> — {step.detail}</span>
                </div>
              </div>
            ))}
            {(signal.reasons_block?.length ?? 0) > 0 && (
              <div className="mt-1 rounded border border-rose-500/25 bg-rose-500/10 p-1.5 text-[10px] text-rose-300">
                Blocked: {signal.reasons_block!.slice(0, 3).join(" | ")}
                {(signal.reasons_block!.length > 3 ? ` +${signal.reasons_block!.length - 3} more` : "")}
              </div>
            )}
          </div>
        </div>
      )}

      {/* F. Signal Trade Setup & Targets */}
      <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-300">
            Trade Setup &amp; Risk Plan
          </span>
          <span className={`font-mono text-[10px] ${rp.approved ? "text-emerald-400" : "text-rose-400"}`}>
            {rp.approved
              ? sizeMult < 1
                ? `RISK APPROVED (${(sizeMult * 100).toFixed(0)}% SIZE)`
                : "RISK APPROVED"
              : "CAPITAL PRESERVED"}
          </span>
        </div>
        <div className="divide-y divide-slate-800/60">
          {signal.entry_type && (
            <RiskRow
              label="Entry Type"
              value={
                rp.limit_entry_price
                  ? `${signal.entry_type} (${formatINR(rp.limit_entry_price)})`
                  : signal.entry_type
              }
              tone={signal.entry_type === "WATCH" ? "bear" : "accent"}
            />
          )}
          <RiskRow
            label="Entry Zone"
            value={
              rp.entry_zone && rp.entry_zone.length === 2
                ? `${formatINR(rp.entry_zone[0])} – ${formatINR(rp.entry_zone[1])}`
                : formatINR(rp.entry_price)
            }
          />
          <RiskRow label="Stop Loss (ATR)" value={formatINR(rp.stop_loss)} tone="bear" />
          <RiskRow
            label={rp.capped_at_htf_level ? "Target 1 (HTF Cap)" : "Target 1"}
            value={formatINR(rp.target_1)}
            tone="bull"
          />
          <RiskRow label="Target 2" value={formatINR(rp.target_2)} tone="bull" />
          <RiskRow label="Target 3" value={formatINR(rp.target_3)} tone="bull" />
          <RiskRow
            label="Risk / Reward"
            value={rp.risk_reward_ratio ? `1 : ${rp.risk_reward_ratio.toFixed(2)}` : "—"}
            tone="accent"
          />
          <RiskRow
            label="Expected Return"
            value={rp.expected_return_pct ? `${rp.expected_return_pct.toFixed(2)}%` : "—"}
            tone="bull"
          />
          <RiskRow
            label="Max Defined Loss (1%)"
            value={formatINR(rp.max_loss_inr)}
            tone="bear"
          />
          <RiskRow
            label="Holding Period"
            value={signal.expected_holding_period || signal.horizon}
          />
        </div>
        {signal.invalidation_condition && (
          <div className="mt-2 rounded border border-slate-800 bg-slate-900/70 p-2 text-[10px] text-rose-300">
            Invalidation: {signal.invalidation_condition}
          </div>
        )}
      </div>

      {/* Interactive Position Quantity Calculator */}
      <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          Position Quantity Calculator
        </div>
        <div className="grid grid-cols-2 gap-2 text-[10px] text-slate-400">
          <label className="flex flex-col gap-0.5">
            Account Capital (₹)
            <input
              type="number"
              min={1000}
              step={10000}
              value={capitalInr}
              onChange={(e) => setCapitalInr(Math.max(1000, Number(e.target.value) || 0))}
              className="rounded border border-slate-700 bg-[#0f1623] px-2 py-1 font-mono text-xs text-slate-200"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            Risk Per Trade (%)
            <input
              type="number"
              min={0.1}
              max={5}
              step={0.25}
              value={riskPct}
              onChange={(e) => setRiskPct(Math.max(0.1, Number(e.target.value) || 0.5))}
              className="rounded border border-slate-700 bg-[#0f1623] px-2 py-1 font-mono text-xs text-slate-200"
            />
          </label>
        </div>
        <div className="mt-2 grid grid-cols-3 gap-1.5 font-mono text-[10px]">
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">SUGGESTED QTY</div>
            <div className="font-semibold text-sky-300">
              {serverAudit ? serverAudit.sizing.final_quantity : calcQty} sh
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">EXPOSURE</div>
            <div className="text-slate-200">
              ₹
              {(serverAudit
                ? serverAudit.sizing.allocated_capital_inr
                : calcAllocInr
              ).toLocaleString("en-IN", { maximumFractionDigits: 0 })}
            </div>
          </div>
          <div className="rounded bg-slate-900 px-2 py-1">
            <div className="text-[9px] text-slate-500">MAX LOSS</div>
            <div className="text-rose-400">
              ₹
              {(serverAudit
                ? serverAudit.sizing.max_loss_with_costs_inr
                : calcMaxLossInr
              ).toLocaleString("en-IN", { maximumFractionDigits: 0 })}
            </div>
          </div>
        </div>

        <button
          type="button"
          disabled={auditingSize || !rp.stop_loss || rp.entry_price <= 0}
          onClick={async () => {
            if (!rp.stop_loss) return;
            setAuditingSize(true);
            try {
              const mode =
                signal.horizon === "scalping" || signal.horizon === "intraday"
                  ? "INTRADAY"
                  : "DELIVERY";
              const res = await quantApi.calculatePositionSize({
                capital_inr: capitalInr,
                risk_pct: riskPct,
                entry_price: rp.entry_price,
                stop_loss: rp.stop_loss,
                symbol: signal.symbol,
                exchange: signal.exchange,
                mode,
              });
              setServerAudit(res);
            } catch (err) {
              setServerAudit({
                sizing: {
                  capital_inr: capitalInr,
                  risk_pct: riskPct,
                  risk_budget_inr: 0,
                  entry_price: rp.entry_price,
                  stop_loss: rp.stop_loss,
                  stop_loss_distance: 0,
                  raw_quantity: 0,
                  cost_adjusted_quantity: 0,
                  liquidity_capped_quantity: 0,
                  final_quantity: 0,
                  allocated_capital_inr: 0,
                  est_execution_cost_inr: 0,
                  est_cost_bps: 0,
                  max_loss_with_costs_inr: 0,
                  warnings: [err instanceof Error ? err.message : "Sizing check failed"],
                },
                correlation: { max_correlation: 0, correlated_with: null, pairs: {} },
                risk_audit: {
                  approved: false,
                  blocks: [err instanceof Error ? err.message : "Risk audit error"],
                  warnings: [],
                  checks: [],
                },
              });
            } finally {
              setAuditingSize(false);
            }
          }}
          className="mt-2 w-full rounded border border-sky-500/40 bg-sky-500/15 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
        >
          {auditingSize
            ? "Running Cost & Portfolio Risk Audit..."
            : "Audit Sizing, Costs & 14 Risk Controls"}
        </button>

        {serverAudit && (
          <div className="mt-2 space-y-1.5 rounded border border-slate-800 bg-slate-900/70 p-2 text-[10px]">
            <div className="flex items-center justify-between font-mono">
              <span className="text-slate-400">
                Raw {serverAudit.sizing.raw_quantity} → Cost-Adj {serverAudit.sizing.cost_adjusted_quantity} → Liq Cap {serverAudit.sizing.liquidity_capped_quantity}
              </span>
              <span className="text-amber-300">
                Cost ₹{serverAudit.sizing.est_execution_cost_inr} ({serverAudit.sizing.est_cost_bps} bps)
              </span>
            </div>
            <div className="flex items-center justify-between font-mono">
              <span className="text-slate-400">
                Max Corr: {serverAudit.correlation.max_correlation.toFixed(2)}
                {serverAudit.correlation.correlated_with ? ` (${serverAudit.correlation.correlated_with})` : ""}
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-semibold ${
                  serverAudit.risk_audit.approved
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-rose-500/15 text-rose-300"
                }`}
              >
                {serverAudit.risk_audit.approved ? "RISK AUDIT PASSED" : "RISK BLOCKED"}
              </span>
            </div>
            {serverAudit.risk_audit.blocks.length > 0 && (
              <div className="text-rose-300">Blocked: {serverAudit.risk_audit.blocks.join(" | ")}</div>
            )}
            <div className="grid grid-cols-2 gap-1 pt-1">
              {serverAudit.risk_audit.checks.map((ck) => (
                <div key={ck.rule} className="truncate font-mono text-[9px]" title={ck.detail}>
                  <span className={ck.passed ? "text-emerald-400" : "text-rose-400"}>
                    {ck.passed ? "✓" : "✗"}
                  </span>{" "}
                  <span className="text-slate-400">{ck.rule}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Engine Confluence */}
      <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          Engine Confluence (-100 to +100)
        </div>
        <div className="space-y-1.5">
          {compEntries.map(([name, val]) => {
            const pct = Math.min(100, Math.abs(val));
            const pos = val >= 0;
            return (
              <div key={name} className="text-[11px]">
                <div className="flex justify-between font-mono">
                  <span className="uppercase text-slate-400">{name}</span>
                  <span className={pos ? "text-emerald-400" : "text-red-400"}>
                    {pos ? "+" : ""}
                    {val.toFixed(1)}
                  </span>
                </div>
                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded bg-slate-800">
                  <div
                    className={`h-full ${pos ? "bg-emerald-500/80" : "bg-red-500/80"}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* SMC & ICT Context */}
      {(smc || ict) && (
        <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3 text-[11px]">
          <div className="mb-1.5 font-semibold uppercase tracking-wider text-slate-300">
            SMC &amp; ICT Institutional Context
          </div>
          <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
            <div className="rounded bg-slate-900 px-2 py-1 text-slate-300">
              Zone: <span className="text-sky-400">{String(ict?.zone ?? "—")}</span>
            </div>
            <div className="rounded bg-slate-900 px-2 py-1 text-slate-300">
              CHoCH: <span className="text-slate-100">{String(smc?.choch_detected ?? "NONE")}</span>
            </div>
            <div className="rounded bg-slate-900 px-2 py-1 text-slate-300">
              Bull FVG: <span className="text-emerald-400">{String(smc?.unfilled_bullish_fvg_count ?? 0)}</span>
            </div>
            <div className="rounded bg-slate-900 px-2 py-1 text-slate-300">
              Bear FVG: <span className="text-red-400">{String(smc?.unfilled_bearish_fvg_count ?? 0)}</span>
            </div>
          </div>
        </div>
      )}

      {/* SHAP Feature Drivers */}
      {shapEntries.length > 0 && (
        <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            SHAP Feature Drivers
          </div>
          <div className="space-y-1 font-mono text-[11px]">
            {shapEntries.map(([feat, weight]) => (
              <div key={feat} className="flex justify-between">
                <span className="text-slate-400">{feat}</span>
                <span className={weight >= 0 ? "text-emerald-400" : "text-red-400"}>
                  {weight >= 0 ? "+" : ""}
                  {weight.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Reasons Behind Prediction */}
      {(signal.entry_quality_gates?.length ?? 0) > 0 && (
        <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
          <div className="mb-1.5 flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-300">
            <span>Entry Quality Gates</span>
            <span className="font-mono text-[10px] text-sky-400">
              {signal.entry_quality_gates!.filter((g) => g.passed).length}/
              {signal.entry_quality_gates!.length} PASS
            </span>
          </div>
          <div className="space-y-1 text-[10px]">
            {signal.entry_quality_gates!.map((g) => (
              <div key={g.gate} className="flex items-start gap-1.5">
                <span className={g.passed ? "text-emerald-400" : "text-rose-400"}>
                  {g.passed ? "✓" : "✗"}
                </span>
                <div>
                  <span className="font-mono text-slate-300">{g.gate}: </span>
                  <span className="text-slate-400">{g.reason}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="rounded-md border border-slate-800 bg-[#0b0f17] p-3">
        <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-300">
          Reasons Behind Prediction
        </div>
        <ul className="space-y-1.5 text-[11px] leading-relaxed text-slate-300">
          {signal.rationale.map((line, idx) => (
            <li key={idx} className="flex gap-1.5">
              <span className="text-sky-400">•</span>
              <span>{line}</span>
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}
