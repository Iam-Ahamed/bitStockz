"use client";

import { useState } from "react";
import { quantApi } from "@/lib/api";
import { friendlyAction, friendlyRegime, friendlyStrategy } from "@/lib/format";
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
      ? "text-gain"
      : tone === "bear"
        ? "text-loss"
        : tone === "accent"
          ? "text-accent"
          : "text-ink";
  return (
    <div className="flex items-center justify-between py-1 text-xs">
      <span className="text-ink-3">{label}</span>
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
      <div className="flex h-full items-center justify-center rounded-lg border border-line bg-panel p-6 text-xs text-ink-3">
        Loading the research for this stock…
      </div>
    );
  }

  if (!signal) {
    return (
      <div className="flex h-full items-center justify-center rounded-lg border border-line bg-panel p-6 text-xs text-ink-3">
        Pick a stock to see its research here.
      </div>
    );
  }

  const badgeStyle =
    signal.action === "BUY"
      ? "border-gain/40 bg-gain/15 text-gain"
      : signal.action === "SELL"
        ? "border-red-500/40 bg-red-500/15 text-loss"
        : "border-warn/40 bg-warn/15 text-warn";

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
  const mlPositiveRate =
    mlPrediction?.positive_rate !== null && mlPrediction?.positive_rate !== undefined
      ? Number(mlPrediction.positive_rate)
      : 0.5;
  const mlConflictsSignal =
    bullProb !== null &&
    ((signal.action === "BUY" && bullProb < mlPositiveRate) ||
      (signal.action === "SELL" && 1 - bullProb < 1 - mlPositiveRate));
  const mlBadgeText = !mlProdReady
    ? "AI NOT READY"
    : bullProb === null
      ? "AI READY"
      : mlConflictsSignal
        ? "AI DISAGREES"
        : bullProb >= 0.55
          ? "AI SEES UPSIDE"
          : bearProb !== null && bearProb >= 0.55
            ? "AI SEES DOWNSIDE"
            : "AI IS UNSURE";
  const mlBadgeStyle = !mlProdReady || mlBadgeText === "AI IS UNSURE"
    ? "bg-warn/15 text-warn"
    : mlConflictsSignal
      ? "bg-loss/15 text-loss"
      : bullProb !== null && bullProb >= 0.55
        ? "bg-gain/15 text-gain"
        : "bg-loss/15 text-loss";

  const canonicalStrategy = selectedStrategyName || signal.strategy_id || signal.strategy_name || "Multi-Engine";

  return (
    <aside className="flex h-full flex-col gap-3 overflow-y-auto rounded-lg border border-line bg-panel p-3.5">
      {/* Header & Quick Actions */}
      <div className="flex items-start justify-between border-b border-line pb-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-base font-bold text-ink">{signal.symbol}</span>
            <span className="rounded bg-raised px-1.5 py-0.5 text-[10px] text-ink-3">
              {signal.horizon.toUpperCase()}
            </span>
            {(signal.is_stale || signal.is_delayed_data) && (
              <span
                className={`rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold ${
                  signal.is_stale
                    ? "border-loss/40 bg-loss/15 text-loss"
                    : "border-warn/40 bg-warn/15 text-warn"
                }`}
              >
                {signal.data_freshness_label || (signal.is_stale ? "STALE_BLOCKED" : "DELAYED_EOD")}
              </span>
            )}
          </div>
          {signal.company_name && (
            <div className="text-[11px] text-ink-3">{signal.company_name}</div>
          )}
          <div className="mt-1 flex flex-wrap gap-1.5">
            {onSaveToWatchlist && (
              <button
                type="button"
                onClick={() => onSaveToWatchlist(signal.symbol, signal.exchange)}
                className="rounded border border-line bg-raised px-2 py-0.5 text-[10px] text-ink-2 hover:border-sky-500/50 hover:text-accent"
              >
                + Save to Watchlist
              </button>
            )}
            {onExecutePaperTrade && signal.action !== "WAIT" && rp.approved && rp.entry_price > 0 ? (
              <button
                type="button"
                onClick={() => onExecutePaperTrade(Math.max(1, calcQty || rp.suggested_quantity || 1))}
                className="rounded border border-gain/40 bg-gain/15 px-2 py-0.5 text-[10px] font-medium text-gain hover:bg-gain/25"
              >
                Practice trade (paper)
              </button>
            ) : onExecutePaperTrade ? (
              <span className="rounded border border-line bg-raised px-2 py-0.5 text-[10px] text-ink-3">
                Practice trade blocked ({signal.action === "WAIT" ? "wait for now" : "risk rules not met"})
              </span>
            ) : null}
          </div>
        </div>
        <div className={`rounded-md border px-3 py-1 font-mono text-xs font-bold ${badgeStyle}`}>
          {friendlyAction(signal.action)}
        </div>
      </div>

      {/* D. AI Analysis Panel (12 Metrics) */}
      <div className="rounded-md border border-line bg-canvas p-3">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-accent">
            AI summary
          </span>
          <span className={`rounded px-1.5 py-0.5 font-mono text-[9px] ${mlBadgeStyle}`}>
            {mlBadgeText}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] tabular-nums">
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">CHANCE OF RISE</div>
            <div className="text-gain">
              {bullProb !== null && bullProb !== undefined ? `${(bullProb * 100).toFixed(1)}%` : "N/A"}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">CHANCE OF FALL</div>
            <div className="text-loss">
              {bearProb !== null && bearProb !== undefined ? `${(bearProb * 100).toFixed(1)}%` : "N/A"}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">MODELS AGREE</div>
            <div className="text-ink">
              {signal.model_agreement !== null && signal.model_agreement !== undefined
                ? `${(signal.model_agreement * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">UNCERTAINTY</div>
            <div className="text-warn">
              {signal.prediction_uncertainty !== null && signal.prediction_uncertainty !== undefined
                ? `${(signal.prediction_uncertainty * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">PAST SAMPLE</div>
            <div className="text-ink">
              {signal.evidence_sample_size != null && signal.evidence_sample_size > 0
                ? `n=${signal.evidence_sample_size}`
                : "no data yet"}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">LIKELY RANGE</div>
            <div className="text-ink">
              {signal.evidence_ci_low_pct != null && signal.evidence_ci_high_pct != null
                ? `${signal.evidence_ci_low_pct.toFixed(1)}%–${signal.evidence_ci_high_pct.toFixed(1)}%`
                : "N/A"}
            </div>
          </div>
          <div className="col-span-2 rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">ML BASE RATE (HURDLE)</div>
            <div className="text-ink">
              {`${(mlPositiveRate * 100).toFixed(1)}% bull / ${((1 - mlPositiveRate) * 100).toFixed(1)}% bear`}
            </div>
          </div>
        </div>

        <p className="mt-2 rounded border border-line bg-canvas/60 p-2 text-[10px] leading-relaxed text-ink-3">
          <span className="font-semibold text-ink-2">How to read this:</span> These are research
          ideas with no proven profit edge, not investment advice. Check the{" "}
          <span className="text-ink-2">past sample</span> and{" "}
          <span className="text-ink-2">likely range</span> before you trust a setup. A small or
          zero sample means it is not proven yet. See the{" "}
          <a
            href="/docs/edge_validation_report.md"
            target="_blank"
            rel="noreferrer"
            className="text-accent underline hover:text-accent"
          >
            evidence summary
          </a>
          .
        </p>

        <div className="mt-2 space-y-1 text-[11px] text-ink-2">
          <div className="flex justify-between">
            <span className="text-ink-3">Strategy:</span>
            <span className="font-mono text-ink">{friendlyStrategy(canonicalStrategy)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-ink-3">Market mood:</span>
            <span className="font-mono text-accent">{friendlyRegime(signal.regime)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-ink-3">Higher timeframes:</span>
            <span className="font-mono text-ink">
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
              <div className="rounded border border-warn/25 bg-warn/10 p-1.5 text-[10px] text-warn">
                Warning: {mlPrediction.readiness_reason}
              </div>
            )}
            {(rp.risk_warnings ?? []).map((w, idx) => (
              <div key={idx} className="rounded border border-warn/25 bg-warn/10 p-1.5 text-[10px] text-warn">
                Risk Notice: {w}
              </div>
            ))}
            {rp.rejection_reason && (
              <div className="rounded border border-loss/25 bg-loss/10 p-1.5 text-[10px] text-loss">
                Risk Gate: {rp.rejection_reason}
              </div>
            )}
          </div>
        )}
      </div>

      {/* E2. Arbitration Trace & Lifecycle (why the signal is WAIT or directional) */}
      {((signal.stage_trace?.length ?? 0) > 0 || signal.lifecycle_state) && (
        <div className="rounded-md border border-line bg-canvas p-3">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-ink-2">
              Decision trail
            </span>
            {signal.lifecycle_state && (
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  ["TARGET_HIT", "ACTIVE", "TRIGGERED"].includes(signal.lifecycle_state)
                    ? "bg-gain/15 text-gain"
                    : ["STOP_HIT", "INVALIDATED", "EXPIRED"].includes(signal.lifecycle_state)
                      ? "bg-loss/15 text-loss"
                      : "bg-raised text-ink-2"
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
                      ? "bg-ink-3"
                      : step.passed
                        ? "bg-emerald-400"
                        : "bg-rose-400"
                  }`}
                />
                <div className="min-w-0">
                  <span className="font-mono text-ink-2">{step.stage}</span>
                  <span className="text-ink-3"> — {step.detail}</span>
                </div>
              </div>
            ))}
            {(signal.reasons_block?.length ?? 0) > 0 && (
              <div className="mt-1 rounded border border-loss/25 bg-loss/10 p-1.5 text-[10px] text-loss">
                Blocked: {signal.reasons_block!.slice(0, 3).join(" | ")}
                {(signal.reasons_block!.length > 3 ? ` +${signal.reasons_block!.length - 3} more` : "")}
              </div>
            )}
          </div>
        </div>
      )}

      {/* F. Signal Trade Setup & Targets */}
      <div className="rounded-md border border-line bg-canvas p-3">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-gain">
            Trade plan
          </span>
          <span className={`font-mono text-[10px] ${rp.approved ? "text-gain" : "text-loss"}`}>
            {rp.approved
              ? sizeMult < 1
                ? `RISK APPROVED (${(sizeMult * 100).toFixed(0)}% SIZE)`
                : "RISK APPROVED"
              : "CAPITAL PRESERVED"}
          </span>
        </div>
        <div className="divide-y divide-line/60">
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
            label="Entry zone"
            value={
              rp.entry_zone && rp.entry_zone.length === 2
                ? `${formatINR(rp.entry_zone[0])} – ${formatINR(rp.entry_zone[1])}`
                : formatINR(rp.entry_price)
            }
          />
          <RiskRow label="Stop loss (exit if wrong)" value={formatINR(rp.stop_loss)} tone="bear" />
          <RiskRow
            label={rp.capped_at_htf_level ? "Target 1 (HTF Cap)" : "Target 1"}
            value={formatINR(rp.target_1)}
            tone="bull"
          />
          <RiskRow label="Target 2" value={formatINR(rp.target_2)} tone="bull" />
          <RiskRow label="Target 3" value={formatINR(rp.target_3)} tone="bull" />
          <RiskRow
            label="Reward per ₹1 risk"
            value={rp.risk_reward_ratio ? `1 : ${rp.risk_reward_ratio.toFixed(2)}` : "—"}
            tone="accent"
          />
          <RiskRow
            label="Expected Return"
            value={rp.expected_return_pct ? `${rp.expected_return_pct.toFixed(2)}%` : "—"}
            tone="bull"
          />
          <RiskRow
            label="Most you can lose (1%)"
            value={formatINR(rp.max_loss_inr)}
            tone="bear"
          />
          <RiskRow
            label="Expected hold"
            value={signal.expected_holding_period || signal.horizon}
          />
        </div>
        {signal.invalidation_condition && (
          <div className="mt-2 rounded border border-line bg-raised/70 p-2 text-[10px] text-loss">
            Invalidation: {signal.invalidation_condition}
          </div>
        )}
      </div>

      {/* Interactive Position Quantity Calculator */}
      <div className="rounded-md border border-line bg-canvas p-3">
        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-ink-2">
          How many shares to practice with
        </div>
        <div className="grid grid-cols-2 gap-2 text-[10px] text-ink-3">
          <label className="flex flex-col gap-0.5">
            Account size (₹)
            <input
              type="number"
              min={1000}
              step={10000}
              value={capitalInr}
              onChange={(e) => setCapitalInr(Math.max(1000, Number(e.target.value) || 0))}
              className="rounded border border-line bg-panel px-2 py-1 font-mono text-xs text-ink"
            />
          </label>
          <label className="flex flex-col gap-0.5">
            Risk per trade (%)
            <input
              type="number"
              min={0.1}
              max={5}
              step={0.25}
              value={riskPct}
              onChange={(e) => setRiskPct(Math.max(0.1, Number(e.target.value) || 0.5))}
              className="rounded border border-line bg-panel px-2 py-1 font-mono text-xs text-ink"
            />
          </label>
        </div>
        <div className="mt-2 grid grid-cols-3 gap-1.5 font-mono text-[10px]">
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">SUGGESTED QTY</div>
            <div className="font-semibold text-accent">
              {serverAudit ? serverAudit.sizing.final_quantity : calcQty} sh
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">EXPOSURE</div>
            <div className="text-ink">
              ₹
              {(serverAudit
                ? serverAudit.sizing.allocated_capital_inr
                : calcAllocInr
              ).toLocaleString("en-IN", { maximumFractionDigits: 0 })}
            </div>
          </div>
          <div className="rounded bg-raised px-2 py-1">
            <div className="text-[9px] text-ink-3">MAX LOSS</div>
            <div className="text-loss">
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
          className="mt-2 w-full rounded border border-accent/40 bg-accent/15 py-1 text-[11px] font-medium text-accent hover:bg-accent/25 disabled:opacity-40"
        >
          {auditingSize
            ? "Checking costs and risk rules…"
            : "Check costs and risk rules"}
        </button>

        {serverAudit && (
          <div className="mt-2 space-y-1.5 rounded border border-line bg-raised/70 p-2 text-[10px]">
            <div className="flex items-center justify-between font-mono">
              <span className="text-ink-3">
                Raw {serverAudit.sizing.raw_quantity} → Cost-Adj {serverAudit.sizing.cost_adjusted_quantity} → Liq Cap {serverAudit.sizing.liquidity_capped_quantity}
              </span>
              <span className="text-warn">
                Cost ₹{serverAudit.sizing.est_execution_cost_inr} ({serverAudit.sizing.est_cost_bps} bps)
              </span>
            </div>
            <div className="flex items-center justify-between font-mono">
              <span className="text-ink-3">
                Max Corr: {serverAudit.correlation.max_correlation.toFixed(2)}
                {serverAudit.correlation.correlated_with ? ` (${serverAudit.correlation.correlated_with})` : ""}
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-semibold ${
                  serverAudit.risk_audit.approved
                    ? "bg-gain/15 text-gain"
                    : "bg-loss/15 text-loss"
                }`}
              >
                {serverAudit.risk_audit.approved ? "RISK AUDIT PASSED" : "RISK BLOCKED"}
              </span>
            </div>
            {serverAudit.risk_audit.blocks.length > 0 && (
              <div className="text-loss">Blocked: {serverAudit.risk_audit.blocks.join(" | ")}</div>
            )}
            <div className="grid grid-cols-2 gap-1 pt-1">
              {serverAudit.risk_audit.checks.map((ck) => (
                <div key={ck.rule} className="truncate font-mono text-[9px]" title={ck.detail}>
                  <span className={ck.passed ? "text-gain" : "text-loss"}>
                    {ck.passed ? "✓" : "✗"}
                  </span>{" "}
                  <span className="text-ink-3">{ck.rule}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Engine Confluence */}
      <details className="group rounded-md border border-line bg-canvas p-3">
        <summary className="flex cursor-pointer list-none items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-2 [&::-webkit-details-marker]:hidden">
          What each engine says
          <span className="text-[10px] font-normal normal-case text-ink-3 group-open:hidden">Show</span>
          <span className="hidden text-[10px] font-normal normal-case text-ink-3 group-open:inline">Hide</span>
        </summary>
        <div className="mt-2 space-y-1.5">
          {compEntries.map(([name, val]) => {
            const pct = Math.min(100, Math.abs(val));
            const pos = val >= 0;
            return (
              <div key={name} className="text-[11px]">
                <div className="flex justify-between font-mono">
                  <span className="uppercase text-ink-3">{name}</span>
                  <span className={pos ? "text-gain" : "text-loss"}>
                    {pos ? "+" : ""}
                    {val.toFixed(1)}
                  </span>
                </div>
                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded bg-raised">
                  <div
                    className={`h-full ${pos ? "bg-gain/80" : "bg-red-500/80"}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </details>

      {/* SMC & ICT Context */}
      {(smc || ict) && (
        <details className="group rounded-md border border-line bg-canvas p-3 text-[11px]">
          <summary className="flex cursor-pointer list-none items-center justify-between font-semibold uppercase tracking-wider text-ink-2 [&::-webkit-details-marker]:hidden">
            Big-player footprints (advanced)
            <span className="text-[10px] font-normal normal-case text-ink-3 group-open:hidden">Show</span>
            <span className="hidden text-[10px] font-normal normal-case text-ink-3 group-open:inline">Hide</span>
          </summary>
          <div className="mt-2 grid grid-cols-2 gap-1.5 font-mono text-[11px]">
            <div className="rounded bg-raised px-2 py-1 text-ink-2">
              Zone: <span className="text-accent">{String(ict?.zone ?? "—")}</span>
            </div>
            <div className="rounded bg-raised px-2 py-1 text-ink-2">
              CHoCH: <span className="text-ink">{String(smc?.choch_detected ?? "NONE")}</span>
            </div>
            <div className="rounded bg-raised px-2 py-1 text-ink-2">
              Bull FVG: <span className="text-gain">{String(smc?.unfilled_bullish_fvg_count ?? 0)}</span>
            </div>
            <div className="rounded bg-raised px-2 py-1 text-ink-2">
              Bear FVG: <span className="text-loss">{String(smc?.unfilled_bearish_fvg_count ?? 0)}</span>
            </div>
          </div>
        </details>
      )}

      {/* SHAP Feature Drivers */}
      {shapEntries.length > 0 && (
        <details className="group rounded-md border border-line bg-canvas p-3">
          <summary className="flex cursor-pointer list-none items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-2 [&::-webkit-details-marker]:hidden">
            What drove the AI score (advanced)
            <span className="text-[10px] font-normal normal-case text-ink-3 group-open:hidden">Show</span>
            <span className="hidden text-[10px] font-normal normal-case text-ink-3 group-open:inline">Hide</span>
          </summary>
          <div className="mt-2 space-y-1 font-mono text-[11px]">
            {shapEntries.map(([feat, weight]) => (
              <div key={feat} className="flex justify-between">
                <span className="text-ink-3">{feat}</span>
                <span className={weight >= 0 ? "text-gain" : "text-loss"}>
                  {weight >= 0 ? "+" : ""}
                  {weight.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </details>
      )}

      {/* Reasons Behind Prediction */}
      {(signal.entry_quality_gates?.length ?? 0) > 0 && (
        <details className="group rounded-md border border-line bg-canvas p-3">
          <summary className="flex cursor-pointer list-none items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-2 [&::-webkit-details-marker]:hidden">
            <span>
              Safety checks
              <span className="ml-1 font-mono text-[10px] normal-case text-accent">
                {signal.entry_quality_gates!.filter((g) => g.passed).length}/
                {signal.entry_quality_gates!.length} passed
              </span>
            </span>
            <span className="text-[10px] font-normal normal-case text-ink-3 group-open:hidden">Show</span>
            <span className="hidden text-[10px] font-normal normal-case text-ink-3 group-open:inline">Hide</span>
          </summary>
          <div className="mt-2 space-y-1 text-[10px]">
            {signal.entry_quality_gates!.map((g) => (
              <div key={g.gate} className="flex items-start gap-1.5">
                <span className={g.passed ? "text-gain" : "text-loss"}>
                  {g.passed ? "✓" : "✗"}
                </span>
                <div>
                  <span className="font-mono text-ink-2">{g.gate}: </span>
                  <span className="text-ink-3">{g.reason}</span>
                </div>
              </div>
            ))}
          </div>
        </details>
      )}

      <div className="rounded-md border border-line bg-canvas p-3">
        <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-2">
          Why this idea
        </div>
        <ul className="space-y-1.5 text-[11px] leading-relaxed text-ink-2">
          {signal.rationale.map((line, idx) => (
            <li key={idx} className="flex gap-1.5">
              <span className="text-accent">•</span>
              <span>{line}</span>
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}
