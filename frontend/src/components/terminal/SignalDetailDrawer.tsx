"use client";

import type { ReactNode } from "react";
import { fmtPct, fmtPrice, fmtProb, fmtTime, humanize } from "@/lib/format";
import type { ScreenerItem } from "@/types/market";

export function freshnessLabel(item: ScreenerItem): string {
  if (item.data_freshness_label) return humanize(item.data_freshness_label);
  if (item.is_stale) return "Stale, blocked";
  if (item.is_delayed_data) return "Delayed end of day";
  return "Live";
}

export function freshnessTone(item: ScreenerItem): string {
  if (item.data_freshness_label === "STALE_BLOCKED" || item.is_stale) return "text-loss";
  if (item.data_freshness_label === "DELAYED_EOD" || item.is_delayed_data) return "text-warn";
  return "text-gain";
}

function DetailCard({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-canvas/60 p-3">
      <div className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-ink-2">{title}</div>
      {children}
    </div>
  );
}

function KeyValue({ label, value, tone = "" }: { label: string; value: ReactNode; tone?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-0.5 text-xs">
      <span className="text-ink-3">{label}</span>
      <span className={`num min-w-0 truncate text-right ${tone || "text-ink"}`}>{value}</span>
    </div>
  );
}

export function SignalDetailDrawer({ item }: { item: ScreenerItem }) {
  const blocked = item.reasons_block ?? [];
  const passed = item.reasons_pass ?? [];
  const gates = item.entry_quality_gates ?? [];

  return (
    <div className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        <DetailCard title="Why this stock">
          {item.why_selected.length === 0 ? (
            <p className="text-xs text-ink-3">No reasons were recorded.</p>
          ) : (
            <ul className="space-y-1 text-xs text-ink-2">
              {item.why_selected.slice(0, 6).map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-accent">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          )}
        </DetailCard>

        <DetailCard title="Trade plan">
          <KeyValue
            label="Entry zone"
            value={
              item.entry_zone.length === 2
                ? `${fmtPrice(item.entry_zone[0])} – ${fmtPrice(item.entry_zone[1])}`
                : fmtPrice(item.entry_price)
            }
          />
          <KeyValue label="Stop loss" value={fmtPrice(item.stop_loss)} tone="text-loss" />
          <KeyValue label="Target 1" value={fmtPrice(item.target_1)} tone="text-gain" />
          <KeyValue label="Target 2" value={fmtPrice(item.target_2)} tone="text-gain" />
          <KeyValue label="Target 3" value={fmtPrice(item.target_3)} tone="text-gain" />
          <KeyValue
            label="Risk : reward"
            value={item.risk_reward_ratio !== null ? `1 : ${item.risk_reward_ratio.toFixed(2)}` : "—"}
            tone="text-accent"
          />
        </DetailCard>

        <DetailCard title="Model and data">
          <KeyValue label="Ranking score" value={`${item.ranking_score.toFixed(1)} / 100`} />
          <KeyValue label="AI probability" value={fmtProb(item.calibrated_ml_probability, 1)} />
          <KeyValue label="Target 1 before stop" value={fmtProb(item.prob_target1_before_sl)} />
          <KeyValue label="Model agreement" value={fmtProb(item.model_agreement)} />
          <KeyValue label="Prediction uncertainty" value={fmtProb(item.prediction_uncertainty)} />
          <KeyValue
            label="Ledger sample"
            value={
              item.evidence_sample_size != null && item.evidence_sample_size > 0
                ? `n=${item.evidence_sample_size}`
                : "n=0 (unvalidated)"
            }
          />
          <KeyValue
            label="95% Wilson CI"
            value={
              item.evidence_ci_low_pct != null && item.evidence_ci_high_pct != null
                ? `${item.evidence_ci_low_pct.toFixed(1)}%–${item.evidence_ci_high_pct.toFixed(1)}%`
                : "—"
            }
          />
          <KeyValue
            label="Prediction reliability"
            value={
              item.prediction_reliability !== null
                ? `${item.prediction_reliability.toFixed(0)} / 100`
                : "—"
            }
          />
          <KeyValue label="Relative volume" value={`${item.relative_volume.toFixed(2)}×`} />
          <KeyValue label="Avg turnover" value={`₹${item.avg_daily_turnover_cr.toFixed(1)} Cr`} />
        </DetailCard>

        <DetailCard title="Validation">
          <KeyValue label="MTF alignment" value={humanize(item.mtf_alignment_summary)} />
          <KeyValue label="Sector strength" value={fmtPct(item.sector_strength_pct)} />
          <KeyValue label="Relative strength" value={fmtPct(item.relative_strength_pct)} />
          <KeyValue label="Lifecycle" value={humanize(item.lifecycle_state) || "—"} />
          <KeyValue label="Signal status" value={humanize(item.signal_status)} />
          <KeyValue label="Data freshness" value={freshnessLabel(item)} tone={freshnessTone(item)} />
          <KeyValue label="Last update" value={fmtTime(item.last_data_update)} />
        </DetailCard>
      </div>

      <div className="grid gap-3 md:grid-cols-3">
        <DetailCard title="Invalidation">
          <p className="text-xs text-ink-2">{item.invalidation_condition || "Not recorded."}</p>
        </DetailCard>

        <DetailCard title="Entry quality gates">
          {gates.length === 0 ? (
            <p className="text-xs text-ink-3">No gates recorded.</p>
          ) : (
            <ul className="space-y-1 text-xs">
              {gates.map((g, i) => (
                <li key={`${g.gate}-${i}`} className="flex gap-1.5">
                  <span className={g.passed === false ? "text-loss" : "text-gain"}>
                    {g.passed === false ? "✕" : "✓"}
                  </span>
                  <span className="text-ink-2">
                    <span className="num text-ink">{g.gate ?? "Gate"}</span>
                    {g.reason ? ` — ${g.reason}` : ""}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </DetailCard>

        <DetailCard title={item.action === "WAIT" ? "Why wait" : "Passed checks"}>
          {item.action === "WAIT" && blocked.length > 0 ? (
            <ul className="space-y-1 text-xs text-ink-2">
              {blocked.map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-warn">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          ) : passed.length > 0 ? (
            <ul className="space-y-1 text-xs text-ink-2">
              {passed.slice(0, 4).map((reason, i) => (
                <li key={i} className="flex gap-1.5">
                  <span className="text-gain">•</span>
                  <span>{reason}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-ink-3">No extra checks were recorded.</p>
          )}
        </DetailCard>
      </div>
    </div>
  );
}
