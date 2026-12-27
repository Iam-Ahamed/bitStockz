"use client";

import { ClipboardCheck, ShieldAlert, ShieldCheck } from "lucide-react";
import type { SignalOut } from "@/types/market";
import {
  fmtDateTime,
  fmtPrice,
  friendlyAction,
  friendlyStrategy,
  friendlyV3Action,
  humanize,
} from "@/lib/format";
import { GLOSSARY } from "@/lib/glossary";
import { TermTip } from "./TermTip";

interface StockDecisionCardProps {
  symbol: string;
  exchange: string;
  signal: SignalOut | null;
  forwardTest?: Record<string, unknown> | null;
  loading: boolean;
  onSaveToWatchlist?: (symbol: string, exchange: string) => void;
}

interface V3SignalRow {
  symbol?: string;
  action?: string;
  status?: string;
  reason?: string;
  entry_price?: number | null;
  generated_at?: string;
  signal_date?: string;
}

function Row({
  label,
  value,
  tip,
  tone = "",
}: {
  label: string;
  value: string;
  tip?: { term: string; plain: string };
  tone?: string;
}) {
  return (
    <div className="flex items-baseline justify-between gap-2 border-b border-line/50 py-1 text-xs last:border-b-0">
      <span className="inline-flex shrink-0 items-center gap-1 text-ink-3">
        {label}
        {tip && <TermTip term={tip.term} text={tip.plain} />}
      </span>
      <span className={`num text-right font-medium ${tone || "text-ink"}`}>{value}</span>
    </div>
  );
}

/**
 * Plain-English "Why this stock was or wasn't picked" summary.
 * Strictly separates frozen V3 (PROVISIONAL) from older unvalidated signals.
 */
export function StockDecisionCard({
  symbol,
  exchange,
  signal,
  forwardTest,
  loading,
  onSaveToWatchlist,
}: StockDecisionCardProps) {
  const frozenCfg = (forwardTest?.frozen_config as Record<string, unknown> | undefined) ?? null;
  const v3Signals: V3SignalRow[] = Array.isArray(forwardTest?.signals)
    ? (forwardTest.signals as V3SignalRow[])
    : [];
  const hasV3SignalsField = Array.isArray(forwardTest?.signals);
  const v3Match = v3Signals.find((s) => String(s.symbol ?? "").toUpperCase() === symbol.toUpperCase());

  const hasStop = Boolean(signal?.risk_plan?.stop_loss && signal.risk_plan.stop_loss > 0);
  const hasTarget = Boolean(signal?.risk_plan?.target_1 && signal.risk_plan.target_1 > 0);
  const hasEntry = Boolean(signal?.risk_plan?.entry_price && signal.risk_plan.entry_price > 0);
  const lossPerShare =
    hasStop && hasEntry
      ? Math.abs(signal!.risk_plan.entry_price - (signal!.risk_plan.stop_loss as number))
      : null;

  return (
    <section className="space-y-3" aria-label="Why this stock was or wasn't picked">
      {/* 1. V3 Strategy Check (PROVISIONAL) */}
      <div className="card-soft space-y-2.5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-1.5 text-sm font-semibold text-ink">
            <ShieldCheck className="h-4 w-4 text-warn" aria-hidden="true" />
            V3 paper test check
          </h2>
          <span className="rounded-full border border-warn/35 bg-warn/12 px-2 py-0.5 text-[11px] font-semibold text-warn">
            PROVISIONAL
          </span>
        </div>

        {!hasV3SignalsField ? (
          <div className="rounded-lg border border-dashed border-warn/35 bg-warn/5 p-3 text-xs text-ink-2">
            <div className="flex items-center gap-1.5 font-semibold text-ink">
              <ClipboardCheck className="h-3.5 w-3.5 text-warn" aria-hidden="true" />
              V3 pick data isn&apos;t available on this computer
            </div>
            <p className="mt-1 leading-relaxed">
              We can&apos;t check whether <strong className="num text-ink">{symbol}</strong> was
              picked or skipped by V3 right now. No ranking or score is guessed here.
            </p>
          </div>
        ) : v3Match ? (
          <div className="space-y-1.5 rounded-lg border border-line bg-canvas/50 p-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-ink">{friendlyV3Action(v3Match.action)}</span>
              <span className="num text-ink-3">{humanize(v3Match.status ?? "PENDING")}</span>
            </div>
            {v3Match.reason && <p className="text-ink-2">{v3Match.reason}</p>}
            <Row
              label="Data time"
              value={fmtDateTime(v3Match.generated_at ?? v3Match.signal_date)}
            />
          </div>
        ) : (
          <p className="text-xs leading-relaxed text-ink-2">
            <strong className="num text-ink">{symbol}</strong> is not currently in the saved V3
            paper-test signal list.
          </p>
        )}

        {frozenCfg && (
          <p className="text-[11px] text-ink-3">
            Frozen rules: <span className="num">{String(frozenCfg.strategy_id ?? "R_XSEC_RS_MONTHLY_V3")}</span>{" "}
            v{String(frozenCfg.version ?? "1.1.0")} · Paper testing only · Auto-trading OFF.
          </p>
        )}
      </div>

      {/* 2. Older Unvalidated Signal Check */}
      <div className="card-soft space-y-2.5 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-1.5 text-sm font-semibold text-ink">
            <ShieldAlert className="h-4 w-4 text-loss" aria-hidden="true" />
            Older signal check
          </h2>
          <span className="rounded-full border border-loss/35 bg-loss/10 px-2 py-0.5 text-[11px] font-semibold text-loss">
            Unvalidated
          </span>
        </div>

        {loading && !signal ? (
          <div className="h-24 animate-pulse rounded-lg bg-raised" aria-busy="true" />
        ) : !signal ? (
          <p className="text-xs text-ink-3">
            No older analysis is loaded for <span className="num text-ink">{symbol}</span> yet.
            Make sure the local data server is running, then try Refresh.
          </p>
        ) : (
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="rounded-full border border-line bg-raised px-2.5 py-0.5 text-xs font-semibold text-ink">
                {friendlyAction(signal.action)}
              </span>
              {onSaveToWatchlist && (
                <button
                  type="button"
                  onClick={() => onSaveToWatchlist(symbol, exchange)}
                  className="rounded-lg border border-line bg-panel px-2.5 py-1 text-xs font-medium text-ink-2 hover:border-accent/40 hover:text-ink"
                >
                  + Watchlist
                </button>
              )}
            </div>

            {signal.rationale && signal.rationale.length > 0 && (
              <ul className="space-y-1 text-xs leading-relaxed text-ink-2">
                {signal.rationale.slice(0, 3).map((line, i) => (
                  <li key={i} className="flex gap-1.5">
                    <span className="text-accent">•</span>
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            )}

            {signal.blocking_reasons && signal.blocking_reasons.length > 0 && (
              <div className="rounded-lg border border-warn/30 bg-warn/10 p-2.5 text-xs text-warn">
                <div className="font-semibold">Why it wasn&apos;t picked:</div>
                <ul className="mt-1 space-y-0.5 text-ink-2">
                  {signal.blocking_reasons.slice(0, 3).map((r, i) => (
                    <li key={i}>• {r}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="rounded-lg border border-line bg-canvas/50 px-3 py-1.5">
              {hasEntry && <Row label="Entry" value={fmtPrice(signal.risk_plan.entry_price)} />}
              {hasStop && (
                <Row
                  label="Stop-loss"
                  value={fmtPrice(signal.risk_plan.stop_loss)}
                  tip={GLOSSARY.stop_loss}
                  tone="text-loss"
                />
              )}
              {hasTarget && (
                <Row label="Target" value={fmtPrice(signal.risk_plan.target_1)} tone="text-gain" />
              )}
              {lossPerShare !== null && (
                <Row label="Possible loss (1 share)" value={fmtPrice(lossPerShare)} tone="text-loss" />
              )}
              <Row label="Strategy" value={friendlyStrategy(signal.strategy_name)} />
              <Row label="Data time" value={fmtDateTime(signal.generated_at)} />
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
