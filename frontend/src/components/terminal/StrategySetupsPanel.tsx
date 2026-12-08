"use client";

import { useState } from "react";
import type { StrategySetup } from "@/types/market";

interface StrategySetupsPanelProps {
  selectedStrategy?: StrategySetup | null;
  selectionRationale?: string[];
  confirmed: StrategySetup[];
  unconfirmed: StrategySetup[];
}

export function StrategySetupsPanel({
  selectedStrategy,
  selectionRationale,
  confirmed,
  unconfirmed,
}: StrategySetupsPanelProps) {
  const [view, setView] = useState<"CONFIRMED" | "WATCHLIST">("CONFIRMED");
  const rows = view === "CONFIRMED" ? confirmed : unconfirmed;

  return (
    <div className="rounded-lg border border-slate-800/90 bg-[#0f1623]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-4 py-2.5">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Dynamic Multi-Horizon Strategy Intelligence
          </h3>
          <p className="text-[11px] text-slate-500">
            Selects best validated strategy by regime, volatility, sector, MTF & execution edge
          </p>
        </div>

        <div className="flex items-center gap-1 rounded border border-slate-800 bg-[#0b0f17] p-0.5 font-mono text-[10px]">
          <button
            onClick={() => setView("CONFIRMED")}
            className={`rounded px-2 py-1 ${
              view === "CONFIRMED"
                ? "bg-emerald-500/20 text-emerald-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            CONFIRMED ({confirmed.length})
          </button>
          <button
            onClick={() => setView("WATCHLIST")}
            className={`rounded px-2 py-1 ${
              view === "WATCHLIST"
                ? "bg-slate-700 text-slate-200"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            UNCONFIRMED WATCH ({unconfirmed.length})
          </button>
        </div>
      </div>

      {/* Dynamic Selector Banner */}
      <div className="border-b border-slate-800/80 bg-[#0b0f17]/70 px-4 py-2.5 text-xs">
        {selectedStrategy ? (
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="rounded bg-sky-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-300">
                  SELECTED BEST
                </span>
                <span className="font-mono font-semibold text-slate-100">
                  {selectedStrategy.strategy_name}
                </span>
                <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                  {selectedStrategy.expected_holding_period || selectedStrategy.horizon}
                </span>
              </div>
              <span className="font-mono text-[11px] text-sky-400">
                Selector Score: {selectedStrategy.selection_score?.toFixed(1) ?? "—"}
              </span>
            </div>
            {selectionRationale && selectionRationale.length > 0 && (
              <ul className="mt-1.5 space-y-0.5 text-[11px] text-slate-400">
                {selectionRationale.map((line, i) => (
                  <li key={i}>• {line}</li>
                ))}
              </ul>
            )}
          </div>
        ) : (
          <div className="text-[11px] text-slate-400">
            {selectionRationale?.[0] || "No validated strategy cleared dynamic confirmation gates."}
          </div>
        )}
      </div>

      <div className="divide-y divide-slate-800/60">
        {rows.length === 0 ? (
          <div className="px-4 py-6 text-center text-xs text-slate-500">
            {view === "CONFIRMED"
              ? "No horizon strategy setups currently meet full confirmation thresholds."
              : "No unconfirmed candidate setups detected on current bar."}
          </div>
        ) : (
          rows.map((s) => {
            const bull = s.direction === "BULLISH";
            return (
              <div key={s.strategy_name} className="p-3.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold text-slate-100">
                      {s.strategy_name}
                    </span>
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-bold ${
                        bull
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
                          : "border-red-500/40 bg-red-500/15 text-red-400"
                      }`}
                    >
                      {s.direction}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                      Conf {s.confidence_score.toFixed(0)}%
                    </span>
                    {s.volume_confirmation && (
                      <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300">
                        VOL OK
                      </span>
                    )}
                    {s.higher_timeframe_confirmation && (
                      <span className="rounded bg-sky-500/10 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                        HTF OK
                      </span>
                    )}
                  </div>

                  <div className="font-mono text-[11px] tabular-nums text-slate-300">
                    Entry ₹{s.entry_price.toFixed(2)} • SL{" "}
                    <span className="text-red-400">₹{s.stop_loss_reference.toFixed(2)}</span> • T1{" "}
                    <span className="text-emerald-400">₹{s.target_reference.toFixed(2)}</span>
                    {s.risk_reward_ratio ? ` (R:R 1:${s.risk_reward_ratio.toFixed(2)})` : ""}
                  </div>
                </div>

                <div className="mt-1.5 grid grid-cols-1 gap-1 text-[11px] text-slate-400 md:grid-cols-2">
                  <div>
                    <span className="text-slate-500">Condition: </span>
                    <span className="text-slate-300">{s.entry_condition}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Invalidation: </span>
                    <span className="text-slate-300">{s.invalidating_condition}</span>
                  </div>
                </div>

                <div className="mt-1.5 flex flex-wrap gap-4 font-mono text-[10px] tabular-nums text-slate-400">
                  {Number(s.historical_performance.trades ?? 0) >= 30 ? (
                    <>
                      <span>
                        Causal ({s.historical_performance.trades} trades): Win{" "}
                        <span className="text-slate-200">
                          {s.historical_performance.win_rate_pct ?? 0}%
                        </span>
                        {s.historical_performance.wilson_lower_pct !== undefined && (
                          <span className="text-slate-500">
                            {" "}[95% CI {String(s.historical_performance.wilson_lower_pct)}–{String(s.historical_performance.wilson_upper_pct)}%]
                          </span>
                        )}
                      </span>
                      <span>
                        Avg Ret:{" "}
                        <span
                          className={
                            (s.historical_performance.avg_return_pct ?? 0) >= 0
                              ? "text-emerald-400"
                              : "text-red-400"
                          }
                        >
                          {s.historical_performance.avg_return_pct ?? 0}%
                        </span>
                      </span>
                      <span>
                        Profit Factor:{" "}
                        <span className="text-sky-300">
                          {s.historical_performance.profit_factor ?? 0}
                        </span>
                      </span>
                    </>
                  ) : (
                    <span className="text-amber-300/90">
                      Sample N={s.historical_performance.trades ?? 0} &lt; 30 minimum (historical stats suppressed)
                    </span>
                  )}
                  {s.target_probability !== null && s.target_probability !== undefined && (
                    <span>
                      P(Target): <span className="text-emerald-300">{(s.target_probability * 100).toFixed(1)}%</span>
                    </span>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </div>
  );
}
