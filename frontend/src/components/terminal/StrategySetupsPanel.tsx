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
    <details className="group rounded-xl border border-line bg-panel">
      <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 px-4 py-3 [&::-webkit-details-marker]:hidden">
        <div>
          <h3 className="text-sm font-semibold text-ink">Which strategy fits this stock</h3>
          <p className="mt-0.5 text-xs text-ink-3">
            The system picks the best matching playbook for the current market mood.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {selectedStrategy && (
            <span className="num rounded bg-accent/15 px-2 py-0.5 text-[11px] font-medium text-accent">
              {selectedStrategy.strategy_name}
            </span>
          )}
          <span className="text-xs text-ink-3 group-open:hidden">Show</span>
          <span className="hidden text-xs text-ink-3 group-open:inline">Hide</span>
        </div>
      </summary>

      <div className="border-t border-line">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5">
          <div className="flex items-center gap-1 rounded-lg bg-canvas p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setView("CONFIRMED")}
              className={`rounded-md px-2 py-1 ${
                view === "CONFIRMED"
                  ? "bg-gain/15 font-medium text-gain"
                  : "text-ink-3 hover:text-ink"
              }`}
            >
              Confirmed ({confirmed.length})
            </button>
            <button
              type="button"
              onClick={() => setView("WATCHLIST")}
              className={`rounded-md px-2 py-1 ${
                view === "WATCHLIST"
                  ? "bg-raised font-medium text-ink"
                  : "text-ink-3 hover:text-ink"
              }`}
            >
              Watch only ({unconfirmed.length})
            </button>
          </div>
        </div>

        {/* Best fit summary */}
        <div className="border-y border-line bg-canvas/50 px-4 py-2.5 text-xs">
          {selectedStrategy ? (
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-semibold text-accent">
                    Best fit
                  </span>
                  <span className="num font-semibold text-ink">
                    {selectedStrategy.strategy_name}
                  </span>
                  <span className="rounded bg-raised px-1.5 py-0.5 text-[10px] text-ink-2">
                    {selectedStrategy.expected_holding_period || selectedStrategy.horizon}
                  </span>
                </div>
                <span className="num text-[11px] text-accent">
                  Fit score: {selectedStrategy.selection_score?.toFixed(1) ?? "—"}
                </span>
              </div>
              {selectionRationale && selectionRationale.length > 0 && (
                <ul className="mt-1.5 space-y-0.5 text-[11px] text-ink-3">
                  {selectionRationale.map((line, i) => (
                    <li key={i}>• {line}</li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <div className="text-[11px] text-ink-3">
              {selectionRationale?.[0] || "No strategy passed all checks right now."}
            </div>
          )}
        </div>

        <div className="divide-y divide-line/60">
          {rows.length === 0 ? (
            <div className="px-4 py-6 text-center text-xs text-ink-3">
              {view === "CONFIRMED"
                ? "No strategy meets all checks right now."
                : "No watch-only setups on the current bar."}
            </div>
          ) : (
            rows.map((s) => {
              const bull = s.direction === "BULLISH";
              return (
                <div key={s.strategy_name} className="p-3.5 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="num font-semibold text-ink">{s.strategy_name}</span>
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${
                          bull
                            ? "border-gain/40 bg-gain/15 text-gain"
                            : "border-loss/40 bg-loss/15 text-loss"
                        }`}
                      >
                        {bull ? "UP" : "DOWN"}
                      </span>
                      <span className="rounded bg-raised px-1.5 py-0.5 text-[10px] text-accent">
                        Confidence {s.confidence_score.toFixed(0)}%
                      </span>
                      {s.volume_confirmation && (
                        <span className="rounded bg-gain/10 px-1.5 py-0.5 text-[10px] text-gain">
                          Volume ok
                        </span>
                      )}
                      {s.higher_timeframe_confirmation && (
                        <span className="rounded bg-accent/10 px-1.5 py-0.5 text-[10px] text-accent">
                          Higher timeframe ok
                        </span>
                      )}
                    </div>

                    <div className="num text-[11px] tabular-nums text-ink-2">
                      Entry ₹{s.entry_price.toFixed(2)} • Stop{" "}
                      <span className="text-loss">₹{s.stop_loss_reference.toFixed(2)}</span> • Target{" "}
                      <span className="text-gain">₹{s.target_reference.toFixed(2)}</span>
                      {s.risk_reward_ratio ? ` (1 : ${s.risk_reward_ratio.toFixed(2)})` : ""}
                    </div>
                  </div>

                  <div className="mt-1.5 grid grid-cols-1 gap-1 text-[11px] text-ink-3 md:grid-cols-2">
                    <div>
                      <span className="text-ink-3">Entry trigger: </span>
                      <span className="text-ink-2">{s.entry_condition}</span>
                    </div>
                    <div>
                      <span className="text-ink-3">Cancel if: </span>
                      <span className="text-ink-2">{s.invalidating_condition}</span>
                    </div>
                  </div>

                  <div className="mt-1.5 flex flex-wrap gap-4 text-[10px] tabular-nums text-ink-3">
                    {Number(s.historical_performance.trades ?? 0) >= 30 ? (
                      <>
                        <span>
                          Past tests ({s.historical_performance.trades} trades): win{" "}
                          <span className="text-ink">
                            {s.historical_performance.win_rate_pct ?? 0}%
                          </span>
                          {s.historical_performance.wilson_lower_pct !== undefined && (
                            <span className="text-ink-3">
                              {" "}
                              [likely {String(s.historical_performance.wilson_lower_pct)}–
                              {String(s.historical_performance.wilson_upper_pct)}%]
                            </span>
                          )}
                        </span>
                        <span>
                          Avg return:{" "}
                          <span
                            className={
                              (s.historical_performance.avg_return_pct ?? 0) >= 0
                                ? "text-gain"
                                : "text-loss"
                            }
                          >
                            {s.historical_performance.avg_return_pct ?? 0}%
                          </span>
                        </span>
                        <span>
                          Profit factor:{" "}
                          <span className="text-accent">
                            {s.historical_performance.profit_factor ?? 0}
                          </span>
                        </span>
                      </>
                    ) : (
                      <span className="text-warn/90">
                        Only {s.historical_performance.trades ?? 0} past trades (need 30 to show stats)
                      </span>
                    )}
                    {s.target_probability !== null && s.target_probability !== undefined && (
                      <span>
                        Chance to hit target:{" "}
                        <span className="text-gain">{(s.target_probability * 100).toFixed(1)}%</span>
                      </span>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </details>
  );
}
