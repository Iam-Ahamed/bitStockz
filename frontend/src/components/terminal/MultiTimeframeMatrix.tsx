"use client";

import type { BacktestSummary, MTFAlignmentItem } from "@/types/market";

interface MultiTimeframeMatrixProps {
  alignment: MTFAlignmentItem[];
  fullAlignment?: MTFAlignmentItem[];
  weightedScore?: number;
  alignmentQuality?: string;
  backtest: BacktestSummary | null;
}

export function MultiTimeframeMatrix({
  alignment,
  fullAlignment,
  weightedScore,
  alignmentQuality,
  backtest,
}: MultiTimeframeMatrixProps) {
  const displayItems = fullAlignment && fullAlignment.length > 0 ? fullAlignment : alignment;
  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
      {/* Multi-Timeframe Role & Weighted Alignment */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Multi-Timeframe Confirmation
            </h3>
            {alignmentQuality && (
              <p className="font-mono text-[10px] text-sky-400">
                {alignmentQuality} • Weighted: {weightedScore !== undefined ? `${weightedScore >= 0 ? "+" : ""}${weightedScore.toFixed(1)}` : "—"}
              </p>
            )}
          </div>
          <span className="text-[11px] text-slate-500">Weighted Roles</span>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-7">
          {displayItems.length === 0 ? (
            <div className="col-span-full py-4 text-center text-xs text-slate-500">
              No MTF snapshots available.
            </div>
          ) : (
            displayItems.map((item) => {
              const tone =
                item.bias === "BULLISH"
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-400"
                  : item.bias === "BEARISH"
                    ? "border-red-500/30 bg-red-500/10 text-red-400"
                    : item.bias === "UNCERTAIN"
                      ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                      : "border-slate-700 bg-slate-800/40 text-slate-300";
              return (
                <div
                  key={item.timeframe}
                  className="rounded border border-slate-800 bg-[#0b0f17] p-2.5"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs font-semibold text-slate-200">
                      {item.timeframe}
                    </span>
                    <span className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${tone}`}>
                      {item.bias}
                    </span>
                  </div>
                  {item.role && (
                    <div className="mt-1 truncate font-mono text-[9px] text-sky-300/80" title={item.role}>
                      {item.role.replaceAll("_", " ")}
                    </div>
                  )}
                  <div className="mt-1.5 space-y-0.5 font-mono text-[10px] tabular-nums text-slate-400">
                    <div>
                      RSI {item.rsi_14?.toFixed(0) ?? "—"} • ADX {item.adx_14?.toFixed(0) ?? "—"}
                    </div>
                    <div>
                      Wt {item.weight ? `${(item.weight * 100).toFixed(0)}%` : "—"} • Score{" "}
                      {item.score >= 0 ? "+" : ""}
                      {item.score.toFixed(0)}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Empirical Strategy Backtest */}
      <div className="rounded-lg border border-slate-800/90 bg-[#0f1623] p-3.5">
        <div className="mb-2.5 flex items-center justify-between">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            Empirical Strategy Validation
          </h3>
          <span className="font-mono text-[11px] text-slate-500">
            {backtest ? `${backtest.bars_evaluated} bars` : "Walk-forward"}
          </span>
        </div>

        {!backtest ? (
          <div className="py-5 text-center text-xs text-slate-500">
            Backtest runs on historical windows with 50+ bars.
          </div>
        ) : (
          <div className="grid grid-cols-3 gap-2 font-mono tabular-nums">
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Net Return</div>
              <div
                className={`mt-1 text-sm font-semibold ${
                  backtest.total_return_pct >= 0 ? "text-emerald-400" : "text-red-400"
                }`}
              >
                {backtest.total_return_pct >= 0 ? "+" : ""}
                {backtest.total_return_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Win Rate</div>
              <div className="mt-1 text-sm font-semibold text-slate-100">
                {backtest.win_rate_pct.toFixed(1)}%
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Sharpe</div>
              <div className="mt-1 text-sm font-semibold text-sky-400">
                {backtest.sharpe_ratio.toFixed(2)}
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Max DD</div>
              <div className="mt-1 text-sm font-semibold text-red-400">
                -{backtest.max_drawdown_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Profit Factor</div>
              <div className="mt-1 text-sm font-semibold text-slate-100">
                {backtest.profit_factor.toFixed(2)}
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-[#0b0f17] p-2.5">
              <div className="text-[10px] uppercase text-slate-500">Trades</div>
              <div className="mt-1 text-sm font-semibold text-slate-200">
                {backtest.total_trades}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
