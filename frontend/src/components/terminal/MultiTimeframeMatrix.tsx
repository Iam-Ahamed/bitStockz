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
    <details className="group rounded-xl border border-line bg-panel">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-4 py-3 [&::-webkit-details-marker]:hidden">
        <div>
          <h3 className="text-sm font-semibold text-ink">Timeframe check &amp; past results</h3>
          <p className="mt-0.5 text-xs text-ink-3">
            Do short and long timeframes agree? How did this test do on old data?
          </p>
        </div>
        <span className="text-xs text-ink-3 group-open:hidden">Show</span>
        <span className="hidden text-xs text-ink-3 group-open:inline">Hide</span>
      </summary>

      <div className="grid grid-cols-1 gap-3 border-t border-line p-3.5 lg:grid-cols-2">
        {/* Timeframe check */}
        <div>
          <div className="mb-2.5 flex items-center justify-between gap-2">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-ink-2">
              Timeframe check
            </h4>
            {alignmentQuality && (
              <p className="num text-[10px] text-accent">
                {alignmentQuality.replaceAll("_", " ")} • Score:{" "}
                {weightedScore !== undefined
                  ? `${weightedScore >= 0 ? "+" : ""}${weightedScore.toFixed(1)}`
                  : "—"}
              </p>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-7">
            {displayItems.length === 0 ? (
              <div className="col-span-full py-4 text-center text-xs text-ink-3">
                No timeframe data yet.
              </div>
            ) : (
              displayItems.map((item) => {
                const tone =
                  item.bias === "BULLISH"
                    ? "border-gain/30 bg-gain/10 text-gain"
                    : item.bias === "BEARISH"
                      ? "border-loss/30 bg-loss/10 text-loss"
                      : item.bias === "UNCERTAIN"
                        ? "border-warn/30 bg-warn/10 text-warn"
                        : "border-line bg-raised/40 text-ink-2";
                return (
                  <div key={item.timeframe} className="rounded border border-line bg-canvas/60 p-2.5">
                    <div className="flex items-center justify-between">
                      <span className="num text-xs font-semibold text-ink">{item.timeframe}</span>
                      <span className={`rounded border px-1.5 py-0.5 text-[9px] ${tone}`}>
                        {item.bias === "BULLISH" ? "UP" : item.bias === "BEARISH" ? "DOWN" : item.bias}
                      </span>
                    </div>
                    {item.role && (
                      <div className="mt-1 truncate text-[9px] text-accent/80" title={item.role}>
                        {item.role.replaceAll("_", " ")}
                      </div>
                    )}
                    <div className="num mt-1.5 space-y-0.5 text-[10px] tabular-nums text-ink-3">
                      <div>
                        RSI {item.rsi_14?.toFixed(0) ?? "—"} • ADX {item.adx_14?.toFixed(0) ?? "—"}
                      </div>
                      <div>
                        Weight {item.weight ? `${(item.weight * 100).toFixed(0)}%` : "—"} • Score{" "}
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

        {/* Past test results */}
        <div>
          <div className="mb-2.5 flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-ink-2">
              Past test results
            </h4>
            <span className="num text-[11px] text-ink-3">
              {backtest ? `${backtest.bars_evaluated} bars` : "Needs 50+ bars"}
            </span>
          </div>

          {!backtest ? (
            <div className="py-5 text-center text-xs text-ink-3">
              A past test needs at least 50 price bars.
            </div>
          ) : (
            <div className="grid grid-cols-3 gap-2 tabular-nums">
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Return</div>
                <div
                  className={`num mt-1 text-sm font-semibold ${
                    backtest.total_return_pct >= 0 ? "text-gain" : "text-loss"
                  }`}
                >
                  {backtest.total_return_pct >= 0 ? "+" : ""}
                  {backtest.total_return_pct.toFixed(2)}%
                </div>
              </div>
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Win rate</div>
                <div className="num mt-1 text-sm font-semibold text-ink">
                  {backtest.win_rate_pct.toFixed(1)}%
                </div>
              </div>
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Smoothness</div>
                <div className="num mt-1 text-sm font-semibold text-accent">
                  {backtest.sharpe_ratio.toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Worst drop</div>
                <div className="num mt-1 text-sm font-semibold text-loss">
                  -{backtest.max_drawdown_pct.toFixed(2)}%
                </div>
              </div>
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Profit factor</div>
                <div className="num mt-1 text-sm font-semibold text-ink">
                  {backtest.profit_factor.toFixed(2)}
                </div>
              </div>
              <div className="rounded border border-line bg-canvas/60 p-2.5">
                <div className="text-[10px] uppercase text-ink-3">Trades</div>
                <div className="num mt-1 text-sm font-semibold text-ink-2">
                  {backtest.total_trades}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </details>
  );
}
