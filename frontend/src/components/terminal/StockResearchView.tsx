"use client";

import type {
  CandleBar,
  DataQualityOut,
  FreshnessStatus,
  IndiaDatasetStatus,
  InstrumentItem,
  ProviderCapability,
  SectorPerformanceItem,
  SignalOut,
  StockAnalysisResponse,
} from "@/types/market";
import { CandlestickChart } from "./CandlestickChart";
import { IndiaMarketPanel } from "./IndiaMarketPanel";
import { MultiTimeframeMatrix } from "./MultiTimeframeMatrix";
import { SignalDetailPanel } from "./SignalDetailPanel";
import { StockCompanyHeader } from "./StockCompanyHeader";
import { StrategySetupsPanel } from "./StrategySetupsPanel";
import { WatchlistSidebar } from "./WatchlistSidebar";

interface StockResearchViewProps {
  symbol: string;
  exchange: string;
  timeframe: string;
  instruments: InstrumentItem[];
  candles: CandleBar[];
  quality: DataQualityOut | null;
  freshnessStatus: FreshnessStatus;
  dataSource: string;
  analysis: StockAnalysisResponse | null;
  historicalSignals: SignalOut[];
  sectors: SectorPerformanceItem[];
  providers: ProviderCapability[];
  datasets: IndiaDatasetStatus[];
  loadingSymbol: boolean;
  livePulsePrice: number | null;
  onSelectSymbol: (sym: string, exch: string) => void;
  onSaveToWatchlist: (sym: string, exch: string) => void;
  onExecutePaperTrade: (qty: number) => void;
}

export function StockResearchView({
  symbol,
  exchange,
  timeframe,
  instruments,
  candles,
  quality,
  freshnessStatus,
  dataSource,
  analysis,
  historicalSignals,
  sectors,
  providers,
  datasets,
  loadingSymbol,
  livePulsePrice,
  onSelectSymbol,
  onSaveToWatchlist,
  onExecutePaperTrade,
}: StockResearchViewProps) {
  const currentInst =
    instruments.find(
      (i) => i.symbol.toUpperCase() === symbol.toUpperCase() && i.exchange.toUpperCase() === exchange.toUpperCase()
    ) ??
    instruments.find((i) => i.symbol.toUpperCase() === symbol.toUpperCase()) ??
    null;

  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
      {/* Mobile: stock browser stays folded so the chart comes first */}
      <details className="group rounded-xl border border-line bg-panel lg:hidden">
        <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm font-semibold text-ink [&::-webkit-details-marker]:hidden">
          <span>
            Browse stocks
            <span className="ml-2 text-xs font-normal text-ink-3">{symbol}</span>
          </span>
          <span className="text-xs font-normal text-ink-3 group-open:hidden">Open</span>
          <span className="hidden text-xs font-normal text-ink-3 group-open:inline">Close</span>
        </summary>
        <div className="h-[420px] border-t border-line p-2">
          <WatchlistSidebar
            instruments={instruments}
            selectedSymbol={symbol}
            onSelect={onSelectSymbol}
          />
        </div>
      </details>

      {/* Left Watchlist (desktop) */}
      <div className="hidden lg:col-span-2 lg:row-span-2 lg:block lg:min-h-[540px] lg:max-h-[calc(100vh-145px)]">
        <WatchlistSidebar
          instruments={instruments}
          selectedSymbol={symbol}
          onSelect={onSelectSymbol}
        />
      </div>

      {/* Center: company header and chart */}
      <div className="flex flex-col gap-3 lg:col-span-7">
        <StockCompanyHeader
          instrument={currentInst}
          symbol={symbol}
          exchange={exchange}
          timeframe={timeframe}
          dataBars={analysis?.data_bars ?? null}
          freshnessStatus={freshnessStatus}
          lastPrice={livePulsePrice ?? analysis?.last_price ?? null}
          technical={analysis?.technical ?? null}
          historicalSignals={historicalSignals}
          onSaveToWatchlist={onSaveToWatchlist}
        />

        <CandlestickChart
          symbol={symbol}
          timeframe={timeframe}
          candles={candles}
          riskPlan={analysis?.signal.risk_plan ?? null}
          overlays={analysis?.chart_overlays ?? null}
          freshnessStatus={freshnessStatus}
          dataSource={dataSource}
          quality={quality}
          loading={loadingSymbol}
          livePulsePrice={livePulsePrice}
        />
      </div>

      {/* Right: AI summary and trade plan (comes before advanced panels on mobile) */}
      <div className="lg:col-span-3 lg:row-span-2 lg:min-h-[540px] lg:max-h-[calc(100vh-145px)]">
        <SignalDetailPanel
          signal={analysis?.signal ?? null}
          smc={analysis?.smc ?? null}
          ict={analysis?.ict ?? null}
          mlPrediction={analysis?.ml_prediction ?? null}
          mtfQuality={analysis?.mtf_alignment_quality}
          mtfWeightedScore={analysis?.mtf_weighted_score}
          selectedStrategyName={analysis?.selected_strategy?.strategy_name ?? null}
          loading={loadingSymbol}
          onExecutePaperTrade={onExecutePaperTrade}
          onSaveToWatchlist={onSaveToWatchlist}
        />
      </div>

      {/* Advanced panels under the chart */}
      <div className="flex flex-col gap-3 lg:col-span-7">
        <StrategySetupsPanel
          selectedStrategy={analysis?.selected_strategy ?? null}
          selectionRationale={analysis?.strategy_selection_rationale ?? []}
          confirmed={analysis?.confirmed_strategies ?? []}
          unconfirmed={analysis?.unconfirmed_watch ?? []}
        />

        <MultiTimeframeMatrix
          alignment={analysis?.mtf_alignment ?? []}
          fullAlignment={analysis?.full_mtf_alignment ?? []}
          weightedScore={analysis?.mtf_weighted_score}
          alignmentQuality={analysis?.mtf_alignment_quality}
          backtest={analysis?.backtest_summary ?? null}
        />

        <IndiaMarketPanel sectors={sectors} providers={providers} datasets={datasets} />
      </div>
    </div>
  );
}
