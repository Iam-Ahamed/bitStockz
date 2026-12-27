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
import { StockDecisionCard } from "./StockDecisionCard";
import { StrategySetupsPanel } from "./StrategySetupsPanel";
import { useUiPreferences } from "./ThemeContext";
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
  forwardTest?: Record<string, unknown> | null;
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
  forwardTest = null,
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
  const { isExpert } = useUiPreferences();
  const currentInst =
    instruments.find(
      (i) =>
        i.symbol.toUpperCase() === symbol.toUpperCase() &&
        i.exchange.toUpperCase() === exchange.toUpperCase()
    ) ??
    instruments.find((i) => i.symbol.toUpperCase() === symbol.toUpperCase()) ??
    null;

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
      {/* Mobile: stock search stays folded so the chart and decision card come first */}
      <details className="group card-soft lg:hidden">
        <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm font-semibold text-ink [&::-webkit-details-marker]:hidden">
          <span>
            Search stock
            <span className="num ml-2 text-xs font-normal text-ink-3">{symbol}</span>
          </span>
          <span className="text-xs font-normal text-accent group-open:hidden">Change</span>
          <span className="hidden text-xs font-normal text-ink-3 group-open:inline">Close</span>
        </summary>
        <div className="h-[380px] border-t border-line p-2">
          <WatchlistSidebar
            instruments={instruments}
            selectedSymbol={symbol}
            onSelect={onSelectSymbol}
          />
        </div>
      </details>

      {/* Desktop left search sidebar */}
      <div className="hidden lg:col-span-2 lg:row-span-2 lg:block lg:min-h-[540px] lg:max-h-[calc(100vh-145px)]">
        <WatchlistSidebar
          instruments={instruments}
          selectedSymbol={symbol}
          onSelect={onSelectSymbol}
        />
      </div>

      {/* Center: stock header + chart */}
      <div className="flex flex-col gap-3 lg:col-span-6 xl:col-span-7">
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

      {/* Right: calm "Why it was or wasn't picked" summary + optional expert panel */}
      <div className="space-y-3 lg:col-span-4 xl:col-span-3 lg:row-span-2">
        <StockDecisionCard
          symbol={symbol}
          exchange={exchange}
          signal={analysis?.signal ?? null}
          forwardTest={forwardTest}
          loading={loadingSymbol}
          onSaveToWatchlist={onSaveToWatchlist}
        />

        {isExpert ? (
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
        ) : (
          <details className="group card-soft">
            <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs font-semibold text-ink [&::-webkit-details-marker]:hidden">
              <span>More details &amp; position size calculator</span>
              <span className="font-normal text-accent group-open:hidden">Show</span>
              <span className="hidden font-normal text-ink-3 group-open:inline">Hide</span>
            </summary>
            <div className="border-t border-line p-2">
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
          </details>
        )}
      </div>

      {/* Below the chart: advanced strategy, timeframe & market context */}
      <div className="flex flex-col gap-3 lg:col-span-6 xl:col-span-7">
        {isExpert ? (
          <>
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
          </>
        ) : (
          <details className="group card-soft">
            <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-xs font-semibold text-ink [&::-webkit-details-marker]:hidden">
              <span>Extra checks (older strategies, timeframes &amp; sectors)</span>
              <span className="font-normal text-accent group-open:hidden">Show</span>
              <span className="hidden font-normal text-ink-3 group-open:inline">Hide</span>
            </summary>
            <div className="space-y-3 border-t border-line p-3">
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
          </details>
        )}
      </div>
    </div>
  );
}
