"use client";

import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { quantApi } from "@/lib/api";
import type {
  CandleBar,
  DataQualityOut,
  FreshnessStatus,
  HorizonType,
  SignalOut,
  StockAnalysisResponse,
} from "@/types/market";

export interface UseSymbolWorkspaceResult {
  candles: CandleBar[];
  quality: DataQualityOut | null;
  freshnessStatus: FreshnessStatus;
  dataSource: string;
  lastUpdated: string | null;
  analysis: StockAnalysisResponse | null;
  historySignals: SignalOut[];
  loadingSymbol: boolean;
  errorMsg: string | null;
  setFreshnessStatus: Dispatch<SetStateAction<FreshnessStatus>>;
  setDataSource: Dispatch<SetStateAction<string>>;
  setLastUpdated: Dispatch<SetStateAction<string | null>>;
  setErrorMsg: Dispatch<SetStateAction<string | null>>;
  reload: () => Promise<void>;
}

/** Shared hook for symbol OHLCV, analysis, and signal history with AbortController + stale-response guard + retry. */
export function useSymbolWorkspace(
  symbol: string,
  exchange: string,
  horizon: HorizonType,
  timeframe: string,
  autoLoad = true
): UseSymbolWorkspaceResult {
  const [candles, setCandles] = useState<CandleBar[]>([]);
  const [quality, setQuality] = useState<DataQualityOut | null>(null);
  const [freshnessStatus, setFreshnessStatus] = useState<FreshnessStatus>("DELAYED");
  const [dataSource, setDataSource] = useState("initializing");
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<StockAnalysisResponse | null>(null);
  const [historySignals, setHistorySignals] = useState<SignalOut[]>([]);
  const [loadingSymbol, setLoadingSymbol] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const requestIdRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const reqId = requestIdRef.current + 1;
    requestIdRef.current = reqId;
    setLoadingSymbol(true);
    setErrorMsg(null);
    setAnalysis(null);
    setCandles([]);
    setQuality(null);
    setHistorySignals([]);

    const fetchOnce = async () => {
      const [ohlcvRes, analysisRes, histRes] = await Promise.all([
        quantApi.getOHLCV(symbol, timeframe, exchange, controller.signal),
        quantApi.getAnalysis(symbol, horizon, timeframe, exchange, controller.signal),
        quantApi.getSignalHistory(15, symbol, controller.signal).catch(() => []),
      ]);
      return { ohlcvRes, analysisRes, histRes };
    };

    try {
      let result;
      try {
        result = await fetchOnce();
      } catch (firstErr) {
        if (controller.signal.aborted || reqId !== requestIdRef.current) return;
        result = await fetchOnce();
        void firstErr;
      }
      if (controller.signal.aborted || reqId !== requestIdRef.current) return;

      const { ohlcvRes, analysisRes, histRes } = result;
      setCandles(ohlcvRes.candles);
      setQuality(ohlcvRes.quality ?? null);
      setFreshnessStatus(ohlcvRes.freshness_status);
      setDataSource(ohlcvRes.data_source);
      if (ohlcvRes.last_successful_update) {
        setLastUpdated(ohlcvRes.last_successful_update);
      }
      setAnalysis(analysisRes);
      setHistorySignals(histRes);
    } catch (err) {
      if (controller.signal.aborted || reqId !== requestIdRef.current) return;
      setFreshnessStatus("UNAVAILABLE");
      setErrorMsg(err instanceof Error ? err.message : "Failed to load market analysis");
    } finally {
      if (!controller.signal.aborted && reqId === requestIdRef.current) {
        setLoadingSymbol(false);
      }
    }
  }, [symbol, exchange, horizon, timeframe]);

  useEffect(() => {
    if (!autoLoad) return;
    load();
    return () => {
      abortRef.current?.abort();
    };
  }, [autoLoad, load]);

  return {
    candles,
    quality,
    freshnessStatus,
    dataSource,
    lastUpdated,
    analysis,
    historySignals,
    loadingSymbol,
    errorMsg,
    setFreshnessStatus,
    setDataSource,
    setLastUpdated,
    setErrorMsg,
    reload: load,
  };
}
