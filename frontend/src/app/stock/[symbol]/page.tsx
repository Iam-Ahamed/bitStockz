"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { MarketIntelligenceStrip } from "@/components/terminal/MarketIntelligenceStrip";
import { StockResearchView } from "@/components/terminal/StockResearchView";
import { TopBar } from "@/components/terminal/TopBar";
import { quantApi } from "@/lib/api";
import { connectMarketStream } from "@/lib/ws";
import type {
  CandleBar,
  DataQualityOut,
  FreshnessStatus,
  HealthResponse,
  HorizonType,
  InstrumentItem,
  MarketOverview,
  ProviderCapability,
  SignalOut,
  StockAnalysisResponse,
  TerminalTab,
} from "@/types/market";

export default function StockDetailPage() {
  const params = useParams<{ symbol: string }>();
  const router = useRouter();
  const initialSym = decodeURIComponent(String(params?.symbol || "RELIANCE")).toUpperCase();

  const [symbol, setSymbol] = useState(initialSym);
  const [exchange, setExchange] = useState("NSE");
  const [horizon, setHorizon] = useState<HorizonType>("short_term");
  const [timeframe, setTimeframe] = useState("1d");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<MarketOverview | null>(null);
  const [instruments, setInstruments] = useState<InstrumentItem[]>([]);
  const [providers, setProviders] = useState<ProviderCapability[]>([]);
  const [candles, setCandles] = useState<CandleBar[]>([]);
  const [quality, setQuality] = useState<DataQualityOut | null>(null);
  const [freshnessStatus, setFreshnessStatus] = useState<FreshnessStatus>("DELAYED");
  const [dataSource, setDataSource] = useState("initializing");
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<StockAnalysisResponse | null>(null);
  const [historySignals, setHistorySignals] = useState<SignalOut[]>([]);

  const [loadingSymbol, setLoadingSymbol] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [livePulsePrice, setLivePulsePrice] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  useEffect(() => {
    setSymbol(initialSym);
  }, [initialSym]);

  const loadMeta = useCallback(async () => {
    const [h, inst, ov, prov] = await Promise.allSettled([
      quantApi.getHealth(),
      quantApi.getInstruments(),
      quantApi.getOverview(),
      quantApi.getProviders(),
    ]);
    if (h.status === "fulfilled") setHealth(h.value);
    if (inst.status === "fulfilled") setInstruments(inst.value);
    if (ov.status === "fulfilled") {
      setOverview(ov.value);
      setLastUpdated(ov.value.last_successful_update);
    }
    if (prov.status === "fulfilled") setProviders(prov.value);
  }, []);

  const loadResearch = useCallback(
    async (sym: string, exch: string, hor: HorizonType, tf: string) => {
      setLoadingSymbol(true);
      setErrorMsg(null);
      setLivePulsePrice(null);
      try {
        const [ohlcvRes, analysisRes, histRes] = await Promise.all([
          quantApi.getOHLCV(sym, tf, exch),
          quantApi.getAnalysis(sym, hor, tf, exch),
          quantApi.getSignalHistory(15, sym).catch(() => []),
        ]);
        setCandles(ohlcvRes.candles);
        setQuality(ohlcvRes.quality ?? null);
        setFreshnessStatus(ohlcvRes.freshness_status);
        setDataSource(ohlcvRes.data_source);
        if (ohlcvRes.last_successful_update) setLastUpdated(ohlcvRes.last_successful_update);
        setAnalysis(analysisRes);
        setHistorySignals(histRes);
      } catch (err) {
        setFreshnessStatus("UNAVAILABLE");
        setErrorMsg(err instanceof Error ? err.message : "Failed to load stock research");
      } finally {
        setLoadingSymbol(false);
      }
    },
    []
  );

  useEffect(() => {
    loadMeta();
  }, [loadMeta]);

  useEffect(() => {
    loadResearch(symbol, exchange, horizon, timeframe);
  }, [symbol, exchange, horizon, timeframe, loadResearch]);

  useEffect(() => {
    return connectMarketStream(
      symbol,
      timeframe,
      (msg) => {
        if (msg.event === "QUOTE_PULSE" && msg.symbol === symbol && msg.last_price) {
          setLivePulsePrice(msg.last_price);
          if (msg.freshness_status) setFreshnessStatus(msg.freshness_status as FreshnessStatus);
          if (msg.data_source) setDataSource(msg.data_source);
        } else if (msg.event === "TRADING_SIGNAL_ALERT" && msg.symbol === symbol) {
          setToastMsg(`Signal Alert: ${msg.action} ${msg.symbol} @ ₹${msg.last_price ?? "--"}`);
        } else if (msg.event === "MONITORING_ALERT" && msg.alert) {
          setToastMsg(`${msg.alert.title}: ${msg.alert.message}`);
        } else if (msg.event === "REFRESH_COMPLETED" || msg.event === "SCAN_COMPLETED") {
          const ts = msg.exact_update_timestamp || msg.timestamp_utc;
          if (ts) setLastUpdated(ts);
        }
      },
      setWsConnected,
      exchange
    );
  }, [symbol, exchange, timeframe]);

  const handleNavTab = (tab: TerminalTab) => {
    if (tab !== "research") {
      router.push("/");
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-[#0b0f17] text-slate-200">
      <TopBar
        overview={overview}
        health={health}
        activeTab="research"
        horizon={horizon}
        timeframe={timeframe}
        freshnessStatus={freshnessStatus}
        dataSource={dataSource}
        lastUpdated={lastUpdated}
        wsConnected={wsConnected}
        loading={loadingSymbol || refreshing}
        onTabChange={handleNavTab}
        onHorizonChange={setHorizon}
        onTimeframeChange={setTimeframe}
        onRefresh={async () => {
          setRefreshing(true);
          setErrorMsg(null);
          try {
            const job = await quantApi.orchestrateRefresh([symbol], [timeframe], exchange);
            if (job.exact_update_timestamp) setLastUpdated(job.exact_update_timestamp);
            await loadResearch(symbol, exchange, horizon, timeframe);
          } catch (err) {
            setErrorMsg(err instanceof Error ? err.message : "Failed to refresh symbol data");
          } finally {
            setRefreshing(false);
          }
        }}
      />

      <MarketIntelligenceStrip
        overview={overview}
        lastUpdated={lastUpdated}
        dataAgeSeconds={quality?.data_age_seconds ?? null}
      />

      <div className="flex items-center justify-between border-b border-slate-800/80 bg-[#0f1623] px-4 py-1.5 text-xs">
        <Link href="/" className="text-sky-400 hover:text-sky-300">
          ← Back to Full Terminal
        </Link>
        {toastMsg && <span className="font-mono text-emerald-400">{toastMsg}</span>}
      </div>

      {errorMsg && (
        <div className="border-b border-red-500/30 bg-red-500/10 px-4 py-2 text-xs text-red-300">
          {errorMsg}
        </div>
      )}

      <main className="mx-auto w-full max-w-[1920px] flex-1 p-3">
        <StockResearchView
          symbol={symbol}
          exchange={exchange}
          timeframe={timeframe}
          instruments={instruments}
          candles={candles}
          quality={quality}
          freshnessStatus={freshnessStatus}
          dataSource={dataSource}
          analysis={analysis}
          historicalSignals={historySignals}
          sectors={overview?.sector_performance ?? []}
          providers={providers}
          datasets={overview?.india_datasets ?? []}
          loadingSymbol={loadingSymbol}
          livePulsePrice={livePulsePrice}
          onSelectSymbol={(sym, exch) => {
            setSymbol(sym);
            setExchange(exch);
            router.push(`/stock/${encodeURIComponent(sym)}`);
          }}
          onSaveToWatchlist={async (sym, exch) => {
            try {
              await quantApi.addWatchlistStock("default", sym, exch);
              setToastMsg(`Saved ${sym} (${exch}) to Watchlist.`);
            } catch (err) {
              setErrorMsg(err instanceof Error ? err.message : "Failed to save to watchlist");
            }
          }}
          onExecutePaperTrade={async (qty) => {
            if (!analysis?.signal) return;
            const sig = analysis.signal;
            try {
              const res = await quantApi.openPaperTrade({
                symbol: sig.symbol,
                exchange: sig.exchange,
                side: sig.action === "SELL" ? "SELL" : "BUY",
                horizon: sig.horizon,
                strategy_name: sig.strategy_name || "MULTI_ENGINE",
                signal_id: sig.signal_id,
                entry_price: sig.risk_plan.entry_price,
                quantity: qty,
                stop_loss: sig.risk_plan.stop_loss,
                target_1: sig.risk_plan.target_1,
              });
              setToastMsg(`Opened paper trade ${res.trade_id}: ${res.side} ${res.quantity} ${res.symbol}`);
            } catch (err) {
              setErrorMsg(err instanceof Error ? err.message : "Failed to execute paper trade");
            }
          }}
        />
      </main>
    </div>
  );
}
