"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { MainDashboardView } from "@/components/terminal/MainDashboardView";
import { MarketIntelligenceStrip } from "@/components/terminal/MarketIntelligenceStrip";
import { ADVANCED_SUB_ITEMS, MobileNav, NavRail } from "@/components/terminal/NavRail";
import { Notices } from "@/components/terminal/Notices";
import { MonitoringOpsView } from "@/components/terminal/MonitoringOpsView";
import { PerformanceDashboardView } from "@/components/terminal/PerformanceDashboardView";
import { PaperTestView } from "@/components/terminal/PaperTestView";
import { SignalsTable } from "@/components/terminal/SignalsTable";
import { StockResearchView } from "@/components/terminal/StockResearchView";
import { ResearchLabView } from "@/components/terminal/ResearchLabView";
import { TopBar } from "@/components/terminal/TopBar";
import { useMarketStream } from "@/hooks/useMarketStream";
import { useSymbolWorkspace } from "@/hooks/useSymbolWorkspace";
import { useTerminalMeta } from "@/hooks/useTerminalMeta";
import { quantApi } from "@/lib/api";
import type {
  AlertPreferences,
  DashboardHorizonsResponse,
  DashboardSignalsResponse,
  DashboardSummaryResponse,
  FreshnessStatus,
  HorizonType,
  MLOpsSummaryResponse,
  MonitoringAlertItem,
  MonitoringStatusResponse,
  PerformanceSummaryResponse,
  PortfolioSummaryResponse,
  SavedScreenerItem,
  ScreenerCategoryInfo,
  ScreenerFilterParams,
  ScreenerResponse,
  TerminalTab,
  TrackedSignalItem,
} from "@/types/market";

const DEFAULT_TF_BY_HORIZON: Record<HorizonType, string> = {
  scalping: "5m",
  intraday: "15m",
  short_term: "1d",
  swing: "1d",
};

export default function QuantTerminalPage() {
  const [activeTab, setActiveTab] = useState<TerminalTab>("dashboard");
  const [symbol, setSymbol] = useState("RELIANCE");
  const [exchange, setExchange] = useState("NSE");
  const [horizon, setHorizon] = useState<HorizonType>("short_term");
  const [timeframe, setTimeframe] = useState("1d");

  const {
    health,
    overview,
    instruments,
    providers,
    setOverview,
    setProviders,
    loadMeta,
  } = useTerminalMeta();

  const {
    candles,
    quality,
    freshnessStatus,
    dataSource,
    lastUpdated,
    analysis,
    historySignals: stockHistorySignals,
    loadingSymbol,
    errorMsg: workspaceErrorMsg,
    setFreshnessStatus,
    setDataSource,
    setLastUpdated,
    reload: loadSymbolWorkspace,
  } = useSymbolWorkspace(symbol, exchange, horizon, timeframe);

  const [dashboardData, setDashboardData] = useState<DashboardSummaryResponse | null>(null);
  const [screenerData, setScreenerData] = useState<ScreenerResponse | null>(null);
  const [screenerCategories, setScreenerCategories] = useState<ScreenerCategoryInfo[]>([]);
  const [savedScreeners, setSavedScreeners] = useState<SavedScreenerItem[]>([]);
  const [screenerFilters, setScreenerFilters] = useState<ScreenerFilterParams>({
    universe: "NIFTY200",
    category: "",
    action: "",
    sector: "",
    market_cap: "",
    regime: "",
  });
  const [customSymbolsText, setCustomSymbolsText] = useState(
    "RELIANCE, TCS, INFY, HDFCBANK, CDSL"
  );

  const [portfolioData, setPortfolioData] = useState<PortfolioSummaryResponse | null>(null);
  const [performanceData, setPerformanceData] = useState<PerformanceSummaryResponse | null>(null);
  const [monitoringStatus, setMonitoringStatus] = useState<MonitoringStatusResponse | null>(null);
  const [monitoringAlerts, setMonitoringAlerts] = useState<MonitoringAlertItem[]>([]);
  const [trackedSignals, setTrackedSignals] = useState<TrackedSignalItem[]>([]);
  const [compliance, setCompliance] = useState<Record<string, unknown> | null>(null);
  const [alertPreferences, setAlertPreferences] = useState<AlertPreferences | null>(null);
  const [mlopsSummary, setMlopsSummary] = useState<MLOpsSummaryResponse | null>(null);
  const [forwardTestData, setForwardTestData] = useState<Record<string, unknown> | null>(null);

  const [loadingScreener, setLoadingScreener] = useState(false);
  const [loadingDashboard, setLoadingDashboard] = useState(true);
  const [loadingHorizons, setLoadingHorizons] = useState(false);
  const [loadingSignals, setLoadingSignals] = useState(false);
  const [loadingPortfolio, setLoadingPortfolio] = useState(false);
  const [loadingPerformance, setLoadingPerformance] = useState(false);
  const [loadingMonitoring, setLoadingMonitoring] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshStepLabel, setRefreshStepLabel] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  useEffect(() => {
    if (workspaceErrorMsg) setErrorMsg(workspaceErrorMsg);
  }, [workspaceErrorMsg]);

  const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const flashToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimer.current) clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToastMsg(null), 4000);
  }, []);
  useEffect(() => () => {
    if (toastTimer.current) clearTimeout(toastTimer.current);
  }, []);

  const loadBootstrap = useCallback(async () => {
    const [, cats, saved, ft] = await Promise.allSettled([
      loadMeta((ov) => {
        setFreshnessStatus((prev) =>
          prev === "DELAYED" || prev === "UNAVAILABLE" ? ov.freshness_status : prev
        );
        setDataSource((prev) => (prev === "initializing" ? ov.data_source : prev));
        setLastUpdated(ov.last_successful_update);
      }),
      quantApi.getScreenerCategories(),
      quantApi.listSavedScreeners(),
      quantApi.getForwardTestDashboard(),
    ]);
    if (cats.status === "fulfilled") setScreenerCategories(cats.value);
    if (saved.status === "fulfilled") setSavedScreeners(saved.value);
    if (ft.status === "fulfilled") setForwardTestData(ft.value);
  }, [loadMeta, setDataSource, setFreshnessStatus, setLastUpdated]);

  const dashboardRequestId = useRef(0);

  const applyDashboard = useCallback(
    (res: DashboardSummaryResponse) => {
      setDashboardData(res);
      setOverview(res.overview);
      setProviders(res.providers);
      if (res.overview.last_successful_update) {
        setLastUpdated(res.overview.last_successful_update);
      }
    },
    [setLastUpdated, setOverview, setProviders]
  );

  const applyHorizons = useCallback((res: DashboardHorizonsResponse) => {
    setDashboardData((prev) =>
      prev
        ? {
            ...prev,
            intraday_opportunities: res.intraday_opportunities,
            swing_opportunities: res.swing_opportunities,
            horizons_pending: res.horizons_pending,
          }
        : prev
    );
  }, []);

  const applySignals = useCallback((res: DashboardSignalsResponse) => {
    setDashboardData((prev) =>
      prev
        ? {
            ...prev,
            top_bullish: res.top_bullish,
            top_bearish: res.top_bearish,
            short_term_signals: res.short_term_signals,
            unusual_volume_stocks: res.unusual_volume_stocks,
            signals_pending: res.signals_pending,
          }
        : prev
    );
  }, []);

  const loadDashboard = useCallback(async () => {
    // One request id per load, so a slow older response cannot overwrite a newer one.
    const requestId = dashboardRequestId.current + 1;
    dashboardRequestId.current = requestId;

    // Phase 1: market overview only. The server serves the cached short-term preview or
    // starts a lightweight background scan and returns immediately with signals_pending.
    setLoadingDashboard(true);
    let signalsPending = false;
    try {
      const quick = await quantApi.getDashboardSummary("NIFTY200", false);
      if (requestId !== dashboardRequestId.current) return;
      applyDashboard(quick);
      signalsPending = Boolean(quick.signals_pending);
      setLoadingSignals(signalsPending);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load dashboard summary");
    } finally {
      if (requestId === dashboardRequestId.current) setLoadingDashboard(false);
    }

    // Phase 2: poll the light signal/horizon endpoints until the background scans finish.
    setLoadingHorizons(true);
    try {
      let panel = await quantApi.getDashboardHorizons("NIFTY200");
      if (requestId !== dashboardRequestId.current) return;
      applyHorizons(panel);
      const pollUntil = Date.now() + 30 * 60 * 1000;
      while ((panel.horizons_pending || signalsPending) && Date.now() < pollUntil) {
        await new Promise((resolve) => setTimeout(resolve, 5000));
        if (requestId !== dashboardRequestId.current) return;
        if (signalsPending) {
          const sig = await quantApi.getDashboardSignals("NIFTY200");
          if (requestId !== dashboardRequestId.current) return;
          applySignals(sig);
          signalsPending = sig.signals_pending;
          setLoadingSignals(signalsPending);
        }
        if (panel.horizons_pending) {
          panel = await quantApi.getDashboardHorizons("NIFTY200");
          if (requestId !== dashboardRequestId.current) return;
          applyHorizons(panel);
        }
      }
    } catch {
      // Keep the short-term view; the lists stay empty until the next load.
    } finally {
      if (requestId === dashboardRequestId.current) {
        setLoadingHorizons(false);
        setLoadingSignals(false);
      }
    }
  }, [applyDashboard, applyHorizons, applySignals]);

  const loadScreener = useCallback(
    async (hor: HorizonType, filters: ScreenerFilterParams, customText: string) => {
      setLoadingScreener(true);
      try {
        if (filters.universe === "CUSTOM") {
          const customSymbols = customText
            .split(",")
            .map((s) => s.trim().toUpperCase())
            .filter(Boolean);
          const res = await quantApi.scanScreenerCustom({
            ...filters,
            horizon: hor,
            universe: "CUSTOM",
            custom_symbols: customSymbols.length > 0 ? customSymbols : ["RELIANCE"],
            limit: 25,
          });
          setScreenerData(res);
        } else {
          const res = await quantApi.getScreener(hor, 25, filters);
          setScreenerData(res);
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to run AI stock screener");
      } finally {
        setLoadingScreener(false);
      }
    },
    []
  );

  const loadPortfolio = useCallback(async () => {
    setLoadingPortfolio(true);
    try {
      const res = await quantApi.getPortfolioSummary();
      setPortfolioData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load portfolio state");
    } finally {
      setLoadingPortfolio(false);
    }
  }, []);

  const loadPerformance = useCallback(async (sym: string, hor: HorizonType, exch = "NSE", tf = "1d") => {
    setLoadingPerformance(true);
    try {
      const res = await quantApi.getPerformanceSummary(sym, hor, exch, tf);
      setPerformanceData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load backtest & performance summary");
    } finally {
      setLoadingPerformance(false);
    }
  }, []);

  const loadMonitoring = useCallback(async (sym: string, hor: HorizonType) => {
    setLoadingMonitoring(true);
    try {
      const [st, al, pr, ml, tr, cp] = await Promise.allSettled([
        quantApi.getMonitoringStatus(),
        quantApi.listMonitoringAlerts(60),
        quantApi.getAlertPreferences(),
        quantApi.getMLOpsMonitoring(sym, hor),
        quantApi.getTrackedSignals(),
        quantApi.getRegulatoryCompliance(),
      ]);
      if (st.status === "fulfilled") setMonitoringStatus(st.value);
      if (al.status === "fulfilled") setMonitoringAlerts(al.value);
      if (pr.status === "fulfilled") setAlertPreferences(pr.value);
      if (ml.status === "fulfilled") setMlopsSummary(ml.value);
      if (tr.status === "fulfilled") setTrackedSignals(tr.value);
      if (cp.status === "fulfilled") setCompliance(cp.value);
    } finally {
      setLoadingMonitoring(false);
    }
  }, []);

  const handleIncrementalRefresh = useCallback(async () => {
    setRefreshing(true);
    setRefreshStepLabel("Refreshing market data…");
    setErrorMsg(null);
    try {
      const job = await quantApi.orchestrateRefresh(
        [symbol, "NIFTY50", "BANKNIFTY"],
        [timeframe],
        exchange
      );
      if (job.exact_update_timestamp) {
        setLastUpdated(job.exact_update_timestamp);
      }
      if (job.response) {
        setFreshnessStatus(job.response.freshness_status);
        setDataSource(job.response.data_source);
      }
      await Promise.all([
        loadBootstrap(),
        loadDashboard(),
        loadSymbolWorkspace(),
        loadMonitoring(symbol, horizon),
        ...(activeTab === "screener" && screenerFilters.universe !== "CUSTOM"
          ? [loadScreener(horizon, screenerFilters, customSymbolsText)]
          : []),
      ]);
      flashToast(
        `Refresh ${job.status} (${job.job_id}) at ${job.exact_update_timestamp ? new Date(job.exact_update_timestamp).toLocaleTimeString() : "now"}`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Incremental refresh failed");
    } finally {
      setRefreshing(false);
      setRefreshStepLabel(null);
    }
  }, [
    activeTab,
    symbol,
    timeframe,
    exchange,
    horizon,
    screenerFilters,
    customSymbolsText,
    loadBootstrap,
    loadDashboard,
    loadSymbolWorkspace,
    loadScreener,
    loadMonitoring,
    flashToast,
    setFreshnessStatus,
    setDataSource,
    setLastUpdated,
  ]);

  // Run bootstrap and dashboard summary once on mount; symbol/horizon changes must not re-run them.
  const didBootstrapRef = useRef(false);
  useEffect(() => {
    if (didBootstrapRef.current) return;
    didBootstrapRef.current = true;
    void loadBootstrap();
    void loadDashboard();
  }, [loadBootstrap, loadDashboard]);

  // Screener depends on horizon & filters; only depend on customSymbolsText (debounced 500ms) when universe === "CUSTOM".
  const isCustomUniverse = screenerFilters.universe === "CUSTOM";
  const customSymbolsInput = isCustomUniverse ? customSymbolsText : "";
  useEffect(() => {
    if (activeTab !== "screener") return;
    if (!isCustomUniverse) {
      void loadScreener(horizon, screenerFilters, "");
      return;
    }
    const timer = setTimeout(() => {
      void loadScreener(horizon, screenerFilters, customSymbolsInput);
    }, 500);
    return () => clearTimeout(timer);
  }, [activeTab, horizon, screenerFilters, isCustomUniverse, customSymbolsInput, loadScreener]);

  useEffect(() => {
    if (activeTab === "portfolio") loadPortfolio();
    if (activeTab === "performance") loadPerformance(symbol, horizon, exchange, timeframe);
    if (activeTab === "monitoring") loadMonitoring(symbol, horizon);
  }, [activeTab, symbol, horizon, exchange, timeframe, loadPortfolio, loadPerformance, loadMonitoring]);

  const { wsState, wsConnected, livePulsePrice } = useMarketStream(symbol, timeframe, exchange, {
    onQuotePulse: (msg) => {
      if (msg.freshness_status) setFreshnessStatus(msg.freshness_status as FreshnessStatus);
      if (msg.data_source) setDataSource(msg.data_source);
    },
    onSignalAlert: (msg) => {
      if (msg.symbol) {
        flashToast(`Signal Alert: ${msg.action} ${msg.symbol} @ ₹${msg.last_price ?? "--"}`);
        loadDashboard();
      }
    },
    onMonitoringAlert: (msg) => {
      if (msg.alert) {
        flashToast(`${msg.alert.title}: ${msg.alert.message}`);
        loadMonitoring(symbol, horizon);
        if (typeof window !== "undefined" && "Notification" in window && Notification.permission === "granted") {
          new Notification(msg.alert.title, { body: msg.alert.message });
        }
      }
    },
    onRefreshCompleted: (msg) => {
      const ts = msg.exact_update_timestamp || msg.timestamp_utc;
      if (ts) setLastUpdated(ts);
      if (msg.event === "SCAN_COMPLETED") {
        loadDashboard();
      } else if (msg.symbol && msg.symbol === symbol) {
        void loadSymbolWorkspace();
      } else {
        loadMonitoring(symbol, horizon);
      }
    },
  });

  const handleHorizonChange = (nextHorizon: HorizonType) => {
    setHorizon(nextHorizon);
    setTimeframe(DEFAULT_TF_BY_HORIZON[nextHorizon]);
  };

  const handleSelectSymbolAndResearch = (sym: string, exch: string) => {
    setSymbol(sym);
    setExchange(exch);
    setActiveTab("research");
  };

  const handleScreenerFilterChange = useCallback((patch: Partial<ScreenerFilterParams>) => {
    setScreenerFilters((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleResetScreenerFilters = useCallback(() => {
    setScreenerFilters({
      universe: "NIFTY200",
      category: "",
      action: "",
      sector: "",
      market_cap: "",
      regime: "",
    });
  }, []);

  const handleRunCustomScan = useCallback(() => {
    loadScreener(horizon, { ...screenerFilters, universe: "CUSTOM" }, customSymbolsText);
  }, [horizon, screenerFilters, customSymbolsText, loadScreener]);

  const handleRefreshScreenerFeed = useCallback(() => {
    loadScreener(horizon, screenerFilters, customSymbolsText);
  }, [horizon, screenerFilters, customSymbolsText, loadScreener]);

  const handleSaveToWatchlist = useCallback(
    async (sym: string, exch: string) => {
      try {
        await quantApi.addWatchlistStock("default", sym, exch);
        flashToast(`Saved ${sym} (${exch}) to Watchlist.`);
        if (activeTab === "portfolio") loadPortfolio();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to save to watchlist");
      }
    },
    [activeTab, flashToast, loadPortfolio]
  );

  const handleExecutePaperTrade = useCallback(
    async (qty: number) => {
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
          notes: sig.invalidation_condition || "",
        });
        flashToast(`Opened paper trade ${res.trade_id}: ${res.side} ${res.quantity} ${res.symbol}`);
        loadPortfolio();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to record paper trade");
      }
    },
    [analysis, flashToast, loadPortfolio]
  );

  return (
    <div className="flex min-h-screen bg-canvas text-ink">
      <a
        href="#main-content"
        className="sr-only z-50 rounded-md bg-accent px-3 py-2 font-medium text-canvas focus:fixed focus:left-4 focus:top-4 focus:not-sr-only"
      >
        Skip to content
      </a>
      <NavRail
        activeTab={activeTab}
        unackAlertsCount={monitoringStatus?.unacknowledged_alerts_count ?? 0}
        onTabChange={setActiveTab}
      />
      <div className="flex min-w-0 flex-1 flex-col">
      <TopBar
        overview={overview}
        health={health}
        activeTab={activeTab}
        horizon={horizon}
        timeframe={timeframe}
        freshnessStatus={freshnessStatus}
        dataSource={dataSource}
        lastUpdated={lastUpdated}
        wsConnected={wsConnected}
        wsState={wsState}
        loading={loadingSymbol || loadingScreener || loadingDashboard || refreshing}
        unackAlertsCount={monitoringStatus?.unacknowledged_alerts_count ?? 0}
        refreshStepLabel={refreshStepLabel}
        onTabChange={setActiveTab}
        onHorizonChange={handleHorizonChange}
        onTimeframeChange={setTimeframe}
        onRefresh={handleIncrementalRefresh}
      />

      <MobileNav
        activeTab={activeTab}
        unackAlertsCount={monitoringStatus?.unacknowledged_alerts_count ?? 0}
        onTabChange={setActiveTab}
      />

      <MarketIntelligenceStrip
        overview={overview}
        lastUpdated={lastUpdated}
        dataAgeSeconds={
          quality?.data_age_seconds ??
          (lastUpdated
            ? Math.max(0, Math.round((Date.now() - new Date(lastUpdated).getTime()) / 1000))
            : null)
        }
      />

      <Notices errorMsg={errorMsg} toastMsg={toastMsg} onDismissError={() => setErrorMsg(null)} />

      <main id="main-content" tabIndex={-1} className="mx-auto w-full max-w-[1600px] flex-1 p-3 pb-24 sm:p-5 lg:pb-6">
        {(activeTab === "performance" || activeTab === "research_lab" || activeTab === "monitoring") && (
          <div className="mb-4 space-y-2.5">
            <div className="rounded-xl border border-line bg-panel px-4 py-2.5 text-xs text-ink-2">
              <strong className="font-semibold text-ink">Advanced tools:</strong> Deeper backtests,
              research experiments, and system health. No real money is traded here, and{" "}
              <strong className="font-medium text-ink">auto-trading is OFF</strong>.
            </div>
            <nav
              aria-label="Advanced sections"
              className="no-scrollbar flex gap-1.5 overflow-x-auto rounded-xl border border-line bg-panel p-1.5"
            >
              {ADVANCED_SUB_ITEMS.map((sub) => {
                const active = activeTab === sub.id;
                return (
                  <button
                    key={sub.id}
                    type="button"
                    aria-current={active ? "page" : undefined}
                    onClick={() => setActiveTab(sub.id)}
                    className={`shrink-0 rounded-lg px-3.5 py-2 text-xs font-medium transition-colors ${
                      active ? "bg-raised font-semibold text-ink" : "text-ink-3 hover:bg-raised/60 hover:text-ink"
                    }`}
                  >
                    {sub.label}
                  </button>
                );
              })}
            </nav>
          </div>
        )}

        {activeTab === "dashboard" && (
          <MainDashboardView
            dashboard={dashboardData}
            forwardTest={forwardTestData}
            health={health}
            freshnessStatus={freshnessStatus}
            lastUpdated={lastUpdated}
            unackAlertsCount={monitoringStatus?.unacknowledged_alerts_count ?? 0}
            loading={loadingDashboard}
            horizonsLoading={loadingHorizons}
            signalsLoading={loadingSignals}
            onSelectStock={handleSelectSymbolAndResearch}
            onNavigateTab={setActiveTab}
            onRefresh={() => void handleIncrementalRefresh()}
          />
        )}

        {activeTab === "screener" && (
          <SignalsTable
            screener={screenerData}
            forwardTest={forwardTestData}
            categories={screenerCategories}
            savedScreeners={savedScreeners}
            filters={screenerFilters}
            customSymbolsText={customSymbolsText}
            selectedSymbol={symbol}
            loading={loadingScreener}
            onSelect={handleSelectSymbolAndResearch}
            onSaveStock={handleSaveToWatchlist}
            onOpenPaperTest={() => setActiveTab("portfolio")}
            onFilterChange={handleScreenerFilterChange}
            onCustomSymbolsChange={setCustomSymbolsText}
            onRunCustomScan={handleRunCustomScan}
            onRefreshFeed={handleRefreshScreenerFeed}
            onResetFilters={handleResetScreenerFilters}
            onSaveScreener={async (name) => {
              try {
                const payload = {
                  ...screenerFilters,
                  horizon,
                  customSymbolsText,
                };
                const saved = await quantApi.saveScreener(name, payload as Record<string, unknown>);
                setSavedScreeners((prev) => [...prev, saved]);
                flashToast(`Saved screener "${name}"`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to save screener");
              }
            }}
            onApplySavedScreener={(saved) => {
              const raw = (saved.filters || {}) as Record<string, unknown>;
              const { horizon: savedHor, customSymbolsText: savedCustom, ...restFilters } = raw;
              const nextFilters = restFilters as ScreenerFilterParams;
              if (typeof savedHor === "string" && ["scalping", "intraday", "short_term", "swing"].includes(savedHor)) {
                setHorizon(savedHor as HorizonType);
              }
              if (typeof savedCustom === "string") {
                setCustomSymbolsText(savedCustom);
              }
              setScreenerFilters(nextFilters);
              if (nextFilters.universe === "CUSTOM") {
                loadScreener(
                  (savedHor as HorizonType) || horizon,
                  nextFilters,
                  typeof savedCustom === "string" ? savedCustom : customSymbolsText
                );
              }
              flashToast(`Applied screener "${saved.name}"`);
            }}
            onDeleteSavedScreener={async (id) => {
              try {
                const updated = await quantApi.deleteSavedScreener(id);
                setSavedScreeners(updated);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to delete screener");
              }
            }}
          />
        )}

        {activeTab === "research" && (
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
            forwardTest={forwardTestData}
            historicalSignals={stockHistorySignals}
            sectors={overview?.sector_performance ?? []}
            providers={providers}
            datasets={overview?.india_datasets ?? []}
            loadingSymbol={loadingSymbol}
            livePulsePrice={livePulsePrice}
            onSelectSymbol={(s, e) => {
              setSymbol(s);
              setExchange(e);
            }}
            onSaveToWatchlist={handleSaveToWatchlist}
            onExecutePaperTrade={handleExecutePaperTrade}
          />
        )}

        {activeTab === "research_lab" && <ResearchLabView onToast={flashToast} />}

        {activeTab === "portfolio" && (
          <PaperTestView
            forwardTest={forwardTestData}
            portfolio={portfolioData}
            loadingPortfolio={loadingPortfolio}
            onSelectStock={handleSelectSymbolAndResearch}
            onCreateWatchlist={async (name) => {
              try {
                await quantApi.createWatchlist(name);
                await loadPortfolio();
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to create watchlist");
              }
            }}
            onDeleteWatchlist={async (wlId) => {
              try {
                await quantApi.deleteWatchlist(wlId);
                await loadPortfolio();
                flashToast("Watchlist deleted.");
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to delete watchlist");
              }
            }}
            onAddStock={async (wlId, sym, exch) => {
              try {
                await quantApi.addWatchlistStock(wlId, sym, exch);
                await loadPortfolio();
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to add stock to watchlist");
              }
            }}
            onRemoveStock={async (wlId, sym, exch) => {
              try {
                await quantApi.removeWatchlistStock(wlId, sym, exch);
                await loadPortfolio();
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to remove stock");
              }
            }}
            onClosePaperTrade={async (tradeId) => {
              try {
                await quantApi.closePaperTrade(tradeId);
                await loadPortfolio();
                flashToast(`Closed paper trade ${tradeId} at latest LTP.`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to close paper trade");
              }
            }}
            onEvaluateOpenTrades={async () => {
              try {
                const closed = await quantApi.evaluatePaperTrades();
                await loadPortfolio();
                flashToast(
                  closed.length > 0
                    ? `Evaluated bars: closed ${closed.length} triggered trade(s).`
                    : "Evaluated bars: no stop-loss or target triggers hit."
                );
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to evaluate open paper trades");
              }
            }}
            onOpenManualTrade={async (payload) => {
              try {
                await quantApi.openPaperTrade({
                  ...payload,
                  horizon,
                  strategy_name: "MANUAL_PAPER_ENTRY",
                });
                await loadPortfolio();
                flashToast(`Recorded ${payload.side} ${payload.quantity} ${payload.symbol}`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to submit paper trade");
              }
            }}
          />
        )}

        {activeTab === "performance" && (
          <PerformanceDashboardView
            performance={performanceData}
            symbol={symbol}
            exchange={exchange}
            horizon={horizon}
            loading={loadingPerformance}
            onReload={(s, h) => loadPerformance(s, h, exchange, timeframe)}
          />
        )}

        {activeTab === "monitoring" && (
          <MonitoringOpsView
            status={monitoringStatus}
            alerts={monitoringAlerts}
            trackedSignals={trackedSignals}
            compliance={compliance}
            preferences={alertPreferences}
            mlops={mlopsSummary}
            symbol={symbol}
            horizon={horizon}
            loading={loadingMonitoring}
            onReloadAll={() => loadMonitoring(symbol, horizon)}
            onToggleAutomation={async (enabled) => {
              try {
                const st = await quantApi.updateMonitoringConfig({ automation_enabled: enabled });
                setMonitoringStatus(st);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to toggle automation");
              }
            }}
            onToggleInterval={async (interval, enabled) => {
              try {
                const st = await quantApi.updateMonitoringConfig({ intervals: { [interval]: enabled } });
                setMonitoringStatus(st);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to toggle scan interval");
              }
            }}
            onToggleHalt={async (active) => {
              try {
                const st = await quantApi.updateMonitoringConfig({
                  trading_halt_active: active,
                  halt_reason: active ? "Manual Exchange Circuit Halt Check" : undefined,
                });
                setMonitoringStatus(st);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to update halt status");
              }
            }}
            onRunScanNow={async (interval, bypassHours) => {
              try {
                const res = await quantApi.triggerMonitoringScanNow(interval, "NIFTY50", bypassHours);
                await loadMonitoring(symbol, horizon);
                flashToast(`Scan ${interval}: ${String(res.status || "DONE")}`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Immediate scan failed");
              }
            }}
            onAcknowledgeAlert={async (id) => {
              try {
                await quantApi.acknowledgeAlert(id);
                await loadMonitoring(symbol, horizon);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to acknowledge alert");
              }
            }}
            onSavePreferences={async (patch) => {
              try {
                const updated = await quantApi.updateAlertPreferences(patch);
                setAlertPreferences(updated);
                flashToast("Saved multi-channel alert preferences.");
              } catch (err) {
                const msg = err instanceof Error ? err.message : "Failed to save alert preferences";
                setErrorMsg(msg);
                throw err;
              }
            }}
            onSendTestAlert={async () => {
              try {
                const res = await quantApi.sendTestAlert();
                await loadMonitoring(symbol, horizon);
                flashToast(`Test alert sent (In-App=${res.delivery.in_app}, Telegram=${res.delivery.telegram}, Email=${res.delivery.email})`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Failed to send test alert");
              }
            }}
            onRunLearningCycle={async (forceRetrain) => {
              try {
                const res = await quantApi.runControlledLearningCycle(symbol, horizon, forceRetrain);
                await loadMonitoring(symbol, horizon);
                flashToast(String(res.decision_reason || "Controlled learning cycle finished."));
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Controlled learning cycle failed");
              }
            }}
            onRollbackVersion={async (ver) => {
              try {
                await quantApi.rollbackModelVersion(symbol, ver, horizon);
                await loadMonitoring(symbol, horizon);
                flashToast(`Rolled back ${symbol} (${horizon}) to ${ver}`);
              } catch (err) {
                setErrorMsg(err instanceof Error ? err.message : "Model rollback failed");
              }
            }}
          />
        )}
      </main>
      </div>
    </div>
  );
}
