import type {
  AlertPreferences,
  DashboardHorizonsResponse,
  DashboardSignalsResponse,
  DashboardSummaryResponse,
  HealthResponse,
  HorizonType,
  InstrumentItem,
  MLOpsSummaryResponse,
  MarketOverview,
  MonitoringAlertItem,
  MonitoringStatusResponse,
  OHLCVResponse,
  OptunaOptimizeResponse,
  PaperTradeItem,
  PerformanceSummaryResponse,
  PortfolioSummaryResponse,
  PositionSizeAuditResponse,
  ProviderCapability,
  RealizedOutcomesResponse,
  RefreshJobStatus,
  RefreshResponse,
  ResearchChampion,
  SignalLedgerResponse,
  ResearchExperiment,
  ResearchExperimentListResponse,
  ResearchHypothesisInfo,
  ResearchLeaderboardRow,
  ResearchOverview,
  ResearchPaperMonitor,
  ResearchReportsResponse,
  SavedScreenerItem,
  ScreenerCategoryInfo,
  ScreenerFilterParams,
  ScreenerResponse,
  ScreenerScanRequest,
  SignalOut,
  StockAnalysisResponse,
  TrackedSignalItem,
  ValidationReportResponse,
  WatchlistItem,
} from "@/types/market";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";
const API_V1 = `${API_BASE}/api/v1`;
const PUBLIC_API_KEY = process.env.NEXT_PUBLIC_API_KEY || "";

function buildHeaders(extra?: HeadersInit): HeadersInit {
  const base: Record<string, string> = {
    Accept: "application/json",
    "Content-Type": "application/json",
  };
  if (PUBLIC_API_KEY) {
    base["X-API-Key"] = PUBLIC_API_KEY;
  }
  return extra ? { ...base, ...(extra as Record<string, string>) } : base;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_V1}${path}`, {
    cache: "no-store",
    ...init,
    headers: buildHeaders(init?.headers),
  });
  if (!res.ok) {
    const text = await res.text();
    let detail = text;
    try {
      const parsed = JSON.parse(text) as { detail?: unknown };
      if (parsed?.detail) {
        detail = typeof parsed.detail === "string" ? parsed.detail : JSON.stringify(parsed.detail);
      }
    } catch {
      // Keep raw text fallback
    }
    throw new Error(`API ${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export const quantApi = {
  getHealth: async (): Promise<HealthResponse> => {
    const res = await fetch(`${API_V1}/health`, {
      cache: "no-store",
      headers: buildHeaders(),
    });
    const raw = await res.text();
    try {
      return JSON.parse(raw) as HealthResponse;
    } catch {
      throw new Error(`Health endpoint returned ${res.status}: ${raw.slice(0, 120)}`);
    }
  },
  getInstruments: () => requestJson<InstrumentItem[]>("/market/instruments"),
  getOverview: () => requestJson<MarketOverview>("/market/overview"),
  getMarketBreadth: (universe = "NIFTY50") =>
    requestJson<{
      universe: string;
      universe_count: number;
      pct_above_sma20: number;
      pct_above_sma50: number;
      pct_above_sma200: number;
      up_4pct_count: number;
      down_4pct_count: number;
      up_down_4pct_ratio: number;
    }>(`/market/breadth?universe=${encodeURIComponent(universe)}`),
  getSectorRankings: (universe = "NIFTY100") =>
    requestJson<{
      universe: string;
      rankings: Array<{
        rank: number;
        sector: string;
        stock_count: number;
        avg_return_5d_pct: number;
        avg_return_20d_pct: number;
        avg_return_60d_pct: number;
        rs_vs_benchmark_20d_pct: number;
        pct_above_sma50: number;
        composite_score: number;
      }>;
    }>(`/market/sector-rankings?universe=${encodeURIComponent(universe)}`),
  getProviders: () => requestJson<ProviderCapability[]>("/market/providers"),
  refreshMarketData: (symbols: string[], timeframes: string[], exchange = "NSE") =>
    requestJson<RefreshResponse>("/market/refresh", {
      method: "POST",
      body: JSON.stringify({
        symbols,
        timeframes,
        exchange,
        recalculate_signals: true,
      }),
    }),
  getOHLCV: (symbol: string, timeframe: string, exchange = "NSE", signal?: AbortSignal) =>
    requestJson<OHLCVResponse>(
      `/market/ohlcv/${encodeURIComponent(symbol)}?timeframe=${timeframe}&exchange=${exchange}&limit=200`,
      signal ? { signal } : undefined
    ),
  getAnalysis: (
    symbol: string,
    horizon: HorizonType,
    timeframe?: string,
    exchange = "NSE",
    signal?: AbortSignal
  ) => {
    const tfParam = timeframe ? `&timeframe=${timeframe}` : "";
    return requestJson<StockAnalysisResponse>(
      `/analysis/${encodeURIComponent(symbol)}?horizon=${horizon}${tfParam}&exchange=${exchange}`,
      signal ? { signal } : undefined
    );
  },
  getScreenerCategories: () =>
    requestJson<ScreenerCategoryInfo[]>("/screener/categories"),
  getTrackedSignals: () =>
    requestJson<TrackedSignalItem[]>("/screener/tracked-signals"),
  getScreener: (horizon: HorizonType, limit = 12, filters?: Omit<ScreenerFilterParams, "horizon" | "limit">) => {
    const params = new URLSearchParams({ horizon, limit: String(limit) });
    if (filters) {
      for (const [key, val] of Object.entries(filters)) {
        if (val !== undefined && val !== null && val !== "") {
          params.set(key, String(val));
        }
      }
    }
    return requestJson<ScreenerResponse>(`/screener?${params.toString()}`);
  },
  scanScreenerCustom: (payload: ScreenerScanRequest) =>
    requestJson<ScreenerResponse>("/screener/scan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getSignalHistory: (limit = 20, symbol?: string, signal?: AbortSignal) => {
    const symParam = symbol ? `&symbol=${encodeURIComponent(symbol)}` : "";
    return requestJson<SignalOut[]>(
      `/signals/history?limit=${limit}${symParam}`,
      signal ? { signal } : undefined
    );
  },
  getDashboardSummary: (universe = "NIFTY50", includeMultiHorizon = true) =>
    requestJson<DashboardSummaryResponse>(
      `/dashboard/summary?universe=${encodeURIComponent(universe)}&include_multi_horizon=${includeMultiHorizon}`
    ),
  getDashboardHorizons: (universe = "NIFTY50") =>
    requestJson<DashboardHorizonsResponse>(
      `/dashboard/horizons?universe=${encodeURIComponent(universe)}`
    ),
  getDashboardSignals: (universe = "NIFTY50") =>
    requestJson<DashboardSignalsResponse>(
      `/dashboard/signals?universe=${encodeURIComponent(universe)}`
    ),
  getPortfolioSummary: () =>
    requestJson<PortfolioSummaryResponse>("/portfolio/summary"),
  createWatchlist: (name: string) =>
    requestJson<WatchlistItem>("/portfolio/watchlists", {
      method: "POST",
      body: JSON.stringify({ name }),
    }),
  deleteWatchlist: (watchlistId: string) =>
    requestJson<WatchlistItem[]>(`/portfolio/watchlists/${encodeURIComponent(watchlistId)}`, {
      method: "DELETE",
    }),
  addWatchlistStock: (watchlist_id: string, symbol: string, exchange = "NSE") =>
    requestJson<WatchlistItem[]>("/portfolio/watchlists/stocks", {
      method: "POST",
      body: JSON.stringify({ watchlist_id, symbol, exchange }),
    }),
  removeWatchlistStock: (watchlist_id: string, symbol: string, exchange = "NSE") =>
    requestJson<WatchlistItem[]>(
      `/portfolio/watchlists/${encodeURIComponent(watchlist_id)}/stocks/${encodeURIComponent(symbol)}?exchange=${exchange}`,
      { method: "DELETE" }
    ),
  listSavedScreeners: () =>
    requestJson<SavedScreenerItem[]>("/portfolio/saved-screeners"),
  saveScreener: (name: string, filters: Record<string, unknown>) =>
    requestJson<SavedScreenerItem>("/portfolio/saved-screeners", {
      method: "POST",
      body: JSON.stringify({ name, filters }),
    }),
  deleteSavedScreener: (screenerId: string) =>
    requestJson<SavedScreenerItem[]>(`/portfolio/saved-screeners/${encodeURIComponent(screenerId)}`, {
      method: "DELETE",
    }),
  openPaperTrade: (payload: {
    symbol: string;
    exchange: string;
    side: "BUY" | "SELL";
    horizon: HorizonType;
    strategy_name: string;
    signal_id?: string | null;
    entry_price: number;
    quantity: number;
    stop_loss: number | null;
    target_1: number | null;
    notes?: string;
  }) =>
    requestJson<PaperTradeItem>("/portfolio/paper-trades", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  closePaperTrade: (tradeId: string, exitPrice?: number, exitReason = "MANUAL_CLOSE") =>
    requestJson<PaperTradeItem>(`/portfolio/paper-trades/${encodeURIComponent(tradeId)}/close`, {
      method: "POST",
      body: JSON.stringify({ exit_price: exitPrice, exit_reason: exitReason }),
    }),
  evaluatePaperTrades: () =>
    requestJson<PaperTradeItem[]>("/portfolio/paper-trades/evaluate", {
      method: "POST",
    }),
  calculatePositionSize: (payload: {
    capital_inr: number;
    risk_pct: number;
    entry_price: number;
    stop_loss: number;
    symbol: string;
    exchange?: string;
    mode?: "DELIVERY" | "INTRADAY";
  }) =>
    requestJson<PositionSizeAuditResponse>("/portfolio/position-size", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getStrategyCatalog: () =>
    requestJson<{ total_strategies: number; horizons: Record<string, { strategy_name: string; holding_period: string }[]> }>(
      "/analysis/strategies/catalog"
    ),
  getPerformanceSummary: (symbol: string, horizon: HorizonType, exchange = "NSE", timeframe = "1d") =>
    requestJson<PerformanceSummaryResponse>(
      `/performance/summary?symbol=${encodeURIComponent(symbol)}&horizon=${horizon}&exchange=${exchange}&timeframe=${encodeURIComponent(timeframe)}`
    ),
  validateStrategy: (payload: Record<string, unknown>) =>
    requestJson<ValidationReportResponse>("/performance/validate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  optimizeStrategy: (payload: Record<string, unknown>) =>
    requestJson<OptunaOptimizeResponse>("/performance/optimize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  orchestrateRefresh: (symbols: string[], timeframes: string[], exchange = "NSE") =>
    requestJson<RefreshJobStatus>("/market/refresh/orchestrate", {
      method: "POST",
      body: JSON.stringify({
        symbols,
        timeframes,
        exchange,
        recalculate_signals: true,
      }),
    }),
  getRefreshJobStatus: (jobId: string) =>
    requestJson<RefreshJobStatus>(`/market/refresh/jobs/${encodeURIComponent(jobId)}`),
  getMonitoringStatus: () =>
    requestJson<MonitoringStatusResponse>("/monitoring/status"),
  getRegulatoryCompliance: () =>
    requestJson<Record<string, unknown>>("/monitoring/compliance"),
  updateMonitoringConfig: (payload: {
    automation_enabled?: boolean;
    intervals?: Record<string, boolean>;
    trading_halt_active?: boolean;
    halt_reason?: string;
  }) =>
    requestJson<MonitoringStatusResponse>("/monitoring/config", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  triggerMonitoringScanNow: (interval = "1d", universe = "NIFTY50", bypass_market_hours = false) =>
    requestJson<Record<string, unknown>>("/monitoring/scan-now", {
      method: "POST",
      body: JSON.stringify({ interval, universe, bypass_market_hours }),
    }),
  listMonitoringAlerts: (limit = 50) =>
    requestJson<MonitoringAlertItem[]>(`/monitoring/alerts?limit=${limit}`),
  acknowledgeAlert: (alertId: string) =>
    requestJson<{ acknowledged: boolean }>(`/monitoring/alerts/${encodeURIComponent(alertId)}/ack`, {
      method: "POST",
    }),
  getAlertPreferences: () =>
    requestJson<AlertPreferences>("/monitoring/alert-preferences"),
  updateAlertPreferences: (patch: Partial<AlertPreferences>) =>
    requestJson<AlertPreferences>("/monitoring/alert-preferences", {
      method: "PUT",
      body: JSON.stringify(patch),
    }),
  sendTestAlert: () =>
    requestJson<{ event: MonitoringAlertItem; delivery: Record<string, string> }>("/monitoring/alerts/test", {
      method: "POST",
    }),
  getMLOpsMonitoring: (symbol: string, horizon: HorizonType) =>
    requestJson<MLOpsSummaryResponse>(
      `/monitoring/mlops?symbol=${encodeURIComponent(symbol)}&horizon=${horizon}`
    ),
  runControlledLearningCycle: (symbol: string, horizon: HorizonType, force_retrain = false) =>
    requestJson<Record<string, unknown>>("/monitoring/mlops/run", {
      method: "POST",
      body: JSON.stringify({ symbol, horizon, force_retrain }),
    }),
  rollbackModelVersion: (symbol: string, targetVersion: string, horizon: HorizonType) =>
    requestJson<Record<string, unknown>>(
      `/ml/rollback/${encodeURIComponent(symbol)}?target_version=${encodeURIComponent(targetVersion)}&horizon=${horizon}`,
      { method: "POST" }
    ),

  // -------------------------------------------------------------------------
  // Phase 3 Research Lab (research-only; promotion requires explicit approval)
  // -------------------------------------------------------------------------
  getResearchOverview: () => requestJson<ResearchOverview>("/research/overview"),
  getResearchHypotheses: () =>
    requestJson<{ hypotheses: ResearchHypothesisInfo[] }>("/research/hypotheses"),
  listResearchExperiments: (status?: string, hypothesisId?: string, limit = 100) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (status) params.set("status", status);
    if (hypothesisId) params.set("hypothesis_id", hypothesisId);
    return requestJson<ResearchExperimentListResponse>(`/research/experiments?${params.toString()}`);
  },
  getResearchExperiment: (experimentId: string) =>
    requestJson<ResearchExperiment>(`/research/experiments/${encodeURIComponent(experimentId)}`),
  runResearchExperiment: (payload: {
    hypothesis_id: string;
    symbols?: string[];
    start_date?: string;
    end_date?: string;
    horizon?: HorizonType;
    initial_capital?: number;
  }) =>
    requestJson<ResearchExperiment>("/research/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runResearchCycle: (payload: {
    hypothesis_ids?: string[];
    symbols?: string[];
    initial_capital?: number;
  }) =>
    requestJson<Record<string, unknown>>("/research/cycle/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  promoteResearchExperiment: (experimentId: string, approver: string, note = "") =>
    requestJson<ResearchExperiment>(
      `/research/experiments/${encodeURIComponent(experimentId)}/promote`,
      { method: "POST", body: JSON.stringify({ approver, note }) }
    ),
  rejectResearchExperiment: (experimentId: string, approver: string, reason = "") =>
    requestJson<ResearchExperiment>(
      `/research/experiments/${encodeURIComponent(experimentId)}/reject`,
      { method: "POST", body: JSON.stringify({ approver, reason }) }
    ),
  getResearchChampion: () =>
    requestJson<{
      champion: ResearchChampion | null;
      history: Array<Record<string, unknown>>;
      approvals: Array<Record<string, unknown>>;
    }>("/research/champion"),
  rollbackResearchChampion: (approver: string, targetExperimentId?: string) =>
    requestJson<ResearchChampion>("/research/champion/rollback", {
      method: "POST",
      body: JSON.stringify({ approver, target_experiment_id: targetExperimentId }),
    }),
  getResearchLeaderboard: (limit = 20) =>
    requestJson<{ leaderboard: ResearchLeaderboardRow[] }>(`/research/leaderboard?limit=${limit}`),
  getResearchPaperMonitor: () => requestJson<ResearchPaperMonitor>("/research/paper-monitor"),
  getResearchModelHealth: () => requestJson<Record<string, unknown>>("/research/model-health"),
  getResearchReports: () => requestJson<ResearchReportsResponse>("/research/reports"),
  getResearchPatternMatch: (symbol: string, windowBars = 20, forwardBars = 5, topK = 5) =>
    requestJson<{
      symbol: string;
      window_bars: number;
      forward_bars: number;
      matches: Array<{
        start_date: string;
        end_date: string;
        similarity: number;
        forward_return_pct: number;
      }>;
    }>(
      `/research/pattern-match/${encodeURIComponent(symbol)}?window_bars=${windowBars}&forward_bars=${forwardBars}&top_k=${topK}`
    ),

  // -------------------------------------------------------------------------
  // Realized outcomes, decision ledger, walk-forward comparison & data tools
  // -------------------------------------------------------------------------
  getSignalLedger: (symbol?: string, limit = 50) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (symbol) params.set("symbol", symbol);
    return requestJson<SignalLedgerResponse>(`/signals/ledger?${params.toString()}`);
  },
  getRealizedOutcomes: (horizon?: HorizonType, symbol?: string, limit = 50) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (horizon) params.set("horizon", horizon);
    if (symbol) params.set("symbol", symbol);
    return requestJson<RealizedOutcomesResponse>(`/performance/outcomes?${params.toString()}`);
  },
  evaluateRealizedOutcomes: () =>
    requestJson<Record<string, unknown>>("/performance/outcomes/evaluate", { method: "POST" }),
  getWalkforwardComparison: (symbols: string[], horizon: HorizonType) =>
    requestJson<Record<string, unknown>>(
      `/performance/walkforward-comparison?symbols=${encodeURIComponent(symbols.join(","))}&horizon=${horizon}`
    ),
  getStrategyHealth: () =>
    requestJson<Record<string, unknown>>("/monitoring/strategy-health"),
  getForwardTestDashboard: () =>
    requestJson<Record<string, unknown>>("/monitoring/forward-test"),
  runStrategyHealthCheck: () =>
    requestJson<Record<string, unknown>>("/monitoring/strategy-health/run", { method: "POST" }),
  syncBhavcopy: (calendarDays = 30) =>
    requestJson<Record<string, unknown>>(`/market/bhavcopy/sync?calendar_days=${calendarDays}`, {
      method: "POST",
    }),
  triggerMatureLabeling: () =>
    requestJson<Record<string, unknown>>("/monitoring/mlops/label", { method: "POST" }),
  runUniverseLearningCycle: (forceRetrain = false) =>
    requestJson<Record<string, unknown>>(
      `/monitoring/mlops/universe/run?force_retrain=${forceRetrain}`,
      { method: "POST" }
    ),
  getMlArchitectures: () =>
    requestJson<{
      tabular_models: string[];
      sequence_architectures: string[];
      sequence_min_samples_gate: number;
      production_min_samples: number;
      production_min_oof_roc_auc: number;
    }>("/ml/architectures"),
  listModelVersions: (symbol: string, horizon: HorizonType) =>
    requestJson<Record<string, unknown>>(
      `/ml/models/${encodeURIComponent(symbol)}?horizon=${horizon}`
    ),
  trainModel: (symbol: string, horizon: HorizonType, exchange = "NSE", sequenceArch = "lstm") =>
    requestJson<Record<string, unknown>>(
      `/ml/train/${encodeURIComponent(symbol)}?horizon=${horizon}&exchange=${exchange}&sequence_arch=${sequenceArch}`,
      { method: "POST" }
    ),
  fetchWsTicket: () =>
    requestJson<{ ticket: string; expires_in_seconds: number }>("/auth/ws-ticket", {
      method: "POST",
    }),
};

export const fetchWsTicket = () =>
  requestJson<{ ticket: string; expires_in_seconds: number }>("/auth/ws-ticket", {
    method: "POST",
  });
