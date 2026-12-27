import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import QuantTerminalPage from "../page";
import { quantApi } from "@/lib/api";

const mockLoadSymbolWorkspace = vi.fn();

vi.mock("@/lib/api", () => ({
  quantApi: {
    getHealth: vi.fn(async () => ({ status: "ok" })),
    getInstruments: vi.fn(async () => []),
    getOverview: vi.fn(async () => ({
      ist_timestamp: "2026-12-18T15:30:00+05:30",
      market_status: "CLOSED",
      ict_killzone: "NONE",
      regime: "SIDEWAYS_MARKET",
      regime_confidence: 0.5,
      volatility_annualized_pct: 14,
      trend_strength_adx: 20,
      breadth_advancing_pct: 50,
      risk_appetite_score: 50,
      benchmarks: [],
      notes: [],
      freshness_status: "DELAYED",
      data_source: "yfinance",
      last_successful_update: "2026-12-18T15:30:00+05:30",
    })),
    getProviders: vi.fn(async () => []),
    getScreenerCategories: vi.fn(async () => []),
    listSavedScreeners: vi.fn(async () => []),
    getDashboardSummary: vi.fn(async (_u: string, includeMulti: boolean) => ({
      overview: {
        ist_timestamp: "2026-12-18T15:30:00+05:30",
        market_status: "CLOSED",
        ict_killzone: "NONE",
        regime: "SIDEWAYS_MARKET",
        regime_confidence: 0.5,
        volatility_annualized_pct: 14,
        trend_strength_adx: 20,
        breadth_advancing_pct: 50,
        risk_appetite_score: 50,
        benchmarks: [],
        notes: [],
        last_successful_update: "2026-12-18T15:30:00+05:30",
      },
      providers: [],
      top_bullish: [],
      top_bearish: [],
      short_term_signals: [],
      intraday_opportunities: includeMulti ? [] : [],
      swing_opportunities: includeMulti ? [] : [],
      unusual_volume_stocks: [],
      recent_alerts: [],
      horizons_pending: false,
      signals_pending: false,
      generated_at_iso: "2026-12-18T10:00:00Z",
    })),
    getDashboardHorizons: vi.fn(async () => ({
      intraday_opportunities: [],
      swing_opportunities: [],
      horizons_pending: false,
    })),
    getDashboardSignals: vi.fn(async () => ({
      top_bullish: [],
      top_bearish: [],
      short_term_signals: [],
      unusual_volume_stocks: [],
      signals_pending: false,
    })),
    getScreener: vi.fn(async () => ({
      generated_at_iso: "2026-12-18T10:00:00Z",
      horizon: "short_term",
      universe: "NIFTY200",
      timeframe: "1d",
      category: null,
      scanned_count: 0,
      eligible_count: 0,
      excluded_count: 0,
      excluded_stocks: [],
      category_counts: {},
      items: [],
    })),
    getPortfolioSummary: vi.fn(async () => ({})),
    getPerformanceSummary: vi.fn(async () => ({})),
    getMonitoringStatus: vi.fn(async () => ({})),
    getMonitoringAlerts: vi.fn(async () => []),
    getTrackedSignals: vi.fn(async () => []),
    getComplianceStatus: vi.fn(async () => ({})),
    getAlertPreferences: vi.fn(async () => ({})),
    getMlopsMonitoring: vi.fn(async () => ({})),
    getForwardTestDashboard: vi.fn(async () => ({ status: "PROVISIONAL" })),
  },
}));

vi.mock("@/hooks/useMarketStream", () => ({
  useMarketStream: () => ({ wsState: "offline", wsConnected: false, livePulsePrice: null }),
}));

vi.mock("@/hooks/useSymbolWorkspace", () => ({
  useSymbolWorkspace: (symbol: string) => ({
    ohlcv: null,
    analysis: null,
    historySignals: [],
    loadingSymbol: false,
    errorMsg: null,
    setFreshnessStatus: vi.fn(),
    setDataSource: vi.fn(),
    setLastUpdated: vi.fn(),
    setErrorMsg: vi.fn(),
    reload: () => mockLoadSymbolWorkspace(symbol),
  }),
}));

vi.mock("@/components/terminal/TopBar", () => ({ TopBar: () => <div /> }));

vi.mock("@/components/terminal/NavRail", () => ({
  NavRail: () => <div />,
  MobileNav: () => <div />,
  ADVANCED_SUB_ITEMS: [],
}));
vi.mock("@/components/terminal/StatusRibbon", () => ({ StatusRibbon: () => <div /> }));
vi.mock("@/components/terminal/MarketIntelligenceStrip", () => ({ MarketIntelligenceStrip: () => <div /> }));
vi.mock("@/components/terminal/MainDashboardView", () => ({
  MainDashboardView: ({ onSelectStock }: { onSelectStock: (s: string) => void }) => (
    <button type="button" onClick={() => onSelectStock("TCS")}>
      Switch to TCS
    </button>
  ),
}));
vi.mock("@/components/terminal/StockResearchView", () => ({ StockResearchView: () => <div /> }));
vi.mock("@/components/terminal/SignalsTable", () => ({ SignalsTable: () => <div /> }));
vi.mock("@/components/terminal/PortfolioPaperView", () => ({ PortfolioPaperView: () => <div /> }));
vi.mock("@/components/terminal/PerformanceDashboardView", () => ({ PerformanceDashboardView: () => <div /> }));
vi.mock("@/components/terminal/MonitoringOpsView", () => ({ MonitoringOpsView: () => <div /> }));
vi.mock("@/components/terminal/ResearchLabView", () => ({ ResearchLabView: () => <div /> }));

describe("QuantTerminalPage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("does not re-run dashboard or screener loaders when symbol changes", async () => {
    render(<QuantTerminalPage />);

    await waitFor(() => {
      expect(vi.mocked(quantApi.getDashboardSummary)).toHaveBeenCalledTimes(1);
      expect(vi.mocked(quantApi.getDashboardHorizons)).toHaveBeenCalledTimes(1);
    });
    expect(vi.mocked(quantApi.getScreener)).toHaveBeenCalledTimes(0);
    const dashboardCallsAfterMount = vi.mocked(quantApi.getDashboardSummary).mock.calls.length;
    const screenerCallsAfterMount = vi.mocked(quantApi.getScreener).mock.calls.length;
    const bootstrapCallsAfterMount = vi.mocked(quantApi.getHealth).mock.calls.length;

    fireEvent.click(screen.getByText("Switch to TCS"));

    // Allow any pending microtasks/effects to flush
    await Promise.resolve();
    await Promise.resolve();

    expect(vi.mocked(quantApi.getDashboardSummary)).toHaveBeenCalledTimes(dashboardCallsAfterMount);
    expect(vi.mocked(quantApi.getScreener)).toHaveBeenCalledTimes(screenerCallsAfterMount);
    expect(vi.mocked(quantApi.getHealth)).toHaveBeenCalledTimes(bootstrapCallsAfterMount);
  });
});
