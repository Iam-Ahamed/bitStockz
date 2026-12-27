import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { SignalsTable } from "../SignalsTable";
import type { ScreenerItem, ScreenerResponse } from "@/types/market";

const noop = () => {};

function makeItem(overrides: Partial<ScreenerItem> = {}): ScreenerItem {
  return {
    signal_id: "sig-1",
    symbol: "RELIANCE",
    name: "Reliance Industries",
    exchange: "NSE",
    sector: "Energy",
    market_cap_tier: "LARGE_CAP",
    last_price: 2500,
    change_pct: 1.25,
    action: "BUY",
    decision_tier: "BUY",
    near_miss_score: 0,
    failed_gate: null,
    horizon: "short_term",
    strategy_name: "ST_PULLBACK",
    quality_level: "High-quality setup",
    ranking_score: 72,
    confidence_score: 68,
    composite_score: 45,
    entry_price: 2500,
    entry_zone: [2490, 2510],
    stop_loss: 2440,
    target_1: 2590,
    target_2: 2640,
    target_3: 2700,
    expected_return_pct: 3.6,
    risk_reward_ratio: 1.5,
    expected_holding_period: "2-5 days",
    calibrated_ml_probability: 0.58,
    prob_target1_before_sl: 0.55,
    prediction_uncertainty: 0.18,
    model_agreement: 0.8,
    prediction_reliability: 70,
    evidence_sample_size: 24,
    evidence_ci_low_pct: 38.2,
    evidence_ci_high_pct: 74.9,
    regime: "SIDEWAYS_MARKET",
    mtf_alignment_summary: "Aligned",
    entry_type: "PULLBACK",
    entry_quality_gates: [],
    sector_strength_pct: 0.4,
    relative_strength_pct: 1.1,
    relative_volume: 1.3,
    rsi_14: 55,
    avg_daily_turnover_cr: 1200,
    categories: [],
    why_selected: ["Trend alignment"],
    primary_driver: "Trend alignment",
    created_at: "2026-01-01T00:00:00Z",
    last_data_update: "2026-01-01T00:00:00Z",
    expires_at: "2026-01-02T00:00:00Z",
    invalidation_condition: "Close < 2440",
    signal_status: "ACTIVE",
    reasons_pass: [],
    reasons_block: [],
    is_duplicate: false,
    is_delayed_data: false,
    is_stale: false,
    data_freshness_label: "LIVE",
    ...overrides,
  };
}

describe("SignalsTable", () => {
  const baseProps = {
    categories: [],
    savedScreeners: [],
    filters: { universe: "NIFTY200", category: "", action: "" as const, sector: "", market_cap: "", regime: "" },
    customSymbolsText: "",
    selectedSymbol: "RELIANCE",
    loading: false,
    onSelect: noop,
    onFilterChange: noop,
    onCustomSymbolsChange: noop,
    onRunCustomScan: noop,
    onResetFilters: noop,
    onSaveScreener: noop,
    onApplySavedScreener: noop,
    onDeleteSavedScreener: noop,
  };

  it("renders non-advisory setup labels, ledger sample/CI on expand, and help section", () => {
    const screener: ScreenerResponse = {
      generated_at_iso: "2026-01-01T00:00:00Z",
      horizon: "short_term",
      universe: "NIFTY200",
      timeframe: "1d",
      category: null,
      scanned_count: 1,
      eligible_count: 1,
      excluded_count: 0,
      excluded_stocks: [],
      category_counts: {},
      items: [makeItem()],
    };

    render(<SignalsTable {...baseProps} screener={screener} />);

    expect(screen.getAllByText("RELIANCE").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Bullish setup (research)").length).toBeGreaterThan(0);
    expect(screen.getByLabelText("How to read these signals")).toBeInTheDocument();

    fireEvent.click(screen.getAllByText("Why")[0]);
    expect(screen.getAllByText("n=24").length).toBeGreaterThan(0);
    expect(screen.getAllByText("38.2%–74.9%").length).toBeGreaterThan(0);
  });

  it("renders empty state when no items match", () => {
    const screener: ScreenerResponse = {
      generated_at_iso: "2026-01-01T00:00:00Z",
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
    };

    render(<SignalsTable {...baseProps} screener={screener} onSelect={vi.fn()} />);
    expect(screen.getAllByText(/No stock passes the current filters/i).length).toBeGreaterThan(0);
  });

  it("shows honest V3 empty state and never mixes older signals into V3 tab", () => {
    const screener: ScreenerResponse = {
      generated_at_iso: "2026-01-01T00:00:00Z",
      horizon: "short_term",
      universe: "NIFTY200",
      timeframe: "1d",
      category: null,
      scanned_count: 1,
      eligible_count: 1,
      excluded_count: 0,
      excluded_stocks: [],
      category_counts: {},
      items: [makeItem()],
    };

    render(<SignalsTable {...baseProps} screener={screener} forwardTest={null} />);

    expect(screen.getByRole("tab", { name: /V3 paper test \(PROVISIONAL\)/i })).toBeInTheDocument();
    expect(screen.getByText(/V3 signal data isn't available right now/i)).toBeInTheDocument();
    expect(screen.queryByText("RELIANCE")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: /Older unvalidated signals/i }));
    expect(screen.getAllByText("RELIANCE").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Unvalidated").length).toBeGreaterThan(0);
  });

  it("ships /docs/edge_validation_report.md in public/docs so evidence links do not 404", () => {
    const docPath = path.resolve(__dirname, "../../../../public/docs/edge_validation_report.md");
    expect(fs.existsSync(docPath)).toBe(true);
  });
});
