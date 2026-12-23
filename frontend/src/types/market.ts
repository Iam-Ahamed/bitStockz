export type HorizonType = "scalping" | "intraday" | "short_term" | "swing";
export type SignalAction = "BUY" | "SELL" | "WAIT";
export type FreshnessStatus = "LIVE" | "DELAYED" | "HISTORICAL_EOD" | "UNAVAILABLE";

export interface HealthDependency {
  healthy: boolean;
  latency_ms: number | null;
  detail: string | null;
  timescaledb_enabled?: boolean | null;
}

export interface HealthResponse {
  status: string;
  service: string;
  environment: string;
  timestamp_utc: string;
  postgres: HealthDependency;
  redis: HealthDependency;
}

export interface InstrumentItem {
  symbol: string;
  yahoo_symbol: string;
  name: string;
  exchange: string;
  sector: string | null;
  instrument_type: string;
  isin?: string | null;
  tick_size?: number;
  lot_size?: number;
  index_memberships?: string[];
  surveillance_tier?: string;
  fno_ban_active?: boolean;
  last_price: number | null;
  change_pct: number | null;
  volume: number | null;
}

export interface CandleBar {
  time: number;
  timestamp_iso: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  ema_9: number | null;
  ema_21: number | null;
  ema_50: number | null;
  vwap: number | null;
  rsi_14?: number | null;
  macd?: number | null;
  macd_signal?: number | null;
  macd_hist?: number | null;
  adx_14?: number | null;
  atr_14?: number | null;
  delivery_pct?: number | null;
  open_interest?: number | null;
}

export interface DataQualityOut {
  validation_passed: boolean;
  is_stale: boolean;
  stale_reason: string | null;
  data_age_seconds: number | null;
  allow_signal_generation: boolean;
  dropped_rows: number;
  duplicate_rows_removed: number;
  missing_candles_estimated: number;
  abnormal_volume_bars: number;
  warnings: string[];
}

export interface OHLCVResponse {
  symbol: string;
  exchange: string;
  timeframe: string;
  bars_count: number;
  data_source: string;
  freshness_status: FreshnessStatus;
  last_successful_update: string | null;
  validation_passed: boolean;
  validation_warnings: string[];
  quality?: DataQualityOut | null;
  candles: CandleBar[];
}

export interface BenchmarkPulse {
  symbol: string;
  name: string;
  last_price: number | null;
  change_pct: number | null;
}

export interface SectorPerformanceItem {
  symbol: string;
  sector: string;
  last_price: number | null;
  change_pct: number | null;
}

export interface IndiaDatasetStatus {
  dataset_key: string;
  title: string;
  source: string;
  update_frequency: string;
  availability_status: string;
  last_updated: string | null;
  summary: Record<string, unknown> | null;
  notes: string;
}

export interface MarketOverview {
  market_status: string;
  ist_timestamp: string;
  ict_killzone: string;
  regime: string;
  volatility_annualized_pct: number;
  india_vix: number | null;
  india_vix_change_pct: number | null;
  trend_strength_adx: number;
  breadth_advancing_pct: number;
  advance_decline_ratio: number | null;
  risk_appetite_score: number;
  data_source: string;
  freshness_status: FreshnessStatus;
  last_successful_update: string | null;
  failed_provider_warnings: string[];
  benchmarks: BenchmarkPulse[];
  sector_performance: SectorPerformanceItem[];
  india_datasets: IndiaDatasetStatus[];
  notes: string[];
}

export interface ProviderCapability {
  provider_name: string;
  display_name: string;
  configured: boolean;
  freshness_class: string;
  supported_timeframes: string[];
  resampled_timeframes: string[];
  max_days_per_request: Record<string, number>;
  rate_limit_per_sec: number;
  rate_limit_per_min: number;
  market_depth_levels: number;
  supports_delivery_data: boolean;
  supports_open_interest: boolean;
  historical_depth_notes: string;
  docs_reference: string;
}

export interface RefreshResponse {
  last_successful_update: string;
  market_status: string;
  data_source: string;
  freshness_status: FreshnessStatus;
  cache_keys_invalidated: number;
  signals_recalculated: number;
  failed_provider_warnings: string[];
  results?: Array<{
    symbol: string;
    timeframe: string;
    bars_fetched: number;
    bars_persisted: number;
    data_source: string;
    freshness_status: FreshnessStatus;
    is_stale: boolean;
  }>;
}

export interface RiskPlan {
  approved: boolean;
  rejection_reason: string | null;
  risk_reasons?: string[];
  risk_warnings?: string[];
  position_size_multiplier?: number;
  strategy_id?: string | null;
  entry_type?: string | null;
  limit_entry_price?: number | null;
  capped_at_htf_level?: number | null;
  entry_price: number;
  stop_loss: number | null;
  target_1: number | null;
  target_2: number | null;
  target_3?: number | null;
  entry_zone?: number[];
  risk_reward_ratio: number | null;
  expected_return_pct: number | null;
  risk_pct_to_stop: number | null;
  suggested_quantity: number;
  capital_allocated_inr: number;
  max_loss_inr: number;
}

export interface MTFAlignmentItem {
  timeframe: string;
  role?: string | null;
  bias: "BULLISH" | "BEARISH" | "NEUTRAL" | "SIDEWAYS" | "UNCERTAIN";
  structure?: string | null;
  rsi_14: number | null;
  adx_14: number | null;
  volume_state?: string | null;
  above_ema_21: boolean | null;
  weight?: number | null;
  score: number;
}

export interface SignalOut {
  signal_id?: string | null;
  symbol: string;
  company_name?: string | null;
  exchange: string;
  horizon: HorizonType;
  timeframe: string;
  action: SignalAction;
  decision_tier?: "BUY" | "SELL" | "IDEA" | "WAIT" | string;
  idea_direction?: string | null;
  strategy_id?: string | null;
  strategy_name?: string | null;
  blocking_reasons?: string[];
  reasons_pass?: string[];
  reasons_block?: string[];
  stage_trace?: Array<{ stage: string; passed: boolean; skipped: boolean; detail: string }>;
  lifecycle_state?: string | null;
  lifecycle_history?: string[];
  disclaimer?: string;
  entry_type?: string | null;
  entry_quality_gates?: Array<{ gate: string; passed: boolean; reason: string }>;
  beta_adjusted_alpha_pct?: number | null;
  market_beta?: number | null;
  quality_level?: string | null;
  confidence_score: number;
  composite_score: number;
  ml_probability: number | null;
  prob_target1_before_sl?: number | null;
  prediction_uncertainty?: number | null;
  model_agreement?: number | null;
  evidence_sample_size?: number | null;
  evidence_ci_low_pct?: number | null;
  evidence_ci_high_pct?: number | null;
  expected_holding_period?: string | null;
  sector_strength_pct?: number | null;
  relative_strength_pct?: number | null;
  mtf_alignment_summary?: string | null;
  invalidation_condition?: string | null;
  signal_status?: string | null;
  is_duplicate?: boolean;
  last_data_update?: string | null;
  expires_at?: string | null;
  regime: string;
  risk_plan: RiskPlan;
  rationale: string[];
  component_scores: Record<string, number>;
  shap_drivers: Record<string, number>;
  is_delayed_data?: boolean;
  is_stale?: boolean;
  data_freshness_label?: string;
  generated_at: string;
}

export interface BacktestSummary {
  bars_evaluated: number;
  total_trades: number;
  win_rate_pct: number;
  total_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  profit_factor: number;
}

export interface ChartMarker {
  time: number;
  price: number;
  label: string;
  direction: string;
  confirmed: boolean;
}

export interface ChartZone {
  low: number;
  high: number;
  midpoint: number | null;
  label: string;
  direction: string;
  time: number;
  confirmed: boolean;
}

export interface ChartLevel {
  price: number;
  label: string;
  level_type: string;
  touches: number;
  role_reversal: boolean;
  confirmed: boolean;
}

export interface ChartPoint {
  time: number;
  value: number;
}

export interface ChartOverlays {
  bos_choch_markers: ChartMarker[];
  liquidity_zones: ChartLevel[];
  fvg_zones: ChartZone[];
  order_blocks: ChartZone[];
  support_resistance: ChartLevel[];
  anchored_vwap: ChartPoint[];
}

export interface StrategySetup {
  strategy_name: string;
  detection_timestamp: string;
  timeframe: string;
  direction: string;
  confirmed: boolean;
  confidence_score: number;
  entry_condition: string;
  entry_price: number;
  invalidating_condition: string;
  stop_loss_reference: number;
  target_reference: number;
  target_2_reference: number;
  volume_confirmation: boolean;
  higher_timeframe_confirmation: boolean;
  historical_performance: {
    trades?: number;
    win_rate_pct?: number;
    wilson_lower_pct?: number;
    wilson_upper_pct?: number;
    breakeven_win_rate_pct?: number;
    avg_return_pct?: number;
    expectancy_pct?: number;
    profit_factor?: number;
    sample_adequate?: boolean;
    statistically_valid?: boolean;
    edge_failures?: string[];
  };
  horizon?: string;
  expected_holding_period?: string;
  expected_return_pct?: number;
  risk_reward_ratio?: number;
  stop_loss_distance_pct?: number;
  target_probability?: number | null;
  execution_feasibility?: Record<string, unknown> | null;
  short_term_evaluation?: Record<string, unknown> | null;
  selection_score?: number;
}

export interface StockAnalysisResponse {
  symbol: string;
  exchange: string;
  horizon: HorizonType;
  timeframe: string;
  last_price: number;
  data_bars: number;
  technical: Record<string, number | string | null>;
  price_action: Record<string, unknown>;
  smc: Record<string, unknown>;
  ict: Record<string, unknown>;
  ml_prediction: Record<string, unknown>;
  mtf_alignment: MTFAlignmentItem[];
  full_mtf_alignment?: MTFAlignmentItem[];
  mtf_weighted_score?: number;
  mtf_alignment_quality?: string;
  signal: SignalOut;
  selected_strategy?: StrategySetup | null;
  strategy_selection_rationale?: string[];
  confirmed_strategies: StrategySetup[];
  unconfirmed_watch: StrategySetup[];
  chart_overlays?: ChartOverlays | null;
  backtest_summary: BacktestSummary | null;
}

export interface ExcludedStock {
  symbol: string;
  exchange: string;
  reason: string;
}

export interface ScreenerCategoryInfo {
  id: string;
  label: string;
}

export interface TrackedSignalItem {
  signal_id: string;
  symbol: string;
  exchange: string;
  strategy_name: string;
  direction: string;
  horizon: HorizonType;
  status: string;
  entry_price: number;
  stop_loss: number | null;
  invalidation_condition: string;
  created_at: string;
  last_updated: string;
  expires_at: string;
}

export interface ScreenerFilterParams {
  horizon?: HorizonType;
  universe?: string;
  category?: string;
  action?: SignalAction | "";
  sector?: string;
  market_cap?: string;
  strategy?: string;
  holding_period?: string;
  regime?: string;
  min_expected_return?: number;
  min_rr?: number;
  min_reliability?: number;
  min_rel_volume?: number;
  preset?: string;
  limit?: number;
}

export interface ScreenerScanRequest extends ScreenerFilterParams {
  custom_symbols?: string[];
}

export interface ScreenerItem {
  signal_id: string;
  symbol: string;
  name: string;
  exchange: string;
  sector: string | null;
  market_cap_tier: string;
  last_price: number;
  change_pct: number;
  action: SignalAction;
  decision_tier: "BUY" | "SELL" | "IDEA" | "WAIT" | string;
  near_miss_score: number;
  failed_gate?: string | null;
  horizon: HorizonType;
  strategy_name: string;
  quality_level: string;
  ranking_score: number;
  expected_value_pct?: number | null;
  confidence_score: number;
  composite_score: number;
  entry_price: number;
  entry_zone: number[];
  stop_loss: number | null;
  target_1: number | null;
  target_2: number | null;
  target_3: number | null;
  expected_return_pct: number | null;
  risk_reward_ratio: number | null;
  expected_holding_period: string;
  calibrated_ml_probability: number | null;
  prob_target1_before_sl: number | null;
  prediction_uncertainty: number | null;
  model_agreement: number | null;
  prediction_reliability: number | null;
  evidence_sample_size?: number | null;
  evidence_ci_low_pct?: number | null;
  evidence_ci_high_pct?: number | null;
  regime: string;
  mtf_alignment_summary: string;
  entry_type?: string | null;
  entry_quality_gates?: Array<{ gate?: string; passed?: boolean; reason?: string }>;
  sector_strength_pct: number;
  relative_strength_pct: number;
  relative_volume: number;
  rsi_14: number | null;
  avg_daily_turnover_cr: number;
  categories: string[];
  why_selected: string[];
  primary_driver: string;
  created_at: string;
  last_data_update: string;
  expires_at: string;
  invalidation_condition: string;
  signal_status: string;
  reasons_pass?: string[];
  reasons_block?: string[];
  stage_trace?: Array<{ stage: string; passed: boolean; skipped: boolean; detail: string }>;
  lifecycle_state?: string | null;
  is_duplicate: boolean;
  is_delayed_data?: boolean;
  is_stale?: boolean;
  data_freshness_label?: string;
}

export interface ScreenerValidationIssue {
  symbol: string;
  check: string;
  detail: string;
}

export interface ScreenerValidation {
  status: string;
  items_checked: number;
  checks_run: number;
  checks_passed: number;
  checks_failed: number;
  issues: ScreenerValidationIssue[];
  checked_at: string;
}

export interface ScreenerResponse {
  horizon: HorizonType;
  timeframe: string;
  universe: string;
  category: string | null;
  scanned_count: number;
  eligible_count: number;
  excluded_count: number;
  excluded_stocks: ExcludedStock[];
  category_counts: Record<string, number>;
  gate_histogram?: Record<string, number>;
  generated_at_iso: string;
  items: ScreenerItem[];
  near_misses?: ScreenerItem[];
  validation?: ScreenerValidation | null;
  ai_market_summary?: string | null;
  ai_top_picks?: Array<Record<string, unknown>>;
}

export interface SignalLedgerEntry {
  signal_id: string;
  symbol: string;
  exchange?: string;
  horizon?: string;
  timeframe?: string;
  action?: string;
  decision_tier?: string;
  idea_direction?: string | null;
  strategy_name?: string;
  entry_type?: string;
  entry_price?: number | null;
  stop_loss?: number | null;
  target_1?: number | null;
  target_2?: number | null;
  risk_reward_ratio?: number | null;
  gate_pass_fail_map?: Record<string, { passed?: boolean; reason?: string }>;
  blocking_reasons?: string[];
  data_freshness_label?: string;
  ml_probability?: number | null;
  model_version?: string | null;
  regime?: string | null;
  recorded_at?: string;
  realized_outcome?: {
    status?: string;
    exit_price?: number | null;
    return_pct?: number | null;
    net_pnl_inr?: number | null;
    evaluated_at?: string | null;
  } | null;
}

export interface SignalLedgerResponse {
  entries: SignalLedgerEntry[];
  total_ledger_entries: number;
  disabled_strategies: Record<string, unknown>;
  strategy_rolling_metrics: Array<Record<string, unknown>>;
  last_health_check_at: string | null;
  arbitration?: Record<string, unknown>;
}

export interface RealizedOutcomeWindow {
  window_days: number;
  total_resolved: number;
  overall?: {
    resolved_trades?: number;
    win_rate_pct?: number | null;
    avg_return_pct?: number | null;
    avg_net_return_pct?: number | null;
    profit_factor?: number | null;
  };
}

export interface RealizedOutcomesResponse {
  summary: {
    total_ledger_entries: number;
    disabled_strategies: Record<string, unknown>;
    retrain_recommended: boolean;
  };
  rolling_analytics: {
    computed_at?: string;
    windows?: Record<string, RealizedOutcomeWindow>;
  };
  degradation: {
    retrain_recommended?: boolean;
    degraded_strategies?: string[];
    degraded_models?: string[];
    checked_at?: string;
  };
  recent_outcomes: SignalLedgerEntry[];
}

export type TerminalTab =
  | "dashboard"
  | "screener"
  | "research"
  | "research_lab"
  | "portfolio"
  | "performance"
  | "monitoring";

// ---------------------------------------------------------------------------
// Phase 3 Research Lab (research-only; experimental/paper/production separated)
// ---------------------------------------------------------------------------
export interface ResearchMetrics {
  trades?: number;
  win_rate_pct?: number;
  net_return_pct?: number;
  expectancy_pct?: number;
  profit_factor?: number;
  max_drawdown_pct?: number;
  sharpe_ratio?: number;
  sortino_ratio?: number;
  calmar_ratio?: number;
  target_before_stop_pct?: number;
  stop_before_target_pct?: number;
  signal_frequency_per_100_bars?: number;
  avg_holding_bars?: number;
  avg_cost_bps?: number;
  deflated_sharpe?: number;
  gap_through_stop_count?: number;
  bars_evaluated?: number;
  expiry_pct?: number;
  expectancy_divergence_pct?: number;
  cost_drag_bps?: number;
  backtest_oos_expectancy_pct?: number;
  feasible?: boolean;
  sufficient_observations?: boolean;
  mode?: string;
  [key: string]: unknown;
}

export interface ResearchHypothesisInfo {
  hypothesis_id: string;
  title: string;
  category: string;
  family: string;
  description: string;
  base_params: Record<string, unknown>;
  param_grid: Record<string, unknown[]>;
  feature_toggles: Record<string, boolean>;
}

export interface ResearchPromotionCheck {
  eligible?: boolean;
  passed_rules?: string[];
  failed_rules?: string[];
  regime_stability_ratio?: number;
}

export interface ResearchAcceptance {
  accepted?: boolean;
  validation_status?: string;
  failed_rules?: string[];
  passed_rules?: string[];
  composite_validation_score?: number;
  paper_alignment_status?: string;
}

export interface ResearchComboTrial {
  combo_index: number;
  params: Record<string, unknown>;
  objective: number;
  meets_trade_floor?: boolean;
  train_metrics?: ResearchMetrics;
}

export interface ResearchAblation {
  toggle: string;
  baseline?: boolean;
  flipped_to?: boolean;
  objective_delta?: number;
  trades?: number;
  error?: string;
}

export interface ResearchAnalyst {
  summary?: string;
  provider?: string;
  model?: string;
  disclaimer?: string;
}

export interface ResearchExperiment {
  experiment_id: string;
  hypothesis_id: string;
  title?: string;
  category?: string;
  family?: string;
  description?: string;
  status: string;
  code_version?: string;
  horizon?: string;
  params?: Record<string, unknown>;
  feature_toggles?: Record<string, boolean>;
  param_grid_size?: number;
  dataset?: Record<string, unknown>;
  splits?: Record<string, unknown>;
  cost_assumptions?: Record<string, unknown>;
  combo_trials?: ResearchComboTrial[];
  feature_ablation?: ResearchAblation[];
  metrics_is?: ResearchMetrics;
  metrics_oos?: ResearchMetrics;
  metrics_paper_replay?: ResearchMetrics;
  acceptance?: ResearchAcceptance;
  promotion_check?: ResearchPromotionCheck;
  decision_reasons?: string[];
  analyst?: ResearchAnalyst;
  created_at?: string;
  promoted_at?: string;
  promoted_by?: string;
}

export interface ResearchChampion {
  experiment_id: string;
  hypothesis_id?: string;
  params?: Record<string, unknown>;
  code_version?: string;
  oos_metrics?: ResearchMetrics;
  paper_replay?: ResearchMetrics;
  promoted_at?: string;
  promoted_by?: string;
  restored_at?: string;
  restored_by?: string;
}

export interface ResearchLeaderboardRow {
  experiment_id: string;
  hypothesis_id: string;
  category?: string;
  status: string;
  oos_trades: number;
  oos_expectancy_pct: number;
  oos_profit_factor: number;
  oos_max_drawdown_pct: number;
  composite_score: number;
  eligible: boolean;
  created_at?: string;
}

export interface ResearchPaperRow {
  experiment_id: string;
  hypothesis_id?: string;
  status?: string;
  mode?: string;
  trades?: number;
  expectancy_pct?: number;
  profit_factor?: number;
  max_drawdown_pct?: number;
  target_before_stop_pct?: number;
  expectancy_divergence_pct?: number;
  cost_drag_bps?: number;
  feasible?: boolean;
  sufficient_observations?: boolean;
}

export interface ResearchDeterioration {
  experiment_id?: string | null;
  status?: string;
  degraded?: boolean;
  reasons?: string[];
  latest?: Record<string, unknown>;
}

export interface ResearchPaperMonitor {
  champion?: ResearchChampion | null;
  deterioration?: ResearchDeterioration;
  rows?: ResearchPaperRow[];
  mode_note?: string;
}

export interface ResearchModelHealth {
  code_version?: string;
  llm_enabled?: boolean;
  llm_provider?: string;
  llm_model?: string | null;
  dataset?: Record<string, unknown>;
  cycle_enabled?: boolean;
  research_enabled?: boolean;
}

export interface ResearchLatestCycle {
  cycle_id?: string;
  started_at?: string;
  completed_at?: string;
  horizon?: string;
  symbols?: string[];
  hypotheses?: string[];
  results?: Array<Record<string, unknown>>;
  errors?: Array<Record<string, unknown>>;
  champion_experiment_id?: string | null;
  approval_required?: boolean;
  champion_deterioration?: ResearchDeterioration;
}

export interface ResearchOverview {
  research_enabled?: boolean;
  cycle_enabled?: boolean;
  champion?: ResearchChampion | null;
  counts?: Record<string, number>;
  total_experiments?: number;
  eligible_waiting_approval?: number;
  recent_experiments?: ResearchExperiment[];
  leaderboard?: ResearchLeaderboardRow[];
  latest_cycle?: ResearchLatestCycle | null;
  hypotheses?: ResearchHypothesisInfo[];
  paper_monitor?: ResearchPaperMonitor;
  model_health?: ResearchModelHealth;
}

export interface ResearchExperimentListResponse {
  experiments: ResearchExperiment[];
  count: number;
}

export interface ResearchReportsResponse {
  markdown: string;
  cycles: ResearchLatestCycle[];
}

export interface WatchlistStockItem {
  symbol: string;
  exchange: string;
  name?: string | null;
  sector?: string | null;
  last_price?: number | null;
  change_pct?: number | null;
  added_at: string;
}

export interface WatchlistItem {
  id: string;
  name: string;
  stocks: WatchlistStockItem[];
  created_at: string;
}

export interface SavedScreenerItem {
  id: string;
  name: string;
  filters: Record<string, unknown>;
  created_at: string;
}

export interface PaperTradeItem {
  trade_id: string;
  signal_id?: string | null;
  symbol: string;
  exchange: string;
  side: "BUY" | "SELL";
  horizon: string;
  strategy_name: string;
  regime_at_entry: string;
  entry_price: number;
  current_price: number | null;
  exit_price: number | null;
  quantity: number;
  stop_loss: number | null;
  target_1: number | null;
  allocated_capital_inr: number;
  risk_to_stop_inr: number;
  entry_cost_inr?: number;
  exit_cost_inr?: number;
  total_execution_cost_inr?: number;
  gross_pnl_inr?: number | null;
  unrealized_pnl_inr: number | null;
  realized_pnl_inr: number | null;
  return_pct: number | null;
  status: "OPEN" | "CLOSED";
  exit_reason: string | null;
  opened_at: string;
  closed_at: string | null;
  notes: string;
}

export interface PortfolioExposure {
  initial_capital_inr: number;
  available_cash_inr: number;
  invested_capital_inr: number;
  exposure_pct: number;
  total_risk_to_stops_inr: number;
  risk_allocation_pct: number;
  open_positions_count: number;
  closed_trades_count: number;
  unrealized_pnl_inr: number;
  realized_pnl_inr: number;
  sector_exposure: Record<string, number>;
}

export interface PortfolioSummaryResponse {
  watchlists: WatchlistItem[];
  saved_stocks: WatchlistStockItem[];
  open_trades: PaperTradeItem[];
  closed_trades: PaperTradeItem[];
  exposure: PortfolioExposure;
  signal_history: SignalOut[];
}

export interface MonthlyPerfRow {
  month: string;
  trades: number;
  win_rate_pct: number;
  return_pct: number;
  pnl: number;
}

export interface StrategyPerfRow {
  strategy_name: string;
  trades: number;
  win_rate_pct: number;
  avg_return_pct: number;
  profit_factor: number;
  total_pnl: number;
}

export interface RegimePerfRow {
  regime: string;
  trades: number;
  win_rate_pct: number;
  avg_return_pct: number;
  pnl: number;
}

export interface PerformanceMetricsBlock {
  source_label: string;
  bars_evaluated: number;
  total_trades: number;
  win_rate_pct: number;
  profit_factor: number;
  expectancy_pct: number;
  max_drawdown_pct: number;
  avg_return_pct: number;
  avg_loss_pct: number;
  sharpe_ratio: number;
  sortino_ratio: number;
  calmar_ratio?: number;
  avg_winning_trade_pct?: number;
  avg_holding_bars?: number;
  max_consecutive_losses?: number;
  independent_trades?: number;
  gross_return_pct?: number;
  total_execution_costs_inr?: number;
  cost_breakdown?: Record<string, number>;
  gap_through_stop_count?: number;
  total_return_pct: number;
  monthly_performance: MonthlyPerfRow[];
  strategy_performance: StrategyPerfRow[];
  regime_performance: RegimePerfRow[];
  note: string;
}

export interface PerformanceSummaryResponse {
  symbol: string;
  horizon: HorizonType;
  generated_at_iso: string;
  backtested: PerformanceMetricsBlock;
  paper_trading: PerformanceMetricsBlock;
  live_vs_backtest_comparison?: Record<string, unknown>;
}

export interface PositionSizeAuditResponse {
  sizing: {
    capital_inr: number;
    risk_pct: number;
    risk_budget_inr: number;
    entry_price: number;
    stop_loss: number;
    stop_loss_distance: number;
    raw_quantity: number;
    cost_adjusted_quantity: number;
    liquidity_capped_quantity: number;
    final_quantity: number;
    allocated_capital_inr: number;
    est_execution_cost_inr: number;
    est_cost_bps: number;
    max_loss_with_costs_inr: number;
    warnings: string[];
  };
  correlation: {
    max_correlation: number;
    correlated_with: string | null;
    pairs: Record<string, number>;
  };
  risk_audit: {
    approved: boolean;
    blocks: string[];
    warnings: string[];
    checks: { rule: string; passed: boolean; detail: string }[];
  };
}

export interface ValidationReportResponse {
  symbol: string;
  horizon: HorizonType;
  timeframe: string;
  strategy_name: string;
  cost_mode: string;
  summary: {
    trades: number;
    win_rate_pct: number;
    net_return_pct: number;
    gross_return_pct: number;
    total_execution_costs_inr: number;
    cost_breakdown: Record<string, number>;
    expectancy_pct: number;
    profit_factor: number;
    max_drawdown_pct: number;
    sortino_ratio: number;
    calmar_ratio: number;
    gap_through_stop_count: number;
  };
  chronological_split: {
    train_bars: number;
    test_bars: number;
    purge_bars: number;
    embargo_bars: number;
    in_sample: Record<string, number>;
    out_of_sample: Record<string, number>;
  };
  walk_forward_purged_cv: {
    folds_count: number;
    total_purged_embargo_bars: number;
    aggregate_oos: Record<string, number>;
    folds: {
      fold: number;
      train_bars: number;
      test_bars: number;
      purged_embargo_bars: number;
      is_return_pct: number;
      oos_return_pct: number;
      oos_expectancy_pct: number;
      oos_trades: number;
    }[];
  };
  monte_carlo: {
    simulations: number;
    p5_return_pct: number;
    p50_return_pct: number;
    p95_return_pct: number;
    p95_max_drawdown_pct: number;
    prob_positive_profit: number;
  };
  parameter_sensitivity: {
    grid_points: number;
    positive_grid_points: number;
    stability_ratio: number;
    grid: {
      atr_stop_mult: number;
      target_pct: number;
      trades: number;
      net_return_pct: number;
      expectancy_pct: number;
      profit_factor: number;
    }[];
  };
  probability_calibration_summary: string;
  bias_audit: Record<string, boolean>;
  regime_performance: { regime: string; trades: number; win_rate_pct: number; avg_return_pct: number }[];
  stock_performance: { symbol: string; sector: string; trades: number; win_rate_pct: number; net_return_pct: number; expectancy_pct: number }[];
  sector_performance: { sector: string; stocks_tested: number; avg_net_return_pct: number }[];
  acceptance_report: {
    strategy_name: string;
    accepted: boolean;
    validation_status: "VALIDATED" | "REJECTED_UNVALIDATED";
    failed_rules: string[];
    passed_rules: string[];
    paper_alignment_status: string;
    composite_validation_score: number;
  };
}

export interface OptunaOptimizeResponse {
  status: string;
  strategy_name: string;
  horizon: string;
  trials_run?: number;
  best_params?: {
    atr_stop_mult: number;
    target_return_pct: number;
    max_holding_bars: number;
  };
  in_sample?: Record<string, number>;
  out_of_sample?: Record<string, number>;
  oos_max_drawdown_pct?: number;
  acceptance_report?: ValidationReportResponse["acceptance_report"];
  auto_deploy_approved: boolean;
  deployment_gate_reason: string;
}

export interface DashboardAlertItem {
  signal_id: string;
  symbol: string;
  exchange: string;
  direction: string;
  horizon: string;
  strategy_name: string;
  status: string;
  entry_price: number;
  stop_loss: number | null;
  last_updated: string;
}

export interface DashboardSummaryResponse {
  overview: MarketOverview;
  providers: ProviderCapability[];
  top_bullish: ScreenerItem[];
  top_bearish: ScreenerItem[];
  short_term_signals: ScreenerItem[];
  intraday_opportunities: ScreenerItem[];
  swing_opportunities: ScreenerItem[];
  unusual_volume_stocks: ScreenerItem[];
  recent_alerts: DashboardAlertItem[];
  horizons_pending?: boolean;
  signals_pending?: boolean;
  generated_at_iso: string;
}

export interface DashboardSignalsResponse {
  universe: string;
  top_bullish: ScreenerItem[];
  top_bearish: ScreenerItem[];
  short_term_signals: ScreenerItem[];
  unusual_volume_stocks: ScreenerItem[];
  signals_pending: boolean;
  generated_at_iso: string;
}

export interface DashboardHorizonsResponse {
  universe: string;
  intraday_opportunities: ScreenerItem[];
  swing_opportunities: ScreenerItem[];
  horizons_pending: boolean;
  generated_at_iso: string;
}

export interface RefreshJobStatus {
  job_id: string;
  status: string;
  progress_pct: number;
  current_step: string;
  steps_completed: string[];
  started_at: string;
  completed_at: string | null;
  exact_update_timestamp: string | null;
  providers_available: string[];
  ml_recalculated_symbols: string[];
  rankings_updated: number;
  error: string | null;
  response?: RefreshResponse | null;
}

export interface MonitoringAlertItem {
  alert_id: string;
  event_type: string;
  symbol: string;
  title: string;
  message: string;
  severity: "INFO" | "WARNING" | "CRITICAL" | string;
  acknowledged: boolean;
  created_at: string;
  metadata: Record<string, unknown>;
}

export interface AlertPreferences {
  in_app_enabled: boolean;
  telegram_enabled: boolean;
  telegram_bot_token: string;
  telegram_chat_id: string;
  email_enabled: boolean;
  email_to: string;
  smtp_host: string;
  smtp_port: number;
  smtp_user: string;
  smtp_password: string;
  web_push_enabled: boolean;
  web_push_webhook_url: string;
  min_confidence: number;
  enabled_event_types: string[];
}

export interface AutomationLogItem {
  log_id: string;
  timestamp: string;
  level: string;
  job: string;
  message: string;
}

export interface MonitoringStatusResponse {
  calendar: {
    ist_timestamp: string;
    session_status: string;
    is_market_open: boolean;
    is_pre_open: boolean;
    is_trading_day: boolean;
    holiday_name: string | null;
    special_session_name: string | null;
    trading_halt_active: boolean;
    halt_reason: string | null;
    intraday_scanning_allowed: boolean;
  };
  automation_enabled: boolean;
  auto_trading_enabled: boolean;
  safety_policy: string;
  last_data_refresh: string | null;
  last_successful_scan: string | null;
  last_model_prediction: string | null;
  last_successful_training: string | null;
  provider_connection_status: string;
  active_providers: string[];
  data_source: string;
  data_delay_status: string;
  active_signals_count: number;
  unacknowledged_alerts_count: number;
  failed_jobs_count: number;
  scan_intervals: Record<
    string,
    {
      enabled: boolean;
      intraday: boolean;
      horizon: string;
      last_run_at: string | null;
      last_status: string;
    }
  >;
  recent_refresh_jobs: RefreshJobStatus[];
  logs: AutomationLogItem[];
}

export interface MLOpsBreakdownRow {
  total: number;
  mature: number;
  pending: number;
  win_rate_pct: number | null;
  avg_gross_return_pct: number | null;
  avg_net_return_pct: number | null;
  avg_cost_bps: number | null;
  brier_score: number | null;
  ece: number | null;
}

export interface MLOpsSummaryResponse {
  symbol: string;
  horizon: string;
  last_model_prediction_at: string | null;
  last_successful_training_at: string | null;
  last_labeling_at?: string | null;
  last_universe_cycle_at?: string | null;
  total_predictions_logged: number;
  verified_outcomes_count: number;
  pending_outcomes_count: number;
  coverage?: {
    total_predictions: number;
    unique_symbols: number;
    pending_count: number;
    mature_count: number;
    unavailable_model_count: number;
    idea_or_wait_count: number;
    last_prediction_at: string | null;
  };
  performance_metrics: {
    samples_evaluated: number;
    prediction_accuracy: number | null;
    calibration_error_ece: number | null;
    brier_score: number | null;
    precision: number | null;
    recall: number | null;
    model_agreement: number;
    baseline_accuracy: number;
    performance_drift: number;
    performance_drift_detected: boolean;
    note: string;
  };
  feature_drift: {
    status: string;
    max_psi: number;
    feature_psi?: Record<string, number>;
  };
  registry: {
    symbol: string;
    horizon: string;
    active_version: string | null;
    previous_active_version?: string | null;
    versions: {
      version: string;
      trained_at_utc: string;
      production_ready: boolean;
      metrics: Record<string, number>;
    }[];
  };
  pooled_registry?: {
    symbol: string;
    horizon: string;
    active_version: string | null;
    previous_active_version?: string | null;
    versions: {
      version: string;
      trained_at_utc: string;
      production_ready: boolean;
      metrics: Record<string, number>;
    }[];
  };
  breakdown_by_horizon?: Record<string, MLOpsBreakdownRow>;
  breakdown_by_sector?: Record<string, MLOpsBreakdownRow>;
  breakdown_by_regime?: Record<string, MLOpsBreakdownRow>;
  breakdown_by_symbol?: Record<string, MLOpsBreakdownRow>;
  shadow_candidates?: {
    symbol: string;
    horizon: string;
    version: string;
    evaluated_at: string;
    deployed: boolean;
    reason: string;
    metrics: Record<string, number>;
  }[];
  paper_trade_summary?: {
    available: boolean;
    separation_note: string;
    total_closed_trades?: number;
    win_rate_pct?: number;
    total_net_pnl_inr?: number;
    profit_factor?: number;
    expectancy_inr?: number;
    max_drawdown_pct?: number;
    error?: string;
  };
  last_errors?: { at: string; operation: string; error: string }[];
  recent_cycles: {
    symbol: string;
    horizon: string;
    regime: string;
    timestamp: string;
    retrained: boolean;
    candidate_version: string | null;
    deployed: boolean;
    decision_reason: string;
    steps_executed: string[];
  }[];
}
