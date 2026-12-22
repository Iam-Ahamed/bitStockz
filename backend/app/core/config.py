"""Application configuration powered by Pydantic Settings."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Dict, List

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed environment-driven settings for bitStockz."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "bitStockz Quant Intelligence"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    SECRET_KEY: str = "dev-insecure-secret-change-in-production"

    # Security, Authentication & Rate Limiting
    AUTH_ENABLED: bool = False
    API_AUTH_KEY: str = ""
    ADMIN_USERNAME: str = "admin"
    ADMIN_PASSWORD: str = ""
    AUTH_TOKEN_TTL_HOURS: int = 24
    ALLOW_PRIVATE_WEBHOOKS: bool = False
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_PER_MINUTE: int = 240
    RATE_LIMIT_HEAVY_PER_MINUTE: int = 30
    WS_MAX_CONNECTIONS: int = 100
    WS_ALLOW_QUERY_TOKEN: bool = False
    REQUIRE_DB_PERSISTENCE: bool = False

    # Scheduler ownership: Celery beat owns production scans; "inprocess" is dev-only.
    SCHEDULER_MODE: str = "celery"
    # Shared state: "json" (dev fallback) or "postgres" (multi-process source of truth).
    STATE_STORE_BACKEND: str = "json"
    # Admission control for CPU-heavy jobs (walk-forward validate / Optuna optimize).
    HEAVY_JOB_PER_USER_CONCURRENCY: int = 1
    HEAVY_JOB_MAX_QUEUE_DEPTH: int = 2
    HEAVY_JOB_QUEUE_TIMEOUT_SECONDS: float = 120.0

    BACKEND_CORS_ORIGINS: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "bitstockz"
    POSTGRES_USER: str = "bitstockz_app"
    POSTGRES_PASSWORD: str = ""
    DATABASE_URL: str = "postgresql+asyncpg://bitstockz_app@localhost:5432/bitstockz"
    DATABASE_SYNC_URL: str = "postgresql+psycopg2://bitstockz_app@localhost:5432/bitstockz"

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    REDIS_PASSWORD: str = ""
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    DEFAULT_MARKET: str = "NSE"
    MARKET_TIMEZONE: str = "Asia/Kolkata"
    DEFAULT_CAPITAL_INR: float = 1_000_000.0
    MAX_RISK_PER_TRADE_PCT: float = 1.0
    MIN_RISK_REWARD_RATIO: float = 1.5
    TARGET_SHORT_TERM_RETURN_MIN_PCT: float = 2.0
    TARGET_SHORT_TERM_RETURN_MAX_PCT: float = 3.0

    # Configurable Signal Quality, Strategy Confirmation, ML Veto & Risk Gate Policy
    MIN_ML_BULLISH_PROB_FOR_BUY: float = 0.55
    MIN_ML_BEARISH_PROB_FOR_SELL: float = 0.55
    MIN_STRATEGY_TRADES: int = 12
    MIN_STRATEGY_PROFIT_FACTOR: float = 1.30
    MIN_STRATEGY_EXPECTANCY_PCT: float = 0.0
    WILSON_Z_SCORE: float = 1.96
    MIN_STOP_ATR_MULT: float = 1.20
    MAX_STOP_RISK_PCT: float = 8.0
    UNUSUAL_REGIME_SIZE_MULT: float = 0.50
    UNUSUAL_REGIME_MIN_RR: float = 1.75
    UNUSUAL_REGIME_THRESHOLD_BOOST: float = 8.0
    MTF_STRONG_THRESHOLD: float = 45.0
    MTF_MODERATE_THRESHOLD: float = 20.0

    # Configurable Phase 2 Entry-Quality Gate Thresholds
    ENTRY_BREAKOUT_REL_VOL_MIN: float = 1.50
    ENTRY_MAX_EMA20_ATR_EXTENSION: float = 2.00
    ENTRY_MTF_RSI_OVERBOUGHT: float = 68.0
    # Minimum number of distinct timeframes that must simultaneously exceed the RSI
    # threshold before the cross-timeframe overbought gate can fire.
    ENTRY_MTF_RSI_MIN_TIMEFRAMES: int = 2
    ENTRY_MIN_HTF_RR: float = 1.50
    ENTRY_HTF_EMA50_SLOPE_BARS: int = 5
    ENTRY_HIGH_BREADTH_PCT: float = 75.0
    ENTRY_MIN_BETA_ALPHA_PCT: float = 0.25

    # Configurable Phase 3 OOS Validation, Calibration, Triple-Barrier & Event Guard
    ML_EMBARGO_BARS: int = 5
    ML_TRIPLE_BARRIER_TP_ATR_MULT: float = 1.50
    ML_TRIPLE_BARRIER_SL_ATR_MULT: float = 1.20
    ML_CALIBRATION_BINS: int = 5
    ML_SHAP_STABILITY_MIN_FOLDS: int = 2
    ML_SHAP_MIN_SIGN_CONSISTENCY: float = 0.55
    WF_MIN_EMBARGO_BARS: int = 7
    EARNINGS_EXCLUSION_WINDOW_DAYS: int = 3
    CORPORATE_ACTION_GUARD_DAYS: int = 3
    CORPORATE_ACTION_UNADJUSTED_JUMP_PCT: float = 38.0

    # Configurable Phase 3 Meta-Labeling gate (P(target before stop | strategy candidate))
    META_LABEL_ENABLED: bool = True
    # What the chain does when the ML layer has no probability for a bar.  "veto" keeps the
    # historical behaviour.  "strict_rr" records the signal as ML-unavailable (never as a
    # bearish model verdict) and passes it only when the risk plan clears a higher R:R bar,
    # which is a conservative control rather than an absence of one.
    ML_MISSING_POLICY: str = "strict_rr"
    # A missing model probability must raise the R:R bar, not veto every scan.  The
    # screener runs inference only, so a missing bundle is common; 1.2 x the 1.5 floor
    # (1.8) matches the strategy target-1 geometry instead of demanding an unreachable 2.25.
    ML_MISSING_RR_BUFFER: float = 1.2
    # One model rule for every path: infer from a promoted saved bundle, and treat a missing
    # bundle as missing evidence.  When True, the stock-detail path trains a throwaway
    # per-symbol model, which lets the detail page veto a signal that the scan cannot see.
    # The scan and the detail page then disagree on the same symbol.  Keep it False so both
    # paths apply ML_MISSING_POLICY to the same inputs.
    ML_ON_DEMAND_TRAINING: bool = False
    MIN_META_CANDIDATES: int = 25
    MIN_META_LABEL_PROB: float = 0.50
    # Minimum out-of-sample ROC AUC for the meta-labeler's probability to be allowed to veto
    # a trade.  Below this the model has no demonstrable skill and its probability is
    # reported for information only, so a noisy meta-model cannot block every signal.
    META_LABEL_MIN_AUC: float = 0.55

    # Configurable Phase 4 Decision Ledger & Rolling Auto-Disable Policy
    STRATEGY_ROLLING_OUTCOME_WINDOW: int = 30
    STRATEGY_MIN_ROLLING_PF: float = 1.00
    STRATEGY_AUTO_DISABLE_ENABLED: bool = True
    OUTCOME_FEEDBACK_MULTIPLIER_ENABLED: bool = False
    OUTCOME_FEEDBACK_MIN_SAMPLES: int = 20

    # Configurable Phase 2 Arbitration Hysteresis (direction flips need stronger evidence)
    HYSTERESIS_COOLDOWN_SECONDS: float = 3600.0
    HYSTERESIS_MIN_HOLD_SECONDS: float = 1800.0
    HYSTERESIS_FLIP_CONFIDENCE_MARGIN: float = 8.0
    ARBITER_STATE_BACKEND: str = "json"  # json | postgres | off

    # Two-stage screener funnel: how many eligible stocks get the full AI/ML evaluation.
    # Small values make a BUY signal rare because most eligible stocks are never scored.
    # Raise it to widen coverage; lower it to make a broad-universe scan finish faster.
    SCREENER_MAX_DEEP_CANDIDATES: int = 400
    SCREENER_FETCH_WORKERS: int = 16
    SCREENER_STAGE1_WORKERS: int = 12
    SCREENER_STAGE2_WORKERS: int = 12
    # How long the dashboard reuses its cached intraday/swing panel before it starts a
    # background refresh again (seconds). A longer value means fewer long scans.
    DASHBOARD_HORIZON_PANEL_TTL_SECONDS: int = 1800
    # The dashboard short-term preview is a lightweight background scan: the request never
    # waits for it, and it deep-scores only this many stage-1 candidates.
    DASHBOARD_PREVIEW_MAX_DEEP_CANDIDATES: int = 8

    # Configurable Phase 5 Portfolio Constraints for the tiered scanner
    PORTFOLIO_MAX_CONCURRENT_SIGNALS: int = 25
    PORTFOLIO_MAX_PER_SECTOR: int = 6
    PORTFOLIO_MAX_CAPITAL_AT_RISK_PCT: float = 20.0

    # Signal generation engine weights, strategy bias, and composite threshold
    SIGNAL_ENGINE_WEIGHTS: Dict[str, float] = Field(
        default_factory=lambda: {
            "technical": 0.25,
            "price_action": 0.15,
            "smc": 0.20,
            "ict": 0.15,
            "mtf": 0.15,
            "ml": 0.10,
        }
    )
    SIGNAL_CONFIRMED_STRATEGY_BIAS: float = 4.0
    SIGNAL_BASE_COMPOSITE_THRESHOLD: float = 20.0

    # Phase 5 expected-value cost assumption (% of entry, roundtrip statutory+spread+slippage)
    EV_ROUNDTRIP_COST_PCT: float = 0.20

    # Phase 5 correlation guard: |Pearson r| of daily returns vs accepted scanner signals.
    # 0 disables the guard; the sector cap still applies.
    PORTFOLIO_MAX_CORRELATION: float = 0.85
    PORTFOLIO_CORRELATION_LOOKBACK_BARS: int = 60

    # Phase 3/4 Optuna search-space limits and parameter-stability gate
    OPTUNA_MAX_TRIALS: int = 40
    OPTUNA_TIMEOUT_SECONDS: int = 120
    OPTUNA_STABILITY_TOP_FRACTION: float = 0.25
    OPTUNA_STABILITY_CV_MAX: float = 0.35

    # ------------------------------------------------------------------
    # Phase 3 Autonomous Quant Strategy Research Lab
    # ------------------------------------------------------------------
    # The lab is a research-only surface: it never mutates live trading config and never
    # places orders.  Promotion to champion requires an explicit human approval call.
    RESEARCH_ENABLED: bool = True
    RESEARCH_CYCLE_ENABLED: bool = True
    # Deterministic numerical metrics are always computed in Python.  The LLM is an analyst
    # only and is disabled by default; when enabled it must be a local/free endpoint.
    RESEARCH_LLM_ENABLED: bool = False
    RESEARCH_LLM_PROVIDER: str = "ollama"  # ollama | openai_compatible | none
    RESEARCH_LLM_BASE_URL: str = "http://localhost:11434"
    RESEARCH_LLM_MODEL: str = "llama3.1"
    RESEARCH_LLM_API_KEY: str = ""
    RESEARCH_LLM_TIMEOUT_SECONDS: float = 20.0

    # Bounded search / compute budget (no unlimited combinatorial mining).
    RESEARCH_MAX_EXPERIMENTS_PER_CYCLE: int = 3
    RESEARCH_MAX_PARAM_COMBOS: int = 4
    RESEARCH_MAX_SYMBOLS_PER_EXPERIMENT: int = 32
    RESEARCH_MAX_DATASET_BARS: int = 750
    RESEARCH_MIN_BARS_PER_SYMBOL: int = 120
    # Chronological splits: train -> out-of-sample validation -> paper replay holdout.
    # The paper slice is never used for selection or OOS gating; it only simulates
    # forward paper execution (predicted vs actual) and is labelled as a replay.
    RESEARCH_TRAIN_RATIO: float = 0.60
    RESEARCH_OOS_RATIO: float = 0.25
    RESEARCH_PAPER_RATIO: float = 0.15
    RESEARCH_MIN_TRAIN_TRADES: int = 8
    RESEARCH_PURGE_BARS: int = 5
    RESEARCH_EMBARGO_BARS: int = 7

    # Predefined out-of-sample promotion criteria (never in-sample).
    RESEARCH_OOS_MIN_TRADES: int = 20
    RESEARCH_PROMOTION_MIN_EXPECTANCY_PCT: float = 0.05
    RESEARCH_PROMOTION_MIN_PF: float = 1.10
    RESEARCH_PROMOTION_MAX_DRAWDOWN_PCT: float = 18.0
    RESEARCH_PROMOTION_MIN_REGIME_STABILITY: float = 0.40

    # Paper-trading validation thresholds.
    RESEARCH_PAPER_MIN_TRADES: int = 20
    RESEARCH_PAPER_MAX_DRAWDOWN_PCT: float = 15.0
    RESEARCH_PAPER_SLIPPAGE_ALERT_BPS: float = 35.0
    RESEARCH_DETERIORATION_MIN_TRADES: int = 15
    RESEARCH_DETERIORATION_PF_FLOOR: float = 0.95
    RESEARCH_DETERIORATION_EXPECTANCY_FLOOR_PCT: float = -0.10

    # Scheduled cycle scope.
    RESEARCH_CYCLE_HORIZON: str = "short_term"
    RESEARCH_CYCLE_UNIVERSE: str = "NIFTY50"
    RESEARCH_CYCLE_SYMBOLS: str = "RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,SBIN,LT,ITC"
    # Comma-separated research hypothesis ids to run each cycle (bounded).
    RESEARCH_CYCLE_HYPOTHESES: str = "momentum_ema_rsi,breakout_donchian_volume"

    # Scheduled Celery Background Scan Scope
    CELERY_INTRADAY_SCAN_UNIVERSE: str = "NIFTY50"
    CELERY_EOD_SCAN_UNIVERSE: str = "NIFTY200"

    # Continuous-Learning Pipeline (Pooled Horizon Models, Mature Labels & Challenger Gates)
    MLOPS_UNIVERSE: str = "NIFTY200"
    MLOPS_HORIZONS: str = "short_term,swing"
    MLOPS_MIN_PROMOTION_SAMPLES: int = 120
    MLOPS_MIN_OOF_AUC: float = 0.52
    MLOPS_MAX_BRIER: float = 0.26
    MLOPS_MAX_ECE: float = 0.15
    MLOPS_MIN_NET_EXPECTANCY_PCT: float = 0.0
    MLOPS_MAX_DRAWDOWN_PCT: float = 25.0
    MLOPS_MAX_PSI_DRIFT: float = 0.25
    MLOPS_SHADOW_ENABLED: bool = True
    MLOPS_POOLED_MIN_SYMBOLS: int = 3
    MLOPS_POOLED_MAX_SYMBOLS: int = 40
    MLOPS_HOLDOUT_RATIO: float = 0.15
    MLOPS_LABEL_DATABASE_URL: str = ""  # Optional override; defaults to DATABASE_SYNC_URL

    ENABLE_DELAYED_FALLBACK: bool = True
    STALE_INTRADAY_THRESHOLD_SECONDS: int = 300
    STALE_DAILY_THRESHOLD_HOURS: int = 96
    CACHE_OVERVIEW_TTL_SECONDS: int = 60
    CACHE_QUOTE_TTL_SECONDS: int = 60

    # Optional licensed Indian broker data providers
    KITE_API_KEY: str = ""
    KITE_ACCESS_TOKEN: str = ""
    UPSTOX_ACCESS_TOKEN: str = ""
    ANGEL_API_KEY: str = ""
    ANGEL_ACCESS_TOKEN: str = ""
    DHAN_CLIENT_ID: str = ""
    DHAN_ACCESS_TOKEN: str = ""
    UDIFF_BHAVCOPY_DIR: str = ""

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | List[str]) -> List[str]:
        if isinstance(value, str):
            if value.lstrip().startswith("["):
                return json.loads(value)
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("SCHEDULER_MODE", mode="before")
    @classmethod
    def validate_scheduler_mode(cls, value: str) -> str:
        """Only one scheduler may own scans: celery (default), inprocess (dev) or disabled."""
        mode = str(value or "celery").strip().lower()
        allowed = {"celery", "inprocess", "disabled"}
        if mode not in allowed:
            raise ValueError(f"SCHEDULER_MODE must be one of {sorted(allowed)}, got {value!r}")
        return mode

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Enforce non-default secret hygiene and auth settings when APP_ENV == production."""
        if self.APP_ENV.lower() == "production":
            insecure_markers = {
                "",
                "dev-insecure-secret-change-in-production",
                "CHANGE_ME_USE_OPENSSL_RAND_HEX_32",
                "changeme",
                "password",
                "admin",
            }
            if self.DEBUG:
                raise ValueError("DEBUG must be False in production.")
            if not self.AUTH_ENABLED:
                raise ValueError("AUTH_ENABLED must be True in production.")
            if self.SECRET_KEY in insecure_markers or len(self.SECRET_KEY) < 24:
                raise ValueError("SECRET_KEY must be set to a strong >=24-char secret in production.")
            if self.API_AUTH_KEY in insecure_markers or len(self.API_AUTH_KEY) < 24:
                raise ValueError("API_AUTH_KEY must be set to a strong >=24-char key in production.")
            if self.ADMIN_PASSWORD in insecure_markers or len(self.ADMIN_PASSWORD) < 12:
                raise ValueError("ADMIN_PASSWORD must be set to a strong >=12-char password in production.")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
