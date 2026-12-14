# Continuous Learning & MLOps Pipeline

This document describes the durable, leakage-resistant continuous-learning pipeline in bitStockz.

## Architecture Overview

1. **Durable Prediction Capture (`mlops_predictions`)**
   - Every scored opportunity from both the screener (`run_screener`) and stock analysis (`analyze_symbol`) is logged idempotently via `MLOpsPredictionStore.record_opportunity(...)` — including `IDEA`, `WAIT`, and `unavailable`-model rows (never fabricating a probability).
   - Idempotency key: `EXCHANGE:SYMBOL:HORIZON:BAR_TIMESTAMP:MODEL_VERSION`.
   - Each row stores `bar_timestamp`, `model_version`, `model_scope` (`symbol` | `pooled` | `unavailable`), `predicted_prob`, `base_rate`, `feature_snapshot` + SHA-256 `feature_ref`, `regime`, `sector`, `decision_tier`, `action`, `gate_results`, and risk levels (`stop_loss`, `target_1`, `target_2`).
   - Market-prediction outcomes are kept **strictly separate** from paper-trade execution fills and P&L (`paper_trades`).

2. **Mature Cost-Adjusted Labeling Pipeline**
   - `MLOpsPredictionStore.label_mature_predictions(...)` only labels `PENDING_HORIZON` rows after the full horizon has elapsed using later, **completed** market bars (`> bar_timestamp`; incomplete forming daily/intraday bars are excluded).
   - Exit method: chronological triple-barrier (`STOP_LOSS` checked conservatively before `TARGET_HIT` when both touch on the same bar, otherwise `TIME_EXIT` at the close of bar `horizon_bars - 1`).
   - Costs: Indian statutory + friction round-trip costs via `ExecutionCostCalculator` (`INTRADAY` for scalping/intraday, `DELIVERY` for short_term/swing). Both `gross_return_pct`, `cost_bps`, and `net_return_pct` are persisted.
   - Already-labeled `MATURE` rows are never overwritten.

3. **Universe Coverage & Pooled Horizon Models**
   - `scheduled_model_evaluation` in `backend/app/workers/tasks.py` runs `ContinuousLearningService.run_universe_learning_cycle(...)` dynamically across `MLOPS_UNIVERSE` (default `NIFTY200`, capped by `MLOPS_POOLED_MAX_SYMBOLS`) instead of the legacy 4-symbol list.
   - Pooled models per horizon are persisted under `__POOLED__/{horizon}/vN` in `ModelManager`.
   - Scan-time inference (`fast_screener_mode=True`) **never trains**: it checks the active per-symbol bundle first, then falls back to the active pooled horizon bundle, and otherwise returns `inference_unavailable` (`bullish_probability = None`).

4. **Chronological Validation, Shadow Testing & Gated Promotion**
   - Pooled training sorts the panel strictly chronologically, reserves an untouched out-of-time holdout (`MLOPS_HOLDOUT_RATIO`), and applies purge + embargo gaps (`>= horizon_bars`) between train and validation/holdout.
   - Stratified metrics are computed by `symbol`, `sector`, and `regime`.
   - Challengers are saved as shadow candidates (`auto_promote_if_empty=False`) and promoted **only** when all explicit gates pass:
     - `min_samples` (`MLOPS_MIN_PROMOTION_SAMPLES`)
     - `min_oof_auc` (`MLOPS_MIN_OOF_AUC`)
     - `max_brier` (`MLOPS_MAX_BRIER`)
     - `max_ece` (`MLOPS_MAX_ECE`)
     - `min_net_expectancy_pct` (`MLOPS_MIN_NET_EXPECTANCY_PCT`, net of Indian costs)
     - `max_drawdown_pct` (`MLOPS_MAX_DRAWDOWN_PCT`)
     - `beats_or_matches_champion` (when an active champion exists)
   - Rollback is preserved via `previous_active_version` in `active.json` and `POST /api/v1/monitoring/mlops/rollback`.

5. **Safety Separation**
   - Learning only updates probability estimates inside saved bundles. It never bypasses event, stop-loss, or R:R gates and never places live orders automatically.

## Scheduler & Deployment Requirements

The nightly pipeline runs automatically **only** when both Celery services are deployed and healthy:
- `celery_worker` — executes `app.workers.tasks.scheduled_model_evaluation`
- `celery_beat` — triggers `controlled-mlops-nightly` at `16:30 IST` Mon–Fri (after the `15:45 IST` EOD refresh)
- `timescaledb` (PostgreSQL) & `redis` — durable storage + Celery broker/result backend

Before deploying the updated schema, run Alembic migrations:
```bash
alembic upgrade head
```

Manual operational triggers (authenticated):
- `POST /api/v1/monitoring/mlops/label` — run mature labeling on demand
- `POST /api/v1/monitoring/mlops/universe/run` — run universe-wide labeling + pooled evaluation
- `POST /api/v1/monitoring/mlops/rollback` — roll back an active symbol or `__POOLED__` model

## Monitoring

`GET /api/v1/monitoring/mlops` and the Monitoring & Ops UI surface:
- Last prediction, training, labeling, and universe cycle timestamps
- Coverage: symbols covered, total/pending/mature/unavailable/IDEA-WAIT predictions
- Active symbol and pooled model versions + rollback controls
- Drift (`PSI` & performance drift)
- Stratified performance by horizon, sector, regime, and symbol (net of costs)
- Shadow candidate promotion/rejection reasons
- Separate paper-trade execution summary
- Recent pipeline errors (visible, never silently swallowed)
