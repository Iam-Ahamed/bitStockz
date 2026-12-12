# Phase 3 — Autonomous Quant Strategy Research Lab

Controlled research pipeline for Bitstockz: **hypothesis → bounded experiment → out-of-sample
validation → comparison → paper replay → human-approved promotion**. This is a research surface,
not an execution system. It never mutates live trading configuration, never places orders, and
never promotes a champion automatically.

## Safety contract

- Numerical results come **only** from deterministic Python (pandas/numpy/scikit-learn + the
  existing causal backtesting engine). The LLM is an analyst that narrates pre-computed metrics; it
  may not invent or estimate numbers. When disabled/unreachable it falls back to a deterministic
  narrator.
- `auto_trading_enabled` remains `False`. Research code has no order path and does not touch the
  production signal pipeline, risk gate or `SignalArbiter`.
- Experiment records are immutable: configuration, dataset fingerprint, cost assumptions, splits,
  metrics and decisions are written once and never overwritten.
- A champion is only set by an explicit approval call after **both** the predefined out-of-sample
  gate and the paper-observation thresholds pass.
- Champion replacement is versioned with an append-only history and supports rollback.

## Module map

| Concern | Path |
|---|---|
| Hypothesis catalog + deterministic signal builders | `backend/app/engines/research/catalog.py` |
| Reproducible dataset loading + SHA-256 fingerprint | `backend/app/engines/research/data.py` |
| Metric aggregation, acceptance, promotion gate, paper summary | `backend/app/engines/research/metrics.py` |
| Train/OOS/paper runner + bounded search + ablation | `backend/app/engines/research/runner.py` |
| Analyst adapter (local/free LLM, analyst-only) | `backend/app/engines/research/analyst.py` |
| Champion/challenger state machine + paper ledger | `backend/app/engines/research/governance.py` |
| Service/persistence/reporting | `backend/app/services/research_service.py` |
| API router | `backend/app/api/v1/research.py` |
| Immutable experiment ORM table | `backend/app/models/research.py` + migration `20261210_0006` |
| Scheduled cycle | `backend/app/workers/tasks.py` (`scheduled_research_cycle`) + `scan_schedule.py` |
| Dashboard | `frontend/src/components/terminal/ResearchLabView.tsx` |

## How an experiment runs

1. **Dataset** — offline NSE bhavcopy archive; each experiment stores symbol list, date range, bars
   per symbol and a SHA-256 fingerprint over the actual OHLCV bytes.
2. **Chronological split** per symbol — train → out-of-sample → paper replay. When history is short
   the OOS and paper slices are protected to a minimum length (never overlapping the train slice).
3. **Bounded search** — only the catalog's parameter grid, capped by `RESEARCH_MAX_PARAM_COMBOS`,
   and **only on the train slice**. Selection uses a risk-adjusted objective, not win rate.
4. **Out-of-sample validation** — the selected configuration is run once on the OOS slice; the
   predefined gate checks minimum trades, expectancy, profit factor, max drawdown and regime
   stability. In-sample numbers are never consulted.
5. **Feature ablation** — bounded one-at-a-time toggle flips on the train slice to quantify each
   feature's contribution.
6. **Paper replay** — the untouched final slice is executed through the same causal engine to
   measure feasibility, target-before-stop rate, cost drag and backtest-vs-paper divergence. It is
   labelled `PAPER_REPLAY`, never "live".
7. **Decision** — `CHALLENGER` if every OOS rule passes, else `REJECTED`. Promotion is a separate,
   explicit, audited human action.

## Strategy search surface

Price action, SMC/ICT, momentum, trend, breakout, mean reversion, volume/volatility, MTF
alignment, ML ranking (causal logistic gate fit on train only) and hybrids. Each is a fixed,
bounded hypothesis in `catalog.py`; there is no unbounded combinatorial mining.

## Governance states

`EXPERIMENTAL → CHALLENGER → CHAMPION` (approved) or `→ REJECTED`, with `ARCHIVED`/rollback history.
State is stored in the shared state store (`research_governance` domain: JSON in dev, Postgres
`signal_state` in production). Promotion readiness requires:

- `promotion_check.eligible == True` (all predefined OOS rules), **and**
- paper trades ≥ `RESEARCH_PAPER_MIN_TRADES` with `sufficient_observations`, **and**
- paper max drawdown within `RESEARCH_PAPER_MAX_DRAWDOWN_PCT`.

Rollback restores a previously approved champion snapshot.

## Scheduling & compute budgets

Celery beat entry `research-lab-nightly` (17:15 IST, Mon–Fri) runs `scheduled_research_cycle` after
EOD refresh + MLOps. The cycle is bounded by:

- `RESEARCH_MAX_EXPERIMENTS_PER_CYCLE`, `RESEARCH_MAX_PARAM_COMBOS`,
  `RESEARCH_MAX_SYMBOLS_PER_EXPERIMENT`, `RESEARCH_MAX_DATASET_BARS`.
- Per-hypothesis failure recovery: one failure is recorded and the cycle continues.
- The task never crashes the beat worker and never promotes anything.

## API (`/api/v1/research`)

`GET /overview`, `/hypotheses`, `/experiments`, `/experiments/{id}`, `/champion`, `/leaderboard`,
`/paper-monitor`, `/model-health`, `/reports`; `POST /experiments`, `/experiments/{id}/promote`,
`/experiments/{id}/reject`, `/champion/rollback`, `/cycle/run`. Mutating endpoints require auth.

## Reproducible experiment (this run)

Reproduce with:

```powershell
cd backend
.\.venv\Scripts\python.exe scripts/run_research_experiment.py
```

Outputs: `docs/research_lab_report.md`, `docs/research_lab_results.json`. Code version
`phase3-research-lab/1.0.0`; deterministic seeds; dataset fingerprint stored per experiment.

Dataset: 174,052 EOD bars, 144 trading days (2026-05-12 → 2026-12-07). Because history is short,
each symbol splits 64 / 40 / 40 bars (train / OOS / paper).

| Hypothesis | Best params (train-chosen) | In-sample | Out-of-sample | Paper replay | Verdict |
|---|---|---|---|---|---|
| `momentum_ema_rsi` | `rsi_low=45, rsi_high=65, require_macd=True` | 94 trades, exp +0.43%, PF 1.72 | **7 trades, exp −2.11%, PF 0.19** | 42 trades, exp −0.01%, PF 0.96, target-first 76%, sufficient=yes | **REJECTED** |
| `breakout_donchian_volume` | `lookback=30, rel_vol_min=1.2` | 51 trades, exp +0.02%, PF 0.92 | **4 trades, exp −1.83%, PF 0.21** | 17 trades, exp −2.39%, PF 0.23, sufficient=no | **REJECTED** |

Both hypotheses looked acceptable or marginal in-sample and then failed out-of-sample — exactly the
in-sample overfitting failure mode the lab is designed to catch. The negative OOS expectancy, low
OOS profit factor and insufficient OOS trade counts (7 and 4, below the required 20) block promotion.

**Champion: none. The live trading configuration is retained unchanged.** This is the honest
outcome; no profitability, edge or optimisation guarantee is claimed.

## Running with Docker

The compose stack (`docker compose up -d --build`) runs TimescaleDB, Redis, the API, a Celery
worker, Celery beat and the Next.js frontend. The API container applies Alembic migrations
(`20261210_0006` included) on start.

Two things matter for the Research Lab:

1. **The dataset is not baked into the image.** `backend/.dockerignore` excludes `data/` and
   `*.sqlite`, so `docker-compose.yml` mounts `./backend/data:/app/data` into the backend, worker
   and beat containers. The host must contain `backend/data/nse_bhavcopy.sqlite` (this repo does).
   Without the mount every experiment fails with “Dataset has no usable symbols”.
2. **Research state is file-backed by default** (`STATE_STORE_BACKEND=json`): experiments, cycles,
   governance/champion and the paper ledger are written to `/app/data/*.json`, i.e. the same host
   mount. They survive `docker compose down` and rebuilds. To move state into Postgres instead, set
   `STATE_STORE_BACKEND=postgres` and keep the dataset mount.

Open `http://localhost:3000` → **Research Lab**. Useful checks:

```powershell
docker compose ps
docker compose exec backend alembic current          # expect 20261210_0006 (head)
docker compose exec backend python -c "from app.services.research_service import get_shared_research_service as g; print(g().overview()['counts'])"
Invoke-RestMethod http://localhost:8000/api/v1/research/model-health
```

Run the reproducible demo inside the container (writes to a writable in-container docs dir, then
copy the artifacts back to the host):

```powershell
docker compose exec -e RESEARCH_DOCS_DIR=/app/docs backend python scripts/run_research_experiment.py
docker compose cp backend:/app/docs/research_lab_results.json ./docs/
docker compose cp backend:/app/docs/research_lab_report.md ./docs/
```

Notes:

- First build is heavy (CPU PyTorch), but subsequent builds are cached.
- On Docker Desktop for Windows the bind mount is read-write and works as-is. On Linux, the
  container runs as uid 1000 (`bitstockz`); make sure `backend/data` is writable by that uid or
  override `user:` for the three Python services.
- If you enable `AUTH_ENABLED=true`, mutating Research Lab actions need credentials. The frontend
  reads `NEXT_PUBLIC_API_KEY` at **build** time; add it as a build arg/env for the frontend service
  and rebuild.
- Research still never places orders or promotes a champion automatically inside Docker; promotion
  remains an explicit, authenticated approval action.

### Limitations

- Only ~144 trading days exist, so walk-forward depth and OOS trade counts are small; the lab reports
  insufficient samples rather than padding them.
- `PAPER_REPLAY` is a held-out forward-slice simulation through the causal engine, not live forward
  trading. Live paper accumulation over more sessions is required before any real promotion.
- The catalog is intentionally small; it is a controlled search surface, not a claim of exhaustive
  alpha discovery.
