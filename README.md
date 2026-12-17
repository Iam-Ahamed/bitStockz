# bitStockz — Indian Equity Research & Quantitative Signal Platform

Quantitative research and explainable signal platform for **NSE & BSE equities**, supporting **Scalping**, **Intraday**, **Short-Term (2–7 days)**, and **Swing (1–8 weeks)** horizons.

> **Research Preview Notice:** bitStockz is a research platform with **no validated edge**. It is **not** investment advice, and `auto_trading_enabled` is hard-locked to `False`.

---

## Architecture Overview

- **Frontend (`frontend/`)**: Next.js, TypeScript, Tailwind CSS, TradingView Lightweight Charts, WebSocket stream.
- **Backend (`backend/`)**: Python, FastAPI, Pydantic v2, SQLAlchemy 2 (async + sync), Alembic, Celery + Redis, Structlog.
- **Database & Cache**: PostgreSQL / TimescaleDB (`timescaledb` in Compose) and Redis.

---

## Quickstart with Docker Compose (macOS / Linux / Windows)

```bash
cp .env.example .env
# Edit .env with your PostgreSQL, Redis, and auth secrets (see Auth & Secrets below)
docker compose up -d --build
```

Services started:
- **Frontend**: `http://localhost:3000`
- **Backend API & OpenAPI docs**: `http://localhost:8000` (`http://localhost:8000/docs`)
- **Celery Worker & Beat**: background data refresh and scheduled scans (using `STATE_STORE_BACKEND=postgres` and `ARBITER_STATE_BACKEND=postgres`).

---

## Cross-Platform Local Setup (macOS / Linux / Windows)

### 1. Environment & Auth Secrets

Copy [`.env.example`](.env.example) to `.env`:

- **macOS / Linux**: `cp .env.example .env`
- **Windows (PowerShell)**: `Copy-Item .env.example .env`

When running with `APP_ENV=production`, startup validation enforces:
- `DEBUG=false`
- `AUTH_ENABLED=true`
- `SECRET_KEY` (non-default, `>= 24` chars, e.g. `openssl rand -hex 32`)
- `API_AUTH_KEY` (non-default, `>= 24` chars)
- `ADMIN_PASSWORD` (non-default, `>= 12` chars)
- `WS_ALLOW_QUERY_TOKEN=false` (default; browser WebSocket clients exchange credentials via `POST /api/v1/auth/ws-ticket` for a short-lived single-use `?ticket=`, while non-browser clients can pass `Authorization: Bearer <token>` or `X-API-Key` headers)

> **Security Note (`NEXT_PUBLIC_API_KEY`):** Any `NEXT_PUBLIC_*` variable is compiled into the Next.js client JavaScript bundle and is visible to every browser user. Never place a privileged `API_AUTH_KEY` or admin secret in `NEXT_PUBLIC_API_KEY` in production. If multi-user or privileged browser access is required in production, use a login flow backed by Next.js server-side / BFF `HttpOnly; Secure; SameSite=Lax` session cookies (exchanging user credentials at `/api/v1/auth/token` server-side and minting per-connection `/api/v1/auth/ws-ticket` tickets) rather than shipping static API keys to the browser.

In `APP_ENV=development` with `AUTH_ENABLED=false`, `/api/v1/auth/token` only issues a local dev token to `localhost` (`127.0.0.1` / `::1`).

### 2. Backend Setup & Database Migrations

**macOS / Linux**:
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
```

**Windows (PowerShell)**:
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
```

### 3. Start Backend API & Celery Workers

```bash
# Terminal 1: FastAPI REST & WebSocket server
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Celery Worker + Beat
cd backend
celery -A app.workers.celery_app.celery_app worker --beat --loglevel=info
```

### 4. Frontend Setup & Startup

```bash
cd frontend
npm install
npm run dev
```

---

## Running Tests

- **Backend**:
  ```bash
  cd backend && pytest -q
  ```
- **Frontend typecheck**:
  ```bash
  cd frontend && npx tsc --noEmit
  ```

---

## MLOps Overview

Model training, walk-forward validation, calibration, drift detection, and promotion gates are documented in [`docs/CONTINUOUS_LEARNING.md`](docs/CONTINUOUS_LEARNING.md). Model bundles are tagged with `FEATURE_SCHEMA_VERSION` so stale feature vectors are rejected at inference.

---

## Research Lab Workflow

1. Run controlled experiments on historical bars using `backend/scripts/run_research_experiment.py` (chronological train → out-of-sample → paper replay split; parameter search is capped on the train slice only).
2. Inspect candidate rejections, trade counts, and paper-replay health in [`docs/research_lab_report.md`](docs/research_lab_report.md) and the Research Lab UI tab.
3. No automatic promotion is enabled; all champions must clear out-of-sample and paper-replay gates.

---

## Evidence Status

- **Edge validation**: See [`docs/edge_validation_report.md`](docs/edge_validation_report.md) — Phase-2 replay confirmed exact reproducibility between the diagnostic simulator and `BacktestingEngine` (176 delivered trades, engine expectancy `−0.050 %`).
- **Research lab**: See [`docs/research_lab_report.md`](docs/research_lab_report.md) — no champion promoted; live configuration unchanged.
- **Exit experiments**: See [`docs/exit_experiment_report.md`](docs/exit_experiment_report.md) — the pre-C2 "positive in all three periods" claim was **withdrawn** after the C2 out-of-fold coverage fix (`docs/c2_out_of_fold_coverage.md`).
