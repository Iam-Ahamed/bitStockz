# bitStockz — AI-Powered Indian Stock Market Intelligence & Trading Signals Platform

Institutional-grade quantitative research and explainable trading signal platform for **NSE & BSE equities**, supporting **Scalping**, **Intraday**, **Short-Term (2–7 days targeting 2–3% risk-adjusted setups)**, and **Swing Trading (1–8 weeks)**.

> **Capital Protection & Data Integrity Principle:** bitStockz never hardcodes predictions, prices, or probabilities, never scrapes unofficial NSE HTML endpoints, and never permits invalid or stale market data to generate a fresh directional signal.

---

## Architecture Overview

- **Frontend (`frontend/`)**: Next.js 15, TypeScript, Tailwind CSS v4, TradingView Lightweight Charts v5, WebSocket live stream, Data Freshness & India Intelligence panels.
- **Backend (`backend/`)**: Python, FastAPI, Pydantic v2, SQLAlchemy 2 (async + sync), Alembic, Celery + Redis, Structlog.
- **Database & Cache**: PostgreSQL 16/18 (+ TimescaleDB hypertable support when installed) and Redis.

### Stage 2 Indian Market Data Infrastructure (`backend/app/engines/data_ingestion/`)

1. **Indian Stock Universe & Dynamic Instrument Master (`universe.py`)**:
   - Tracks NSE & BSE equities and indices: `NIFTY 50`, `NIFTY Next 50`, `NIFTY 100`, `NIFTY 200`, `NIFTY 500`, `NIFTY Midcap 150`, `NIFTY Smallcap 250`, `Bank NIFTY`, `NIFTY IT`, `NIFTY Auto`, `NIFTY Pharma`, `NIFTY Financial Services`, `NIFTY FMCG`, `NIFTY Metal`, `India VIX`, and `BSE SENSEX`.
   - Parses Kite Connect CSV and Angel One `OpenAPIScripMaster.json` dumps into `instruments` (`kite_token`, `upstox_instrument_key`, `angel_token`, `dhan_security_id`, `tick_size`, `lot_size`, `index_memberships`, `surveillance_tier`, `fno_ban_active`).

2. **Provider-Independent Adapter Architecture (`providers/`)**:
   - **Zerodha Kite Connect v3 (`kite_connect.py`)**: Native `1m` (60d), `3m`/`5m` (100d), `15m`/`30m` (200d), `1h` (400d), `1d` (2000d); `1wk` resampled from `1d`; 3 req/s rate limiter; 5-level depth.
   - **Upstox API v3 (`upstox.py`)**: Native dynamic `{unit}/{interval}` across `1m..1wk`; 50 req/s cap; 30-level WebSocket depth descriptor.
   - **Angel One SmartAPI (`angel_smartapi.py`)**: Native `ONE_MINUTE` (30d / 8000 bars) through `ONE_DAY`; `1wk` resampled from `1d`; 3 req/s rate limiter.
   - **Dhan HQ API v2 (`dhan.py`)**: Native `1m`, `5m`, `15m`, `1h`, `1d` (90-day intraday chunks up to 5 years); `3m`, `30m`, `1wk` resampled locally; 20/200-level WebSocket depth & OI support.
   - **Official UDiFF EOD Bhavcopy & MTO Delivery Parser (`bhavcopy_udiff.py`)**: Parses SEBI-harmonized CM-UDiFF Common Bhavcopy CSV/ZIP and NSE MTO delivery files without scraping.
   - **Yahoo Finance Fallback (`yfinance_fallback.py`)**: Explicitly tagged `DELAYED` (intraday) or `HISTORICAL_EOD` (daily/weekly) — never misrepresented as `LIVE`.

3. **IST-Anchored Multi-Timeframe Resampler (`resampler.py`)**:
   - Maintains `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `1d`, and `1wk`.
   - Anchors intraday aggregation strictly to `09:15 IST` market open (`Asia/Kolkata`).

4. **Data Quality Engine & Exchange Calendar (`validator.py`, `nse_calendar.py`)**:
   - Missing candle gap detection, duplicate bar prevention, OHLC envelope validation, abnormal volume spike (>12x median) detection, corporate-action split/bonus backward adjustment, official 2025–2026 NSE holiday calendar, and session-aware stale-data blocking (`allow_signal_generation=False`).

5. **India-Specific Intelligence & Incremental Refresh (`india_datasets.py`, `refresh_service.py`)**:
   - `POST /api/v1/market/refresh`: Checks `ingestion_watermarks`, fetches only delta bars since last watermark, resamples higher timeframes, upserts PostgreSQL, invalidates Redis cache keys, recalculates affected signals, and returns explicit provenance (`last_successful_update`, `data_source`, `freshness_status`, `failed_provider_warnings`).
   - `GET /api/v1/market/providers`: Returns verified capabilities and configuration state of all adapters.

---

## Local Setup & Startup

### 1. Configure Environment Variables

```powershell
Copy-Item .env.example .env
# Add PostgreSQL, Redis, and optional Kite/Upstox/Angel/Dhan API tokens
```

### 2. Backend Setup & Migrations

```powershell
cd d:\bitStockz\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\alembic.exe upgrade head
```

### 3. Start Backend API & Celery Workers

```powershell
# Terminal 1: FastAPI REST & WebSocket server
cd d:\bitStockz\backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Celery Worker + Beat (scheduled 5m incremental refresh & scans)
.\.venv\Scripts\celery.exe -A app.workers.celery_app.celery_app worker --beat --loglevel=info
```

### 4. Frontend Setup & Startup

```powershell
cd d:\bitStockz\frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) for the Quantitative Trading Terminal and [http://localhost:8000/docs](http://localhost:8000/docs) for OpenAPI documentation.

### 5. Running Automated Tests

```powershell
cd d:\bitStockz\backend
.\.venv\Scripts\pytest.exe -v
```
