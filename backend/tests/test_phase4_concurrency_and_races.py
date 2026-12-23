"""Regression tests for Phase 4: concurrency, distributed locks, rate limiter, caches, and worker DB pools."""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from app.core.concurrency import heavy_job_slot, reset_heavy_job_limits
from app.core.config import get_settings
from app.core.rate_limit import SlidingWindowLimiterMiddleware
from app.engines.data_ingestion.indian_stock_data import IndianStockDataEngine
from app.engines.data_ingestion.providers.base import FreshnessStatus, ProviderFetchResult
from app.engines.ml.predictor import MLPredictionEngine
from app.schemas.signal import HorizonType, SignalAction, SignalOut
from app.services.decision_ledger import SignalDecisionLedgerService
from app.services.state_store import LockTimeout, distributed_lock


@pytest.mark.asyncio
async def test_heavy_job_slot_queue_depth_and_zero_depth(monkeypatch):
    reset_heavy_job_limits()
    monkeypatch.setenv("HEAVY_JOB_PER_USER_CONCURRENCY", "1")
    monkeypatch.setenv("HEAVY_JOB_MAX_QUEUE_DEPTH", "1")
    monkeypatch.setenv("HEAVY_JOB_QUEUE_TIMEOUT_SECONDS", "2.0")
    get_settings.cache_clear()

    entered_1 = asyncio.Event()
    release_1 = asyncio.Event()
    entered_2 = asyncio.Event()

    async def job1():
        async with heavy_job_slot("u1", "scan"):
            entered_1.set()
            await release_1.wait()

    async def job2():
        async with heavy_job_slot("u1", "scan"):
            entered_2.set()

    t1 = asyncio.create_task(job1())
    await entered_1.wait()

    t2 = asyncio.create_task(job2())
    await asyncio.sleep(0.02)

    # 3rd caller must get 429 because 1 is active and 1 is queued (depth=1)
    with pytest.raises(HTTPException) as exc:
        async with heavy_job_slot("u1", "scan"):
            pass
    assert exc.value.status_code == 429

    release_1.set()
    await asyncio.gather(t1, t2)
    assert entered_2.is_set()

    # Depth 0: 1 active allowed, 2nd rejected immediately
    reset_heavy_job_limits()
    monkeypatch.setenv("HEAVY_JOB_MAX_QUEUE_DEPTH", "0")
    get_settings.cache_clear()

    entered_z = asyncio.Event()
    release_z = asyncio.Event()

    async def job_z():
        async with heavy_job_slot("u2", "scan"):
            entered_z.set()
            await release_z.wait()

    tz = asyncio.create_task(job_z())
    await entered_z.wait()
    with pytest.raises(HTTPException) as exc2:
        async with heavy_job_slot("u2", "scan"):
            pass
    assert exc2.value.status_code == 429
    release_z.set()
    await tz


def test_distributed_lock_contention_and_timeout(monkeypatch):
    class _ContendingFakeRedis:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.kv: dict[str, str] = {}

        def set(self, key: str, value: str, nx: bool = False, px: int | None = None) -> bool:
            with self._lock:
                if nx and key in self.kv:
                    return False
                self.kv[key] = value
                return True

        def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
            with self._lock:
                if self.kv.get(key) == token:
                    del self.kv[key]
                    return 1
                return 0

    fake = _ContendingFakeRedis()
    monkeypatch.setattr("app.db.redis_client.get_sync_redis_client", lambda: fake)

    # Simulate another process holding the Redis lock; distributed_lock must retry and raise LockTimeout
    fake.kv["bitstockz:state:lock:test_domain"] = "other-process-token"
    with pytest.raises(LockTimeout):
        with distributed_lock("test_domain", timeout_seconds=0.08):
            pass

    # Simulate the other process releasing the lock mid-backoff; distributed_lock must acquire it
    def _release_soon():
        time.sleep(0.03)
        fake.eval("", 1, "bitstockz:state:lock:test_domain", "other-process-token")

    t = threading.Thread(target=_release_soon)
    t.start()
    with distributed_lock("test_domain", timeout_seconds=0.5):
        assert "bitstockz:state:lock:test_domain" in fake.kv
    t.join(timeout=1.0)
    assert "bitstockz:state:lock:test_domain" not in fake.kv


@pytest.mark.asyncio
async def test_rate_limiter_same_timestamp_burst_and_bucket_eviction(monkeypatch):
    class _FakeZSetPipe:
        def __init__(self, store: dict[str, dict[str, float]]):
            self.store = store
            self.ops = []

        def zremrangebyscore(self, key, min_s, max_s):
            self.ops.append(("zremrangebyscore", key, min_s, max_s))
            return self

        def zadd(self, key, mapping):
            self.ops.append(("zadd", key, mapping))
            return self

        def zcard(self, key):
            self.ops.append(("zcard", key))
            return self

        def expire(self, key, ttl):
            self.ops.append(("expire", key, ttl))
            return self

        async def execute(self):
            res = []
            for op in self.ops:
                if op[0] == "zremrangebyscore":
                    z = self.store.setdefault(op[1], {})
                    for k in [k for k, v in z.items() if op[2] <= v <= op[3]]:
                        del z[k]
                    res.append(0)
                elif op[0] == "zadd":
                    z = self.store.setdefault(op[1], {})
                    z.update(op[2])
                    res.append(len(op[2]))
                elif op[0] == "zcard":
                    res.append(len(self.store.get(op[1], {})))
                elif op[0] == "expire":
                    res.append(True)
            return res

    class _FakeAsyncRedis:
        def __init__(self):
            self.store: dict[str, dict[str, float]] = {}

        def pipeline(self):
            return _FakeZSetPipe(self.store)

        async def zrem(self, key, member):
            self.store.get(key, {}).pop(member, None)
            return 1

        async def zrange(self, key, start, end, withscores=False):
            items = sorted(self.store.get(key, {}).items(), key=lambda kv: kv[1])
            return items[start : end + 1] if end >= 0 else items[start:]

    fake_redis = _FakeAsyncRedis()
    mw = SlidingWindowLimiterMiddleware(app=lambda s, r, se: None)

    monkeypatch.setattr("app.core.rate_limit.get_ready_redis_client", lambda: _async_val(fake_redis))
    monkeypatch.setattr("app.core.rate_limit.time.time", lambda: 1000.0)

    # Same-timestamp burst of 3 with limit=3: all 3 allowed; 4th rejected and zrem'd
    for _ in range(3):
        ok, _, _ = await mw._check_limit("ip1:std", limit=3, window_sec=60)
        assert ok is True
    ok4, _, _ = await mw._check_limit("ip1:std", limit=3, window_sec=60)
    assert ok4 is False
    assert len(fake_redis.store["bitstockz:rl:ip1:std"]) == 3

    # In-memory bucket sweep after window expires
    monkeypatch.setattr("app.core.rate_limit.get_ready_redis_client", lambda: _async_val(None))
    now_box = [2000.0]
    monkeypatch.setattr("app.core.rate_limit.time.time", lambda: now_box[0])
    ok_mem, _, _ = await mw._check_limit("stale_ip:std", limit=5, window_sec=10)
    assert ok_mem is True
    assert "stale_ip:std" in mw._buckets

    now_box[0] = 2020.0
    await mw._check_limit("fresh_ip:std", limit=5, window_sec=10)
    assert "stale_ip:std" not in mw._buckets
    assert "fresh_ip:std" in mw._buckets


async def _async_val(v):
    return v


def test_last_fetch_meta_is_thread_local_and_update_meta_false_preserves_primary(tmp_path):
    idx = pd.bdate_range(end="2026-12-15", periods=40, tz="Asia/Kolkata")
    df = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 100_000},
        index=idx,
    )

    class _Router:
        def fetch_candles(self, inst, timeframe, start_dt, end_dt):
            prov = "primary_prov" if timeframe == "1d" else "diag_prov"
            return ProviderFetchResult(
                success=True,
                provider_name=prov,
                freshness_status=FreshnessStatus.LIVE,
                df=df,
            )

    eng = IndianStockDataEngine(
        router=_Router(),
        bhavcopy_store=SimpleNamespace(latest_synced_trade_date=lambda: None),
    )
    rep1 = eng.fetch_ohlcv("RELIANCE", timeframe="1d", min_bars=20)
    assert rep1.fetch_meta["provider_name"] == "primary_prov"
    assert eng.last_fetch_meta["provider_name"] == "primary_prov"

    # Diagnostic sub-fetch with update_meta=False must NOT overwrite primary last_fetch_meta
    rep2 = eng.fetch_ohlcv("RELIANCE", timeframe="1h", min_bars=20, update_meta=False)
    assert rep2.fetch_meta["provider_name"] == "diag_prov"
    assert eng.last_fetch_meta["provider_name"] == "primary_prov"

    # Another thread has its own thread-local last_fetch_meta
    other_meta = {}

    def _worker():
        other_meta["before"] = eng.last_fetch_meta
        eng.fetch_ohlcv("RELIANCE", timeframe="1h", min_bars=20, update_meta=True)
        other_meta["after"] = eng.last_fetch_meta

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert other_meta["before"] == {}
    assert other_meta["after"]["provider_name"] == "diag_prov"
    assert eng.last_fetch_meta["provider_name"] == "primary_prov"


def test_predictor_cache_is_thread_safe(monkeypatch):
    eng = MLPredictionEngine()
    idx = pd.bdate_range(end="2026-12-15", periods=40, tz="Asia/Kolkata")
    df = pd.DataFrame({"close": np.linspace(100, 110, 40)}, index=idx)

    monkeypatch.setattr(eng.model_manager, "get_active_version", lambda sym, hor: "v1")
    monkeypatch.setattr(
        eng,
        "_predict_next_uncached",
        lambda **kwargs: {"prob": 0.6, "symbol": kwargs.get("symbol")},
    )

    def _task(i: int):
        if i % 10 == 0:
            eng.clear_prediction_cache()
        return eng.predict_next(enriched_df=df, symbol=f"SYM{i % 5}", use_saved_model=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_task, range(60)))
    assert len(results) == 60


def test_record_recent_signal_hydrates_first_and_ledger_load_returns_copy(tmp_path):
    from app.services.signal_service import SignalService

    svc = SignalService()
    # Replace store with isolated temp JsonStateStore seeded with a persisted signal
    from app.services.state_store import JsonStateStore

    svc._recent_store = JsonStateStore(tmp_path / "recent.json")
    svc._recent_signals = []
    svc._recent_hydrated = False

    from datetime import datetime, timezone
    from app.schemas.signal import RiskPlanOut

    sig1 = SignalOut(
        signal_id="SIG-1",
        symbol="TCS",
        exchange="NSE",
        horizon=HorizonType.SHORT_TERM,
        timeframe="1d",
        action=SignalAction.BUY,
        confidence_score=75.0,
        reliability_score=75.0,
        composite_score=75.0,
        raw_ml_probability=0.62,
        calibrated_ml_probability=0.60,
        strategy_name="MOMENTUM",
        decision_tier="HIGH",
        entry_price=4000.0,
        stop_loss=3900.0,
        target_1=4200.0,
        target_2=4300.0,
        risk_reward_ratio=2.0,
        expected_holding_period="2-7 days",
        regime="STRONG_BULLISH_TREND",
        rationale=["test"],
        invalidation_condition="below 3900",
        component_scores={"technical": 0.7},
        shap_drivers={"ret_5": 0.1},
        generated_at=datetime.now(timezone.utc),
        risk_plan=RiskPlanOut(
            entry_price=4000.0,
            stop_loss=3900.0,
            target_1=4200.0,
            target_2=4300.0,
            risk_reward_ratio=2.0,
            risk_per_share_inr=100.0,
            suggested_qty=10,
            capital_at_risk_inr=1000.0,
            capital_at_risk_pct=1.0,
            position_value_inr=40000.0,
            position_size_pct=4.0,
            approved=True,
        ),
    )
    svc._recent_store.write({"signals": [sig1.model_dump(mode="json")]})

    sig2 = sig1.model_copy(update={"signal_id": "SIG-2", "symbol": "INFY"})
    svc._record_recent_signal(sig2)
    ids = [s.signal_id for s in svc.get_recent_signals()]
    assert "SIG-1" in ids and "SIG-2" in ids

    # Ledger _load returns a defensive copy
    ledger = SignalDecisionLedgerService(state_path=tmp_path / "ledger.json")
    d1 = ledger._load()
    d1["entries"].append({"fake": True})
    d2 = ledger._load()
    assert d2["entries"] == []


def test_worker_scheduled_incremental_refresh_disposes_nullpool_engine(monkeypatch):
    from app.workers import tasks

    disposed = {"called": False}

    class _FakeEngine:
        async def dispose(self):
            disposed["called"] = True

    class _FakeSession:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(
        "app.db.session.create_worker_session_factory",
        lambda: (_FakeEngine(), lambda: _FakeSession()),
    )

    class _FakeRefreshSvc:
        async def refresh_incremental(self, db=None, timeframes=None):
            return SimpleNamespace(
                model_dump=lambda mode="json": {
                    "data_source": "bhavcopy",
                    "freshness_status": "HISTORICAL_EOD",
                    "signals_recalculated": 0,
                }
            )

    monkeypatch.setattr("app.workers.tasks.IncrementalRefreshService", _FakeRefreshSvc)
    res = tasks.scheduled_incremental_refresh(timeframes=["1d"])
    assert res["data_source"] == "bhavcopy"
    assert disposed["called"] is True


def test_screener_runner_cache_key_ai_fields_and_empty_component_scores():
    from app.services import signal_screener_runner as runner

    src = inspect.getsource(runner.run_screener_sync)
    for required in (
        "minervini_only",
        "consolidation_only",
        "max_deep_candidates",
        "ai_market_summary=ai_market_summary",
        "ai_top_picks=ai_top_picks",
    ):
        assert required in src

    # Empty component_scores guard
    assert 'if sig.component_scores' in src
