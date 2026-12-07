"""Sliding-window API rate limiter middleware with Redis backing and in-memory fallback."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Tuple

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings
from app.db.redis_client import get_ready_redis_client, mark_redis_unavailable

HEAVY_PATH_FRAGMENTS = (
    "/ml/train",
    "/mlops/run",
    "/performance/optimize",
    "/performance/validate",
    "/screener/scan",
    "/market/refresh",
    "/monitoring/scan-now",
)


class SlidingWindowLimiterMiddleware(BaseHTTPMiddleware):
    """Enforce per-IP rate limits without stalling when Redis is unavailable."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next) -> Response:
        settings = get_settings()
        if not settings.RATE_LIMIT_ENABLED:
            return await call_next(request)

        path = request.url.path
        if path in {"/", "/docs", "/openapi.json"} or path.endswith("/health"):
            return await call_next(request)

        client_host = request.client.host if request.client else "unknown"
        is_heavy = any(frag in path for frag in HEAVY_PATH_FRAGMENTS)
        limit = settings.RATE_LIMIT_HEAVY_PER_MINUTE if is_heavy else settings.RATE_LIMIT_PER_MINUTE
        bucket_key = f"{client_host}:{'heavy' if is_heavy else 'std'}"

        allowed, remaining, retry_after = await self._check_limit(bucket_key, limit, window_sec=60)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded. Slow down requests and retry shortly.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, remaining))
        return response

    async def _check_limit(self, key: str, limit: int, window_sec: int) -> Tuple[bool, int, int]:
        now = time.time()
        # Try Redis sliding bucket quickly; skip immediately when Redis is in cooldown
        client = await get_ready_redis_client()
        if client is not None:
            try:
                redis_key = f"bitstockz:rl:{key}:{int(now // window_sec)}"
                count = await client.incr(redis_key)
                if count == 1:
                    await client.expire(redis_key, window_sec + 5)
                if count > limit:
                    return False, 0, max(1, int(window_sec - (now % window_sec)))
                return True, limit - int(count), 0
            except Exception:
                mark_redis_unavailable()
        with self._lock:
            dq = self._buckets[key]
            cutoff = now - window_sec
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry = max(1, int(window_sec - (now - dq[0])))
                return False, 0, retry
            dq.append(now)
            return True, limit - len(dq), 0
