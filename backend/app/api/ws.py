"""WebSocket endpoint streaming real-time quotes, refresh completions & instant signal alerts."""

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import get_settings
from app.core.error_metrics import record_swallowed_error
from app.core.logging import get_logger
from app.core.security import ALLOWED_TIMEFRAMES, SYMBOL_PATTERN, verify_ws_credentials
from app.db.redis_client import get_ready_redis_client
from app.engines.alerts.notifier import SIGNAL_CHANNEL
from app.engines.data_ingestion.indian_stock_data import get_shared_data_engine

router = APIRouter(tags=["WebSocket"])
logger = get_logger(__name__)
_CONNECTED_CLIENTS: Set[WebSocket] = set()


async def broadcast_ws_event(payload: Dict[str, Any]) -> None:
    """Broadcast real-time monitoring alerts, scan results or refresh completion to live UI tabs."""
    if not _CONNECTED_CLIENTS:
        return
    text = json.dumps(payload)
    dead: Set[WebSocket] = set()
    for ws in list(_CONNECTED_CLIENTS):
        try:
            await ws.send_text(text)
        except Exception:
            dead.add(ws)
    for ws in dead:
        _CONNECTED_CLIENTS.discard(ws)


@router.websocket("/ws/market")
async def market_stream(websocket: WebSocket) -> None:
    """Stream live market session telemetry, quote updates, alerts & scan completions."""
    settings = get_settings()
    if not verify_ws_credentials(websocket):
        await websocket.close(code=1008, reason="Unauthorized or forbidden origin")
        return
    if len(_CONNECTED_CLIENTS) >= settings.WS_MAX_CONNECTIONS:
        await websocket.close(code=1013, reason="WebSocket connection capacity reached")
        return

    raw_sym = (websocket.query_params.get("symbol") or "RELIANCE").strip().upper()
    raw_exch = (websocket.query_params.get("exchange") or "NSE").strip().upper()
    raw_tf = (websocket.query_params.get("timeframe") or "1d").strip().lower()
    symbol = raw_sym if SYMBOL_PATTERN.match(raw_sym) else "RELIANCE"
    exchange = raw_exch if raw_exch in ("NSE", "BSE") else "NSE"
    timeframe = raw_tf if raw_tf in ALLOWED_TIMEFRAMES else "1d"

    await websocket.accept()
    _CONNECTED_CLIENTS.add(websocket)
    data_engine = get_shared_data_engine()

    pubsub = None
    pubsub_task: Optional[asyncio.Task] = None
    stop_pubsub = asyncio.Event()

    redis_client = await get_ready_redis_client()
    if redis_client is not None:
        try:
            pubsub = redis_client.pubsub()
            await pubsub.subscribe(SIGNAL_CHANNEL)

            async def _forward_pubsub() -> None:
                if pubsub is None:  # explicit check: asserts are stripped under python -O
                    return
                while not stop_pubsub.is_set():
                    try:
                        msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.5)
                        if msg and msg.get("data"):
                            await websocket.send_text(str(msg["data"]))
                        else:
                            await asyncio.sleep(0.15)
                    except asyncio.CancelledError:
                        break
                    except Exception:
                        await asyncio.sleep(0.5)

            pubsub_task = asyncio.create_task(_forward_pubsub())
        except Exception as exc:
            logger.debug("ws_redis_pubsub_unavailable", error=str(exc))
            pubsub = None

    try:
        while True:
            rep = await asyncio.to_thread(
                data_engine.fetch_ohlcv,
                symbol,
                timeframe,
                exchange,
                "1mo" if timeframe in ("1d", "1wk") else "5d",
                2,
            )
            if rep.passed and len(rep.cleaned_df) >= 1:
                latest = rep.cleaned_df.iloc[-1]
                prev_close = float(rep.cleaned_df["close"].iloc[-2]) if len(rep.cleaned_df) >= 2 else float(latest["close"])
                last_close = float(latest["close"])
                chg_pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
                rep_meta = getattr(rep, "fetch_meta", None) or {}
                payload = {
                    "event": "QUOTE_PULSE",
                    "symbol": symbol,
                    "exchange": exchange,
                    "timeframe": timeframe,
                    "last_price": round(last_close, 2),
                    "change_pct": round(chg_pct, 2),
                    "volume": int(latest["volume"]),
                    "market_status": data_engine.get_market_session_status(),
                    "data_source": rep_meta.get("provider_name") or rep.source_provider or "unknown",
                    "freshness_status": rep_meta.get("freshness_status") or rep.freshness_status or "DELAYED",
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
                await websocket.send_text(json.dumps(payload))

            await asyncio.sleep(15)
    except WebSocketDisconnect:
        logger.info("ws_client_disconnected", symbol=symbol)
    except Exception as exc:
        logger.warning("ws_stream_error", symbol=symbol, error=str(exc))
    finally:
        stop_pubsub.set()
        if pubsub_task is not None:
            pubsub_task.cancel()
        _CONNECTED_CLIENTS.discard(websocket)
        if pubsub is not None:
            try:
                await pubsub.unsubscribe(SIGNAL_CHANNEL)
            except Exception as exc:
                count = record_swallowed_error("ws.pubsub_unsubscribe", exc)
                logger.warning(
                    "ws_pubsub_unsubscribe_failed",
                    symbol=symbol,
                    error=str(exc),
                    error_type=type(exc).__name__,
                    swallowed_count=count,
                )
