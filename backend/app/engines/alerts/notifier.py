"""Multi-Channel Alert Notification Engine: In-App, Telegram, Email, Web Push & Redis Pub/Sub."""

import asyncio
import json
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.core.logging import get_logger
from app.core.security import (
    mask_url_host_only,
    sanitize_external_error,
    validate_smtp_host,
    validate_webhook_url,
)
from app.db.redis_client import get_ready_redis_client, mark_redis_unavailable
from app.schemas.signal import SignalAction, SignalOut
from app.services.state_store import get_state_store

logger = get_logger(__name__)
SIGNAL_CHANNEL = "bitstockz:alerts:signals"
DEFAULT_ALERTS_STATE_PATH = Path(__file__).resolve().parents[3] / "data" / "alerts_state.json"


class AlertNotificationEngine:
    """Manages alert preferences, in-app ledger, Telegram, SMTP Email, Web Push & Redis broadcast."""

    def __init__(
        self,
        min_confidence: float = 65.0,
        state_path: Optional[Path] = None,
    ) -> None:
        self.min_confidence = min_confidence
        self.state_path = state_path or DEFAULT_ALERTS_STATE_PATH
        self._store = get_state_store("alerts_state", self.state_path)

    def _default_state(self) -> Dict[str, Any]:
        return {
            "preferences": {
                "in_app_enabled": True,
                "telegram_enabled": False,
                "telegram_bot_token": "",
                "telegram_chat_id": "",
                "email_enabled": False,
                "email_to": "",
                "smtp_host": "",
                "smtp_port": 587,
                "smtp_user": "",
                "smtp_password": "",
                "web_push_enabled": True,
                "web_push_webhook_url": "",
                "min_confidence": self.min_confidence,
                "enabled_event_types": [
                    "NEW_BULLISH_SETUP",
                    "NEW_BEARISH_SETUP",
                    "BREAKOUT",
                    "LIQUIDITY_SWEEP",
                    "ORDER_BLOCK_RETEST",
                    "FVG_RETEST",
                    "VWAP_RECLAIM",
                    "STOP_LOSS_HIT",
                    "TARGET_ACHIEVED",
                    "SIGNAL_INVALIDATION",
                    "REGIME_CHANGE",
                    "UNUSUAL_VOLATILITY",
                    "GATE_CLEARED",
                ],
            },
            "alerts": [],
        }

    def _load(self) -> Dict[str, Any]:
        data = self._store.read()
        if not isinstance(data, dict):
            return self._default_state()
        base = self._default_state()
        prefs = {**base["preferences"], **data.get("preferences", {})}
        return {"preferences": prefs, "alerts": list(data.get("alerts", []))}

    def _save(self, state: Dict[str, Any]) -> None:
        # Keep most recent 150 alerts using thread-safe atomic swap
        state["alerts"] = state.get("alerts", [])[:150]
        self._store.write(state)

    def get_preferences(self, mask_secrets: bool = True) -> Dict[str, Any]:
        prefs = dict(self._load()["preferences"])
        if mask_secrets:
            if prefs.get("telegram_bot_token"):
                prefs["telegram_bot_token"] = "***configured***"
            if prefs.get("smtp_password"):
                prefs["smtp_password"] = "***configured***"
            if prefs.get("web_push_webhook_url"):
                prefs["web_push_webhook_url"] = mask_url_host_only(str(prefs["web_push_webhook_url"]))
        return prefs

    def update_preferences(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        state = self._load()
        prefs = state["preferences"]
        if "web_push_webhook_url" in patch and patch["web_push_webhook_url"] is not None:
            raw_hook = str(patch["web_push_webhook_url"]).strip()
            if raw_hook and "***" not in raw_hook:
                patch = dict(patch)
                patch["web_push_webhook_url"] = validate_webhook_url(raw_hook)
            elif "***" in raw_hook:
                patch = {k: v for k, v in patch.items() if k != "web_push_webhook_url"}
        if "smtp_host" in patch and patch["smtp_host"] is not None:
            patch = dict(patch)
            patch["smtp_host"] = validate_smtp_host(str(patch["smtp_host"]))
        for k, v in patch.items():
            if k in prefs and v != "***configured***":
                prefs[k] = v
        self._save(state)
        return self.get_preferences(mask_secrets=True)

    def list_alerts(self, limit: int = 50, unacknowledged_only: bool = False) -> List[Dict[str, Any]]:
        alerts = self._load().get("alerts", [])
        if unacknowledged_only:
            alerts = [a for a in alerts if not a.get("acknowledged")]
        return alerts[:limit]

    def acknowledge_alert(self, alert_id: str) -> bool:
        state = self._load()
        found = False
        for a in state["alerts"]:
            if a.get("alert_id") == alert_id:
                a["acknowledged"] = True
                found = True
        if found:
            self._save(state)
        return found

    def record_in_app_event(self, event: Dict[str, Any]) -> bool:
        """Record a local alert event without network delivery."""
        state = self._load()
        enabled_types = set(state["preferences"].get("enabled_event_types", []))
        if not state["preferences"].get("in_app_enabled", True):
            return False
        if enabled_types and event.get("event_type") not in enabled_types:
            return False
        if any(a.get("alert_id") == event.get("alert_id") for a in state["alerts"]):
            return False
        state["alerts"].insert(0, event)
        self._save(state)
        return True

    def should_notify(self, signal: SignalOut) -> bool:
        return (
            signal.action != SignalAction.WAIT
            and not signal.is_duplicate
            and signal.risk_plan.approved
            and signal.confidence_score >= self.min_confidence
        )

    @staticmethod
    def _send_email_sync(prefs: Dict[str, Any], subject: str, body: str) -> str:
        host = str(prefs.get("smtp_host", "")).strip()
        user = str(prefs.get("smtp_user", "")).strip()
        pwd = str(prefs.get("smtp_password", "")).strip()
        to_addr = str(prefs.get("email_to", "")).strip()
        port = int(prefs.get("smtp_port", 587) or 587)
        if not (host and to_addr):
            return "UNCONFIGURED"

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = user or "alerts@bitstockz.local"
        msg["To"] = to_addr
        msg.set_content(body)
        with smtplib.SMTP(host, port, timeout=10) as srv:
            srv.starttls()
            if user and pwd:
                srv.login(user, pwd)
            srv.send_message(msg)
        return "SENT"

    async def dispatch_event(self, event: Dict[str, Any]) -> Dict[str, str]:
        """Deliver alert event across enabled In-App, Telegram, Email & Web Push channels."""
        state = self._load()
        prefs = state["preferences"]
        enabled_types = set(prefs.get("enabled_event_types", []))
        if enabled_types and event.get("event_type") not in enabled_types:
            return {"status": "FILTERED_BY_PREFERENCE"}

        delivery: Dict[str, str] = {}
        title = str(event.get("title", "bitStockz Alert"))
        msg_text = str(event.get("message", ""))

        # 1. In-App Alert Ledger
        if prefs.get("in_app_enabled", True):
            state["alerts"].insert(0, event)
            self._save(state)
            delivery["in_app"] = "RECORDED"
        else:
            delivery["in_app"] = "DISABLED"

        # 2. Telegram Notification
        if prefs.get("telegram_enabled"):
            token = str(prefs.get("telegram_bot_token", "")).strip()
            chat_id = str(prefs.get("telegram_chat_id", "")).strip()
            if not (token and chat_id):
                delivery["telegram"] = "UNCONFIGURED"
            else:
                try:
                    async with httpx.AsyncClient(timeout=8.0) as client:
                        resp = await client.post(
                            f"https://api.telegram.org/bot{token}/sendMessage",
                            json={"chat_id": chat_id, "text": f"[{event.get('severity')}] {title}\n{msg_text}"},
                        )
                        delivery["telegram"] = "SENT" if resp.status_code == 200 else f"HTTP_{resp.status_code}"
                except Exception as exc:
                    delivery["telegram"] = f"ERROR: {sanitize_external_error(exc)}"
        else:
            delivery["telegram"] = "DISABLED"

        # 3. Email Notification
        if prefs.get("email_enabled"):
            try:
                validate_smtp_host(str(prefs.get("smtp_host", "")))
                delivery["email"] = await asyncio.to_thread(
                    self._send_email_sync, prefs, f"[bitStockz] {title}", msg_text
                )
            except Exception as exc:
                delivery["email"] = f"ERROR: {sanitize_external_error(exc)}"
        else:
            delivery["email"] = "DISABLED"

        # 4. Web Push Notification (Webhook + Browser WebSocket event)
        if prefs.get("web_push_enabled", True):
            webhook = str(prefs.get("web_push_webhook_url", "")).strip()
            if webhook:
                try:
                    safe_hook = validate_webhook_url(webhook)
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        resp = await client.post(safe_hook, json=event)
                        delivery["web_push"] = "SENT" if resp.status_code < 300 else f"HTTP_{resp.status_code}"
                except Exception as exc:
                    delivery["web_push"] = f"ERROR: {sanitize_external_error(exc)}"
            else:
                delivery["web_push"] = "BROWSER_WS_READY"
        else:
            delivery["web_push"] = "DISABLED"

        return delivery

    async def publish_signal_alert(self, signal: SignalOut) -> bool:
        """Publish qualified BUY/SELL alerts to Redis Pub/Sub & enabled alert channels."""
        if not self.should_notify(signal):
            return False

        payload: Dict[str, Any] = {
            "event": "TRADING_SIGNAL_ALERT",
            "symbol": signal.symbol,
            "exchange": signal.exchange,
            "horizon": signal.horizon.value,
            "action": signal.action.value,
            "confidence_score": signal.confidence_score,
            "entry_price": signal.risk_plan.entry_price,
            "stop_loss": signal.risk_plan.stop_loss,
            "target_1": signal.risk_plan.target_1,
            "regime": signal.regime,
            "generated_at": signal.generated_at.isoformat(),
        }
        client = await get_ready_redis_client()
        if client is None:
            return False
        try:
            await client.publish(SIGNAL_CHANNEL, json.dumps(payload))
            return True
        except Exception as exc:
            mark_redis_unavailable()
            logger.debug("redis_alert_skip", error=str(exc))
            return False


_SHARED_ALERT_ENGINE: Optional[AlertNotificationEngine] = None


def get_shared_alert_engine() -> AlertNotificationEngine:
    global _SHARED_ALERT_ENGINE
    if _SHARED_ALERT_ENGINE is None:
        _SHARED_ALERT_ENGINE = AlertNotificationEngine()
    return _SHARED_ALERT_ENGINE
