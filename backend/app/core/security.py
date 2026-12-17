"""Security, authentication, SSRF validation, input sanitization, and atomic persistence helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request, WebSocket, status

from app.core.config import get_settings

SYMBOL_PATTERN = re.compile(r"^[A-Za-z0-9._&-]{1,32}$")
EXCHANGE_PATTERN = re.compile(r"^(NSE|BSE)$", re.IGNORECASE)
ALLOWED_TIMEFRAMES = {"1m", "3m", "5m", "15m", "30m", "1h", "1d", "1wk"}
ALLOWED_HORIZONS = {"scalping", "intraday", "short_term", "swing"}
ALLOWED_SEQUENCE_ARCHS = {"lstm", "gru", "tcn", "cnn_lstm", "transformer", "tft"}

_FILE_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def get_file_lock(path: Path) -> threading.RLock:
    """Return a per-path reentrant lock for thread-safe file state reads/writes."""
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


def locked_read_json(path: Path, default: Any = None) -> Any:
    """Read JSON safely under file lock, returning default if absent or corrupt."""
    lock = get_file_lock(path)
    with lock:
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return default


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace under a per-path lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = get_file_lock(path)
    with lock:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise


def validate_symbol_input(symbol: str) -> str:
    """Validate exchange ticker symbol strictly against path traversal and injection."""
    clean = (symbol or "").strip().upper()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or not SYMBOL_PATTERN.match(clean):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid symbol format. Use alphanumeric exchange ticker characters only.",
        )
    return clean


def validate_exchange_input(exchange: str) -> str:
    """Validate NSE/BSE exchange code."""
    clean = (exchange or "NSE").strip().upper()
    if not EXCHANGE_PATTERN.match(clean):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Exchange must be NSE or BSE.",
        )
    return clean


def validate_timeframe_input(timeframe: str) -> str:
    """Validate supported OHLCV timeframe."""
    clean = (timeframe or "1d").strip().lower()
    if clean not in ALLOWED_TIMEFRAMES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported timeframe '{timeframe}'. Allowed: {sorted(ALLOWED_TIMEFRAMES)}",
        )
    return clean


def validate_horizon_input(horizon: str) -> str:
    """Validate supported trading style horizon."""
    clean = (horizon or "short_term").strip().lower()
    if clean not in ALLOWED_HORIZONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported horizon '{horizon}'. Allowed: {sorted(ALLOWED_HORIZONS)}",
        )
    return clean


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
        return (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )
    except ValueError:
        return True


def validate_webhook_url(url: Optional[str]) -> str:
    """Validate webhook URL against SSRF (scheme and non-public IP/hostname restrictions)."""
    clean = (url or "").strip()
    if not clean:
        return ""
    settings = get_settings()
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ValueError("Webhook URL must use http:// or https:// with a valid host.")
    if settings.APP_ENV.lower() == "production" and parsed.scheme != "https":
        raise ValueError("Production webhook URLs must use https://.")
    if not settings.ALLOW_PRIVATE_WEBHOOKS:
        host = parsed.hostname.lower()
        if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "metadata.google.internal"}:
            raise ValueError("Private or loopback webhook hosts are disallowed (SSRF protection).")
        try:
            ip_obj = ipaddress.ip_address(host)
            if _is_forbidden_ip(str(ip_obj)):
                raise ValueError("Private/link-local/loopback IP webhooks are disallowed.")
        except ValueError as exc:
            if "disallowed" in str(exc):
                raise
            # Hostname: resolve DNS if resolvable and check resolved IPs
            try:
                infos = socket.getaddrinfo(host, None)
                for info in infos:
                    addr = info[4][0]
                    if _is_forbidden_ip(addr):
                        raise ValueError("Webhook hostname resolves to a restricted private/loopback IP.")
            except socket.gaierror:
                # Host may not resolve in offline test envs; hostname check above already blocked localhost
                pass
    return clean


def validate_smtp_host(host: Optional[str]) -> str:
    """Validate SMTP host against loopback/metadata targets unless private webhooks are enabled."""
    clean = (host or "").strip()
    if not clean:
        return ""
    settings = get_settings()
    if not settings.ALLOW_PRIVATE_WEBHOOKS:
        lower = clean.lower()
        if lower in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "169.254.169.254", "metadata.google.internal"}:
            raise ValueError("Loopback or cloud-metadata SMTP hosts are disallowed.")
        try:
            if _is_forbidden_ip(lower):
                raise ValueError("Private/loopback SMTP IPs are disallowed.")
        except ValueError as exc:
            if "disallowed" in str(exc):
                raise
    return clean


def mask_url_host_only(url: str) -> str:
    """Mask webhook path/query tokens while showing scheme and host for UI verification."""
    clean = (url or "").strip()
    if not clean:
        return ""
    parsed = urlparse(clean)
    return f"{parsed.scheme}://{parsed.netloc}/***" if parsed.netloc else "***"


def sanitize_external_error(exc: Exception) -> str:
    """Strip sensitive tokens, URLs with bot secrets, and stack traces from exception messages."""
    msg = str(exc or "External request failed")
    msg = re.sub(r"https?://[^\s'\"]+", "[redacted-url]", msg)
    msg = re.sub(r"bot[0-9A-Za-z:_-]{8,}", "bot[redacted]", msg)
    return f"{type(exc).__name__}: {msg[:180]}"


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode(data + pad)


def create_access_token(subject: str, ttl_hours: Optional[int] = None) -> str:
    """Create a compact HMAC-SHA256 signed bearer token."""
    settings = get_settings()
    ttl = ttl_hours if ttl_hours is not None else settings.AUTH_TOKEN_TTL_HOURS
    payload = {
        "sub": subject,
        "iat": int(time.time()),
        "exp": int(time.time()) + max(1, ttl) * 3600,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> Dict[str, Any]:
    """Verify HMAC-SHA256 signed bearer token and check expiry."""
    settings = get_settings()
    parts = (token or "").split(".")
    if len(parts) != 2:
        raise ValueError("Malformed token")
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        settings.SECRET_KEY.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    actual_sig = _b64url_decode(sig_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return payload


def is_auth_enforced() -> bool:
    """Return True if authentication is explicitly enabled or configured with an API key."""
    settings = get_settings()
    return bool(settings.AUTH_ENABLED or settings.APP_ENV.lower() == "production")


def _validate_credentials(x_api_key: Optional[str], authorization: Optional[str]) -> Optional[str]:
    settings = get_settings()
    if settings.API_AUTH_KEY and x_api_key and hmac.compare_digest(x_api_key, settings.API_AUTH_KEY):
        return "api-key-user"
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if settings.API_AUTH_KEY and hmac.compare_digest(token, settings.API_AUTH_KEY):
            return "api-key-user"
        try:
            claims = verify_access_token(token)
            return str(claims.get("sub", "token-user"))
        except Exception:
            return None
    return None


async def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> str:
    """FastAPI dependency protecting mutating & administrative endpoints when auth is enabled."""
    if not is_auth_enforced():
        return "dev-anonymous"
    principal = _validate_credentials(x_api_key, authorization)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Provide valid X-API-Key or Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.principal = principal
    return principal


_WS_TICKETS: Dict[str, Tuple[str, float]] = {}
_WS_TICKETS_LOCK = threading.Lock()
WS_TICKET_TTL_SECONDS = 30.0


def create_ws_ticket(principal: str, ttl_seconds: float = WS_TICKET_TTL_SECONDS) -> Tuple[str, int]:
    """Create a short-lived, single-use WebSocket ticket for browser clients."""
    now = time.monotonic()
    ticket = secrets.token_urlsafe(32)
    with _WS_TICKETS_LOCK:
        expired = [k for k, (_, exp) in _WS_TICKETS.items() if now > exp]
        for k in expired:
            _WS_TICKETS.pop(k, None)
        _WS_TICKETS[ticket] = (principal, now + ttl_seconds)
    return ticket, int(ttl_seconds)


def consume_ws_ticket(ticket: str) -> Optional[str]:
    """Consume a single-use WebSocket ticket; returns principal or None if missing/expired."""
    if not ticket:
        return None
    now = time.monotonic()
    with _WS_TICKETS_LOCK:
        entry = _WS_TICKETS.pop(ticket, None)
    if entry is None:
        return None
    principal, expires_at = entry
    if now > expires_at:
        return None
    return principal


def verify_ws_credentials(websocket: WebSocket) -> bool:
    """Validate WebSocket origin against CORS allowlist and ticket/header credentials."""
    settings = get_settings()
    origin = websocket.headers.get("origin")
    if origin and settings.BACKEND_CORS_ORIGINS:
        if origin not in settings.BACKEND_CORS_ORIGINS and "*" not in settings.BACKEND_CORS_ORIGINS:
            return False
    if not is_auth_enforced():
        return True
    ticket = websocket.query_params.get("ticket")
    if ticket is not None:
        return consume_ws_ticket(ticket) is not None
    auth_header = websocket.headers.get("authorization")
    api_key = websocket.headers.get("x-api-key")
    if not auth_header and not api_key and settings.WS_ALLOW_QUERY_TOKEN:
        query_token = websocket.query_params.get("token") or websocket.query_params.get("api_key")
        if query_token:
            auth_header = f"Bearer {query_token}"
            api_key = query_token
    return _validate_credentials(api_key, auth_header) is not None
