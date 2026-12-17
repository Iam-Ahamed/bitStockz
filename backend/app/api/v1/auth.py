"""Authentication & API Access Status Endpoints."""

import hmac
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.security import create_access_token, create_ws_ticket, is_auth_enforced, require_auth

router = APIRouter(prefix="/auth", tags=["Authentication"])


class TokenIssueRequest(BaseModel):
    api_key: str = Field("", max_length=256)
    username: str = Field("", max_length=64)
    password: str = Field("", max_length=256)


@router.get("/status")
async def auth_status() -> dict:
    """Report whether bearer/API-key enforcement is active for this deployment."""
    settings = get_settings()
    return {
        "auth_enabled": is_auth_enforced(),
        "environment": settings.APP_ENV,
        "token_ttl_hours": settings.AUTH_TOKEN_TTL_HOURS,
    }


@router.post("/token")
async def issue_access_token(req: TokenIssueRequest, request: Request) -> dict:
    """Exchange configured API_AUTH_KEY or admin credentials for a signed Bearer token."""
    settings = get_settings()
    api_ok = bool(settings.API_AUTH_KEY and req.api_key and hmac.compare_digest(req.api_key, settings.API_AUTH_KEY))
    user_ok = bool(
        settings.ADMIN_PASSWORD
        and req.username
        and req.password
        and hmac.compare_digest(req.username, settings.ADMIN_USERNAME)
        and hmac.compare_digest(req.password, settings.ADMIN_PASSWORD)
    )
    if not (api_ok or user_ok):
        client_host = request.client.host if request.client else ""
        is_localhost = client_host in {"127.0.0.1", "::1", "localhost"}
        if not is_auth_enforced() and settings.APP_ENV.lower() == "development" and is_localhost:
            # Allow issuing a scoped local dev session token only in local development
            token = create_access_token("dev-local-user")
            return {"access_token": token, "token_type": "bearer", "expires_in_hours": settings.AUTH_TOKEN_TTL_HOURS}
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key or administrator credentials.",
        )

    subject = req.username or "api-client"
    token = create_access_token(subject)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_hours": settings.AUTH_TOKEN_TTL_HOURS,
    }


@router.post("/ws-ticket")
async def issue_ws_ticket(principal: str = Depends(require_auth)) -> dict:
    """Issue a short-lived, single-use WebSocket connection ticket."""
    ticket, expires_in = create_ws_ticket(principal)
    return {
        "ticket": ticket,
        "expires_in_seconds": expires_in,
    }
