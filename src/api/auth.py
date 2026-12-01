"""Authentication, roles and rate limiting for the ContractLens API.

Configuration (environment):
- CONTRACTLENS_API_KEYS   comma-separated "key:role" pairs, role = viewer | admin.
                          e.g. "k1-xxxx:admin,k2-yyyy:viewer"
- CONTRACTLENS_API_KEY    legacy single key; treated as an admin key.
- CONTRACTLENS_ANON_ROLE  role given to requests without a key when NO keys are
                          configured (local development only). Default: viewer.
- CONTRACTLENS_ENV        "production" refuses to start without API keys.
- CONTRACTLENS_RATE_LIMIT requests per minute per client (default 120).

Viewers can read and query; admins can also upload, delete and clear contracts.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
BEARER_AUTH = HTTPBearer(auto_error=False)

ROLE_RANK = {"viewer": 1, "admin": 2}


@dataclass(frozen=True)
class Principal:
    client_id: str  # stable, non-secret identifier (key fingerprint or client IP)
    role: str
    authenticated: bool


def _configured_keys() -> Dict[str, str]:
    keys: Dict[str, str] = {}
    for item in os.environ.get("CONTRACTLENS_API_KEYS", "").split(","):
        item = item.strip()
        if not item:
            continue
        key, _, role = item.partition(":")
        role = (role or "viewer").strip().lower()
        if key.strip() and role in ROLE_RANK:
            keys[key.strip()] = role
    legacy = os.environ.get("CONTRACTLENS_API_KEY", "").strip()
    if legacy:
        keys[legacy] = "admin"
    return keys


def auth_is_configured() -> bool:
    return bool(_configured_keys())


def check_production_auth() -> None:
    """Fail fast if the service would run unauthenticated in production."""
    if os.environ.get("CONTRACTLENS_ENV", "").lower() == "production" and not auth_is_configured():
        raise RuntimeError("CONTRACTLENS_ENV=production requires CONTRACTLENS_API_KEYS to be set.")


def _fingerprint(key: str) -> str:
    return "key_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class RateLimiter:
    """Sliding-window limiter per client id (thread-safe)."""

    def __init__(self, requests_per_minute: int = 120):
        self.rpm = requests_per_minute
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def is_allowed(self, client_id: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(client_id, deque())
            while q and q[0] <= now - 60.0:
                q.popleft()
            if len(q) >= self.rpm:
                return False
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle clients
                for cid in [c for c, dq in self._hits.items() if not dq]:
                    del self._hits[cid]
            return True


rate_limiter = RateLimiter(requests_per_minute=int(os.environ.get("CONTRACTLENS_RATE_LIMIT", "120")))


def authenticate(
    request: Request,
    api_key: Optional[str] = Security(API_KEY_HEADER),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(BEARER_AUTH),
) -> Principal:
    keys = _configured_keys()
    token = api_key or (bearer.credentials if bearer else None)
    if keys:
        if token:
            for known, role in keys.items():
                if hmac.compare_digest(token.encode("utf-8"), known.encode("utf-8")):
                    return Principal(_fingerprint(known), role, True)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    anon_role = os.environ.get("CONTRACTLENS_ANON_ROLE", "viewer").strip().lower()
    client_ip = request.client.host if request.client else "unknown"
    return Principal(f"ip_{client_ip}", anon_role if anon_role in ROLE_RANK else "viewer", False)


def require_role(min_role: str):
    """FastAPI dependency: authenticate, enforce role and per-client rate limit."""

    def _dep(request: Request,
             api_key: Optional[str] = Security(API_KEY_HEADER),
             bearer: Optional[HTTPAuthorizationCredentials] = Security(BEARER_AUTH)) -> Principal:
        principal = authenticate(request, api_key, bearer)
        if ROLE_RANK.get(principal.role, 0) < ROLE_RANK[min_role]:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"This action requires the '{min_role}' role.")
        if not rate_limiter.is_allowed(principal.client_id):
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Rate limit exceeded.")
        request.state.principal = principal
        return principal

    return _dep


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Defense-in-depth HTTP security headers."""

    async def dispatch(self, request: Request, call_next):
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Cache-Control"] = response.headers.get("Cache-Control", "no-store")
        return response
