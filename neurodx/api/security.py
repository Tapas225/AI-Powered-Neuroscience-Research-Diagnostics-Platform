"""Authentication, roles, rate limiting and audit trail for the API.

Authentication (first match wins, configured via env):
  NEURODX_JWT_ISSUER (+ NEURODX_JWT_AUDIENCE)   OIDC / Amazon Cognito bearer tokens,
        verified against the issuer's JWKS (RS256). Roles come from the
        `cognito:groups` (or `roles`) claim: viewer < clinician < admin.
  NEURODX_API_KEY_SECRET                         API key stored in AWS Secrets Manager
  NEURODX_API_KEY                                API key in the environment (dev)
  none of these                                  open (local development only)

An API key grants NEURODX_API_KEY_ROLE (default "clinician").
Roles: viewer = read; clinician = analyse + feedback; admin = everything incl. audit log.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

audit_log = logging.getLogger("neurodx.audit")
ROLE_RANK = {"viewer": 0, "clinician": 1, "admin": 2}


@dataclass
class Identity:
    subject: str                       # stable id (JWT sub, hashed key, or "anonymous")
    name: str = ""
    role: str = "viewer"
    method: str = "none"               # jwt | api_key | none
    claims: Dict = field(default_factory=dict)

    def can(self, role: str) -> bool:
        return ROLE_RANK.get(self.role, -1) >= ROLE_RANK[role]


class AuthError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


# ---- API keys ----------------------------------------------------------------
_secret_cache: Dict[str, tuple] = {}


def _api_key() -> str:
    secret_id = os.environ.get("NEURODX_API_KEY_SECRET", "")
    if secret_id:
        cached = _secret_cache.get(secret_id)
        if cached and time.time() - cached[1] < 300:            # 5 min cache; supports rotation
            return cached[0]
        import boto3
        val = boto3.client("secretsmanager").get_secret_value(SecretId=secret_id)["SecretString"]
        try:
            val = json.loads(val).get("api_key", val)
        except (ValueError, AttributeError):
            pass
        _secret_cache[secret_id] = (val, time.time())
        return val
    return os.environ.get("NEURODX_API_KEY", "")


# ---- JWT (Cognito / OIDC) ----------------------------------------------------
_jwks_clients: Dict[str, object] = {}


def _verify_jwt(token: str) -> Identity:
    import jwt

    issuer = os.environ["NEURODX_JWT_ISSUER"].rstrip("/")
    audience = os.environ.get("NEURODX_JWT_AUDIENCE") or None
    client = _jwks_clients.get(issuer)
    if client is None:
        client = _jwks_clients[issuer] = jwt.PyJWKClient(f"{issuer}/.well-known/jwks.json")
    try:
        key = client.get_signing_key_from_jwt(token).key
        unverified = jwt.decode(token, options={"verify_signature": False})
        verify_aud = bool(audience) and "aud" in unverified      # Cognito ID tokens have aud
        claims = jwt.decode(token, key, algorithms=["RS256"], issuer=issuer,
                            audience=audience if verify_aud else None,
                            options={"require": ["exp", "iss", "sub"], "verify_aud": verify_aud})
    except jwt.PyJWTError as exc:
        raise AuthError(401, f"invalid token: {exc}") from exc
    # Cognito access tokens carry client_id instead of aud
    if audience and "aud" not in claims and claims.get("client_id") != audience:
        raise AuthError(401, "token was issued for another client")
    groups = claims.get("cognito:groups") or claims.get("roles") or []
    role = max((g for g in groups if g in ROLE_RANK), key=ROLE_RANK.get, default="viewer")
    return Identity(subject=claims["sub"], role=role, method="jwt", claims=claims,
                    name=claims.get("email") or claims.get("username") or claims.get("cognito:username", ""))


def authenticate(headers: Dict[str, str]) -> Identity:
    """headers: lower-case header dict. Raises AuthError."""
    if os.environ.get("NEURODX_JWT_ISSUER"):
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return _verify_jwt(auth[7:].strip())
        if not (os.environ.get("NEURODX_API_KEY") or os.environ.get("NEURODX_API_KEY_SECRET")):
            raise AuthError(401, "missing bearer token")
    key = _api_key()
    if key:
        given = headers.get("x-api-key", "")
        if not given or not hmac.compare_digest(given.encode(), key.encode()):
            raise AuthError(401, "missing or invalid X-API-Key")
        digest = hashlib.sha256(given.encode()).hexdigest()[:12]
        return Identity(subject=f"key:{digest}", role=os.environ.get("NEURODX_API_KEY_ROLE", "clinician"),
                        method="api_key", name=f"api-key {digest}")
    if os.environ.get("NEURODX_JWT_ISSUER"):
        raise AuthError(401, "missing bearer token")
    return Identity(subject="anonymous", role="admin", method="none", name="local user")


# ---- rate limiting -----------------------------------------------------------
class RateLimiter:
    """Sliding-window limiter per identity, in-process (put API Gateway / WAF
    throttling in front for a fleet-wide limit)."""

    def __init__(self, spec: str = ""):
        self.limit, self.window = self.parse(spec)
        self.hits: Dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    @staticmethod
    def parse(spec: str):
        if not spec:
            return 0, 60.0
        n, _, per = spec.partition("/")
        return int(n), {"second": 1.0, "minute": 60.0, "hour": 3600.0}[per.strip() or "minute"]

    def allow(self, key: str) -> Optional[float]:
        """None if allowed, else seconds until the next request is allowed."""
        if not self.limit:
            return None
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return round(self.window - (now - q[0]), 1)
            q.append(now)
        return None


# ---- audit trail ---------------------------------------------------------------
class AuditLog:
    """Append-only record of who did what. Always logged as structured JSON
    (`neurodx.audit` logger -> CloudWatch); also written to a local JSONL file."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.lock = threading.Lock()

    def record(self, identity: Identity, action: str, resource: str = "", outcome: str = "ok",
               request_id: str = "", ip: str = "", **details) -> Dict:
        entry = {"ts": time.time(), "actor": identity.subject, "actor_name": identity.name,
                 "role": identity.role, "auth": identity.method, "action": action,
                 "resource": resource, "outcome": outcome, "request_id": request_id, "ip": ip,
                 **{k: v for k, v in details.items() if v is not None}}
        audit_log.info("audit", extra={"audit": entry})
        if self.path:
            with self.lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as fh:
                    fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def tail(self, limit: int = 200) -> List[Dict]:
        if not self.path or not self.path.exists():
            return []
        lines = self.path.read_text().splitlines()[-limit:]
        return [json.loads(x) for x in lines if x.strip()]
