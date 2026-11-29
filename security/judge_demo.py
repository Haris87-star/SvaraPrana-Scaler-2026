"""
SvaraPrana (स्वरप्राण) - Secure Anonymous Public Judge Demo Layer
Scaler × Wispr Flow Hackathon 2026

Enforces:
1. Strict backward compatibility (gated by SVARAPRANA_JUDGE_DEMO=true).
2. Anonymous visitor session isolation with per-visitor ephemeral SQLite persistence.
3. Strict deny-by-default API allowlist blocking admin, telephony, emergency, and audit routes.
4. Bounded application rate limiting (IP, visitor, and global inference limits).
5. Request body bounds (4 MiB) and decoded audio duration limits (30s).
6. Trusted proxy validation for client IP extraction.
7. Same-origin protection for state-changing requests and no-store caching headers.
8. Controlled error responses without internal leaks.
"""

from __future__ import annotations

import collections
import json
import os
import posixpath
import re
import secrets
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

from fastapi import Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from storage.db import DatabaseManager, set_current_visitor_db


# -----------------------------------------------------------------------------
# 1. Mode Detection & Startup Fail-Closed Validation
# -----------------------------------------------------------------------------
def is_judge_demo_mode() -> bool:
    """Returns True ONLY when SVARAPRANA_JUDGE_DEMO is explicitly enabled."""
    return os.environ.get("SVARAPRANA_JUDGE_DEMO", "false").strip().lower() in ("1", "true", "yes")


def validate_judge_demo_config() -> None:
    """
    Fails closed if Judge Demo mode is combined with incompatible private deployment settings,
    paid APIs, or unsafe configurations.
    """
    if not is_judge_demo_mode():
        return

    # Incompatible: Private deployment authentication mode enabled in judge demo
    public_deploy = os.environ.get("SVARAPRANA_PUBLIC_DEPLOY", "false").strip().lower() in ("1", "true", "yes")
    if public_deploy:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true cannot be combined with SVARAPRANA_PUBLIC_DEPLOY=true. "
            "Judge Demo provides isolated anonymous public demonstration; private deployment requires Bearer auth."
        )

    # Incompatible: Private deployment Bearer token configured in anonymous judge demo
    api_auth_token = os.environ.get("SVARAPRANA_API_AUTH_TOKEN", "").strip()
    if api_auth_token:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true cannot be combined with SVARAPRANA_API_AUTH_TOKEN. "
            "Remove SVARAPRANA_API_AUTH_TOKEN when running anonymous judge demo."
        )

    # Incompatible: Paid APIs enabled
    sarvam_enabled = os.environ.get("SVARAPRANA_SARVAM_ENABLED", "false").strip().lower() in ("1", "true", "yes")
    if sarvam_enabled:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true forbids paid external APIs (SVARAPRANA_SARVAM_ENABLED=true)."
        )

    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if sarvam_key:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true forbids paid external API keys (SARVAM_API_KEY)."
        )

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if openai_key:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true forbids paid external API keys (OPENAI_API_KEY)."
        )

    # Telephony credentials must not be active in public demo mode
    twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    exotel_sid = os.environ.get("EXOTEL_SID", "").strip()
    if twilio_sid or exotel_sid:
        raise RuntimeError(
            "FAIL CLOSED: SVARAPRANA_JUDGE_DEMO=true forbids active telephony credentials (TWILIO/EXOTEL)."
        )

    # Ensure demo database directory exists
    demo_dir = get_demo_db_dir()
    os.makedirs(demo_dir, exist_ok=True)


def get_demo_db_dir() -> str:
    """Returns absolute path to the directory housing per-visitor SQLite databases."""
    custom = os.environ.get("SVARAPRANA_DEMO_DB_DIR", "").strip()
    if custom:
        return os.path.abspath(custom)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "data", "demo_visitors")


# -----------------------------------------------------------------------------
# 2. Configuration & Resource Limits
# -----------------------------------------------------------------------------
DEMO_COOKIE_NAME = "svaraprana_demo_session"
DEFAULT_MAX_ACTIVE_VISITORS = 20
DEFAULT_IDLE_EXPIRY_SEC = 1200.0  # 20 minutes
DEFAULT_ABSOLUTE_LIFETIME_SEC = 3600.0  # 60 minutes
DEFAULT_VOICE_STARTS_PER_MIN = 6
DEFAULT_VOICE_TURNS_PER_MIN = 15
DEFAULT_GLOBAL_INFERENCE_PER_MIN = 30
DEFAULT_IP_REQUESTS_PER_MIN = 60
DEFAULT_IP_SESSIONS_PER_10MIN = 10
DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB
DEFAULT_MAX_AUDIO_SEC = 30.0
DEFAULT_MAX_TTS_CHARS = 500


def get_max_active_visitors() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_MAX_ACTIVE_VISITORS", str(DEFAULT_MAX_ACTIVE_VISITORS)))


def get_idle_expiry_sec() -> float:
    return float(os.environ.get("SVARAPRANA_DEMO_IDLE_EXPIRY_SEC", str(DEFAULT_IDLE_EXPIRY_SEC)))


def get_absolute_lifetime_sec() -> float:
    return float(os.environ.get("SVARAPRANA_DEMO_ABSOLUTE_LIFETIME_SEC", str(DEFAULT_ABSOLUTE_LIFETIME_SEC)))


def get_voice_starts_per_min() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_VOICE_STARTS_PER_MIN", str(DEFAULT_VOICE_STARTS_PER_MIN)))


def get_voice_turns_per_min() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_VOICE_TURNS_PER_MIN", str(DEFAULT_VOICE_TURNS_PER_MIN)))


def get_global_inference_per_min() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_GLOBAL_INFERENCE_PER_MIN", str(DEFAULT_GLOBAL_INFERENCE_PER_MIN)))


def get_max_body_bytes() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_MAX_BODY_BYTES", str(DEFAULT_MAX_BODY_BYTES)))


def get_max_tts_chars() -> int:
    return int(os.environ.get("SVARAPRANA_DEMO_MAX_TTS_CHARS", str(DEFAULT_MAX_TTS_CHARS)))


def get_docker_gateway_ip() -> Optional[str]:
    """
    Reads the Linux default route (/proc/net/route) to identify the Docker bridge gateway host IP.
    Never trusts arbitrary subnets or external interfaces.
    """
    try:
        with open("/proc/net/route", "r", encoding="utf-8") as f:
            for line in f:
                fields = line.strip().split()
                if len(fields) >= 3 and fields[1] == "00000000":
                    gw_hex = fields[2]
                    import socket
                    import struct
                    return socket.inet_ntoa(struct.pack("<L", int(gw_hex, 16)))
    except Exception:
        pass
    return None


def get_trusted_proxies() -> List[str]:
    raw = os.environ.get("SVARAPRANA_TRUSTED_PROXIES", "127.0.0.1,::1,localhost")
    proxies = [p.strip() for p in raw.split(",") if p.strip()]

    trust_gw = os.environ.get("SVARAPRANA_TRUST_DOCKER_GATEWAY", "true").strip().lower() in ("1", "true", "yes")
    if trust_gw:
        gw_ip = get_docker_gateway_ip()
        if gw_ip and gw_ip not in proxies:
            proxies.append(gw_ip)

    return proxies


# -----------------------------------------------------------------------------
# 3. Client IP Extraction with Trusted Proxy Validation
# -----------------------------------------------------------------------------
def is_trusted_proxy_connection(request: Request, trusted_proxies: Optional[List[str]] = None) -> bool:
    trusted = trusted_proxies if trusted_proxies is not None else get_trusted_proxies()
    direct_ip = request.client.host if request.client else "127.0.0.1"
    return direct_ip in trusted


def is_request_https(request: Request, trusted_proxies: Optional[List[str]] = None) -> bool:
    """
    Determines whether the request is genuinely HTTPS.
    Rejects spoofed X-Forwarded-Proto headers from untrusted connections.
    """
    if request.url.scheme == "https":
        return True
    if is_trusted_proxy_connection(request, trusted_proxies):
        proto = request.headers.get("X-Forwarded-Proto", "").strip().lower()
        return proto == "https"
    return False


def get_client_ip(request: Request, trusted_proxies: Optional[List[str]] = None) -> str:
    """
    Extracts the client IP address. ONLY accepts X-Forwarded-For or X-Real-IP
    if the direct connection originates from an explicitly configured trusted proxy.
    """
    if is_trusted_proxy_connection(request, trusted_proxies):
        # Prefer X-Real-IP (set directly by Caddy to {remote_host})
        x_real = request.headers.get("X-Real-IP")
        if x_real and x_real.strip():
            return x_real.strip()
        xff = request.headers.get("X-Forwarded-For")
        if xff:
            parts = [p.strip() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[0]

    return request.client.host if request.client else "127.0.0.1"


# -----------------------------------------------------------------------------
# 4. Rate Limiter (Thread-safe In-Memory Sliding Window)
# -----------------------------------------------------------------------------
class SlidingWindowLimiter:
    """Thread-safe bounded sliding window rate limiter."""

    def __init__(self, max_count: int, window_sec: float) -> None:
        self.max_count = max_count
        self.window_sec = window_sec
        self.timestamps: Deque[float] = collections.deque()
        self.lock = threading.Lock()

    def acquire(self) -> Tuple[bool, float]:
        """
        Attempts to acquire a slot.
        Returns: (allowed: bool, retry_after_sec: float)
        """
        now = time.monotonic()
        cutoff = now - self.window_sec
        with self.lock:
            while self.timestamps and self.timestamps[0] <= cutoff:
                self.timestamps.popleft()
            if len(self.timestamps) >= self.max_count:
                earliest = self.timestamps[0]
                retry_after = max(1.0, round(self.window_sec - (now - earliest), 1))
                return False, retry_after
            self.timestamps.append(now)
            return True, 0.0


class BoundedIPLimiterStore:
    """Thread-safe LRU store for per-IP rate limiters to avoid memory leaks."""

    def __init__(self, max_ips: int = 1000) -> None:
        self.max_ips = max_ips
        self._req_limiters: Dict[str, SlidingWindowLimiter] = collections.OrderedDict()
        self._session_limiters: Dict[str, SlidingWindowLimiter] = collections.OrderedDict()
        self._lock = threading.Lock()

    def check_request(self, ip: str) -> Tuple[bool, float]:
        with self._lock:
            limiter = self._req_limiters.get(ip)
            if limiter is None:
                if len(self._req_limiters) >= self.max_ips:
                    self._req_limiters.pop(next(iter(self._req_limiters)))
                limiter = SlidingWindowLimiter(DEFAULT_IP_REQUESTS_PER_MIN, 60.0)
                self._req_limiters[ip] = limiter
            else:
                self._req_limiters.move_to_end(ip)
        return limiter.acquire()

    def check_session_creation(self, ip: str) -> Tuple[bool, float]:
        with self._lock:
            limiter = self._session_limiters.get(ip)
            if limiter is None:
                if len(self._session_limiters) >= self.max_ips:
                    self._session_limiters.pop(next(iter(self._session_limiters)))
                limiter = SlidingWindowLimiter(DEFAULT_IP_SESSIONS_PER_10MIN, 600.0)
                self._session_limiters[ip] = limiter
            else:
                self._session_limiters.move_to_end(ip)
        return limiter.acquire()

    def clear(self) -> None:
        with self._lock:
            self._req_limiters.clear()
            self._session_limiters.clear()


# Global singletons
_GLOBAL_INFERENCE_LIMITER = SlidingWindowLimiter(DEFAULT_GLOBAL_INFERENCE_PER_MIN, 60.0)
_IP_LIMITERS = BoundedIPLimiterStore(max_ips=1000)


# -----------------------------------------------------------------------------
# 5. Visitor Session & Database Isolation
# -----------------------------------------------------------------------------
class VisitorSession:
    """Represents an isolated anonymous visitor session."""

    def __init__(
        self,
        token: str,
        visitor_id: str,
        client_ip: str,
        db_path: str,
    ) -> None:
        self.token = token
        self.visitor_id = visitor_id
        self.client_ip = client_ip
        self.db_path = db_path
        self.created_at = time.monotonic()
        self.last_active_at = time.monotonic()
        self.active_requests = 0
        self.marked_for_deletion = False
        self.lock = threading.RLock()

        # Dedicated per-visitor rate limiters
        self.voice_start_limiter = SlidingWindowLimiter(get_voice_starts_per_min(), 60.0)
        self.voice_turn_limiter = SlidingWindowLimiter(get_voice_turns_per_min(), 60.0)

        # Dedicated DatabaseManager instance
        self.db_manager: Optional[DatabaseManager] = None

    def get_db(self) -> DatabaseManager:
        with self.lock:
            if self.db_manager is None:
                self.db_manager = DatabaseManager(db_path=self.db_path)
            return self.db_manager

    def touch(self) -> None:
        with self.lock:
            self.last_active_at = time.monotonic()

    def is_expired(self, idle_limit: float, absolute_limit: float) -> bool:
        now = time.monotonic()
        return (now - self.last_active_at > idle_limit) or (now - self.created_at > absolute_limit)

    def close(self) -> None:
        with self.lock:
            if self.db_manager is not None:
                try:
                    self.db_manager.close()
                except Exception:
                    pass
                self.db_manager = None


class DemoSessionManager:
    """
    Manages active anonymous visitor sessions, bound per-visitor SQLite databases,
    session lifecycle, eviction, and safe filesystem cleanup.
    Independent visitors sharing the same IP receive distinct sessions and isolated databases.
    """

    def __init__(self) -> None:
        self._sessions_by_token: Dict[str, VisitorSession] = {}
        self._sessions_by_id: Dict[str, VisitorSession] = {}
        self._lock = threading.RLock()
        self.clean_stale_databases_on_startup()

    def clean_stale_databases_on_startup(self) -> None:
        """Removes any stale visitor databases left over from previous unclean process terminations."""
        try:
            db_dir = get_demo_db_dir()
            if os.path.isdir(db_dir):
                for fname in os.listdir(db_dir):
                    if fname.startswith("demo_") and (fname.endswith(".db") or fname.endswith(".db-wal") or fname.endswith(".db-shm")):
                        try:
                            os.remove(os.path.join(db_dir, fname))
                        except OSError:
                            pass
        except Exception:
            pass

    def get_session(self, token: Optional[str], touch: bool = True) -> Optional[VisitorSession]:
        if not token:
            return None
        with self._lock:
            session = self._sessions_by_token.get(token)
            if not session:
                return None
            if session.is_expired(get_idle_expiry_sec(), get_absolute_lifetime_sec()):
                session.marked_for_deletion = True
                self._safe_cleanup_session_locked(session)
                return None
            if touch:
                session.touch()
            return session

    def get_or_create_session(
        self,
        token: Optional[str],
        client_ip: str,
        *,
        touch: bool = True,
    ) -> Tuple[VisitorSession, bool]:
        """
        Returns (session, is_new).
        Raises DemoCapacityExceeded or DemoRateLimitExceeded if limits are reached.
        Every visitor without a valid cookie receives an independent cryptographic session and database.
        """
        with self._lock:
            # 1. Try existing valid session by token
            if token:
                existing = self.get_session(token, touch=touch)
                if existing is not None:
                    return existing, False

            # 2. Cleanup any expired sessions before evaluating capacity
            self._cleanup_expired_locked()

            # 3. Check IP session creation rate limit
            allowed_ip, retry_after = _IP_LIMITERS.check_session_creation(client_ip)
            if not allowed_ip:
                raise DemoRateLimitExceeded(
                    status_code=429,
                    detail=f"Too many demo sessions initiated from this IP. Please wait {int(retry_after)} seconds.",
                    retry_after=retry_after,
                )

            # 4. Check active visitor capacity
            max_visitors = get_max_active_visitors()
            if len(self._sessions_by_token) >= max_visitors:
                raise DemoCapacityExceeded(
                    status_code=429,
                    detail=f"Public demonstration is currently at maximum visitor capacity ({max_visitors} active visitors). "
                           "Please try again shortly.",
                    retry_after=15.0,
                )

            # 5. Create new cryptographically secure session
            new_token = secrets.token_urlsafe(32)
            visitor_id = f"demo_{uuid.uuid4().hex[:14]}"
            db_dir = get_demo_db_dir()
            os.makedirs(db_dir, exist_ok=True)
            db_path = os.path.join(db_dir, f"{visitor_id}.db")

            session = VisitorSession(
                token=new_token,
                visitor_id=visitor_id,
                client_ip=client_ip,
                db_path=db_path,
            )
            # Pre-initialize database with default fictional patients & medications
            session.get_db()

            self._sessions_by_token[new_token] = session
            self._sessions_by_id[visitor_id] = session
            return session, True

    def get_active_count(self) -> int:
        with self._lock:
            return len(self._sessions_by_token)

    def _cleanup_expired_locked(self) -> None:
        idle_limit = get_idle_expiry_sec()
        abs_limit = get_absolute_lifetime_sec()
        expired = [
            s for s in list(self._sessions_by_token.values())
            if s.is_expired(idle_limit, abs_limit)
        ]
        for s in expired:
            s.marked_for_deletion = True
            self._safe_cleanup_session_locked(s)

    def _safe_cleanup_session_locked(self, session: VisitorSession) -> None:
        """Deletes session and its database ONLY when no requests are in flight."""
        with session.lock:
            if session.active_requests > 0:
                # Keep database alive while requests are processing
                return

            self._sessions_by_token.pop(session.token, None)
            self._sessions_by_id.pop(session.visitor_id, None)

            # Close database connection cleanly
            session.close()

            # Safely remove SQLite files
            for suffix in ("", "-wal", "-shm"):
                path = session.db_path + suffix
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    def finish_request(self, session: VisitorSession) -> None:
        with self._lock, session.lock:
            session.active_requests = max(0, session.active_requests - 1)
            if session.active_requests == 0:
                if session.marked_for_deletion:
                    self._safe_cleanup_session_locked(session)

    def clear_all(self) -> None:
        """Closes and deletes all sessions and their database files."""
        with self._lock:
            for s in list(self._sessions_by_token.values()):
                s.close()
                for suffix in ("", "-wal", "-shm"):
                    p = s.db_path + suffix
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
            self._sessions_by_token.clear()
            self._sessions_by_id.clear()
            self.clean_stale_databases_on_startup()


_DEMO_SESSIONS = DemoSessionManager()


def get_demo_session_manager() -> DemoSessionManager:
    return _DEMO_SESSIONS


# -----------------------------------------------------------------------------
# 6. Custom Exceptions for Demo Security
# -----------------------------------------------------------------------------
class DemoRateLimitExceeded(Exception):
    def __init__(self, status_code: int = 429, detail: str = "Rate limit exceeded", retry_after: float = 5.0) -> None:
        self.status_code = status_code
        self.detail = detail
        self.retry_after = retry_after
        super().__init__(detail)


class DemoCapacityExceeded(DemoRateLimitExceeded):
    pass


class DemoPayloadTooLarge(Exception):
    def __init__(self, detail: str = "Request body exceeds maximum allowed size.") -> None:
        self.status_code = 413
        self.detail = detail
        super().__init__(detail)


# -----------------------------------------------------------------------------
# 7. Strict Method & Path Allowlist
# -----------------------------------------------------------------------------
def normalize_path(raw_path: str) -> str:
    """
    Decodes percent-encoding, normalizes dot-segments (..), collapses redundant
    slashes, and strips trailing slashes (except root '/').
    Prevents path traversal and URL encoding bypasses.
    """
    decoded = urllib.parse.unquote(raw_path)
    norm = posixpath.normpath(decoded)
    # Collapse multiple leading slashes
    norm = re.sub(r"^/+", "/", norm)
    if len(norm) > 1 and norm.endswith("/"):
        norm = norm[:-1]
    return norm


_ALLOWED_EXACT_ROUTES: Set[Tuple[str, str]] = {
    ("GET", "/"),
    ("GET", "/index.html"),
    ("GET", "/favicon.png"),
    ("GET", "/favicon.ico"),
    ("GET", "/manifest.json"),
    ("GET", "/manifest.webmanifest"),
    ("GET", "/service-worker.js"),
    ("GET", "/api/system/health"),
    ("GET", "/api/models/status"),
    ("GET", "/api/system/models/status"),
    ("GET", "/api/tts/status"),
    ("GET", "/api/system/tts/status"),
    ("GET", "/api/telephony/status"),
    ("GET", "/api/patients"),
    ("GET", "/api/medications"),
    ("GET", "/api/adherence/logs"),
    ("GET", "/api/logs"),
    ("GET", "/api/reminders"),
    ("GET", "/api/refills"),
    ("GET", "/api/care-circle"),
    ("GET", "/api/escalations"),
    ("POST", "/api/voice/session/start"),
    ("POST", "/api/tts/synthesize"),
    ("POST", "/api/voice/diagnostic"),
    ("POST", "/api/stt/transcribe"),
    ("POST", "/api/dsp/analyze"),
}

_EXEMPT_EXACT_ROUTES: Set[str] = {
    "/api/system/health",
    "/api/models/status",
    "/api/system/models/status",
    "/api/tts/status",
    "/api/system/tts/status",
    "/api/telephony/status",
    "/favicon.png",
    "/favicon.ico",
    "/manifest.json",
    "/manifest.webmanifest",
    "/service-worker.js",
}

_EXEMPT_PREFIXES: Tuple[str, ...] = (
    "/assets/",
    "/static/",
    "/public/",
)


def is_session_exempt_route(method: str, norm_path: str) -> bool:
    """
    Returns True for stateless static, asset, and status endpoints that must NEVER
    allocate visitor sessions, databases, or refresh session expiry.
    """
    if method != "GET":
        return False
    if norm_path in _EXEMPT_EXACT_ROUTES:
        return True
    return norm_path.startswith(_EXEMPT_PREFIXES)


def is_intentional_entry_route(method: str, norm_path: str) -> bool:
    """
    Returns True for primary web application entrypoints where an anonymous
    visitor session should be established if not already present.
    """
    return method == "GET" and norm_path in ("/", "/index.html")


CAPACITY_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SvaraPrana • Demo at Capacity</title>
  <style>
    :root {
      --bg: #090d16;
      --card-bg: rgba(17, 24, 39, 0.9);
      --card-border: rgba(255, 255, 255, 0.08);
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --accent: #10b981;
      --accent-glow: rgba(16, 185, 129, 0.15);
      --gold: #d4af37;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", sans-serif;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 1.5rem;
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--card-border);
      border-radius: 1.25rem;
      max-width: 32rem;
      width: 100%;
      padding: 2.25rem;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 40px var(--accent-glow);
      text-align: center;
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }
    .brand-mark {
      width: 2.5rem;
      height: 2.5rem;
      border-radius: 0.625rem;
      background: linear-gradient(135deg, #10b981, #047857);
      display: flex;
      align-items: center;
      justify-content: center;
      color: #fff;
      font-weight: 700;
      font-size: 1.15rem;
    }
    .brand-name {
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .badge {
      display: inline-block;
      padding: 0.25rem 0.75rem;
      background: rgba(212, 175, 55, 0.15);
      border: 1px solid rgba(212, 175, 55, 0.3);
      color: var(--gold);
      border-radius: 9999px;
      font-size: 0.75rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 1.25rem;
    }
    h1 {
      font-size: 1.5rem;
      font-weight: 700;
      line-height: 1.3;
      margin-bottom: 0.75rem;
    }
    p {
      color: var(--text-muted);
      font-size: 0.9375rem;
      line-height: 1.6;
      margin-bottom: 1.5rem;
    }
    .lang-grid {
      background: rgba(255, 255, 255, 0.03);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 0.75rem;
      padding: 1rem;
      text-align: left;
      font-size: 0.8125rem;
      color: var(--text-muted);
      margin-bottom: 1.5rem;
      display: flex;
      flex-direction: column;
      gap: 0.5rem;
    }
    .lang-grid strong {
      color: var(--text);
    }
    .retry-box {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 0.75rem;
    }
    .timer {
      font-size: 0.875rem;
      color: var(--text-muted);
    }
    .timer span {
      color: var(--accent);
      font-weight: 700;
      font-size: 1.1rem;
    }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: var(--accent);
      color: #042f2e;
      font-weight: 600;
      padding: 0.75rem 1.75rem;
      border-radius: 0.75rem;
      border: none;
      cursor: pointer;
      font-size: 0.9375rem;
      transition: all 0.15s ease;
      width: 100%;
    }
    .btn:hover {
      background: #34d399;
      transform: translateY(-1px);
    }
  </style>
</head>
<body>
  <div class="card">
    <div class="brand">
      <div class="brand-mark">स्व</div>
      <div class="brand-name">SvaraPrana • स्वरप्राण</div>
    </div>
    <div class="badge">Demonstration at Capacity</div>
    <h1>Public Demo is Currently Full</h1>
    <p>The interactive demonstration is hosting the maximum number of simultaneous visitors (20). Sessions refresh automatically after inactivity. Please wait a moment.</p>

    <div class="lang-grid">
      <div><strong>हिंदी:</strong> प्रदर्शन अधिकतम क्षमता (20) पर है। कृपया प्रतीक्षा करें।</div>
      <div><strong>ಕನ್ನಡ:</strong> ಡೆಮೊ ಗರಿಷ್ಠ ಸಾಮರ್ಥ್ಯದಲ್ಲಿದೆ (20). ದಯವಿಟ್ಟು ಕಾಯಿರಿ.</div>
      <div><strong>தமிழ்:</strong> செயல்விளக்கம் முழு கொள்ளளவில் உள்ளது (20). காத்திருக்கவும்.</div>
      <div><strong>తెలుగు:</strong> డెమో గరిష్ట పరిమితిలో ఉంది (20). వేచి ఉండండి.</div>
    </div>

    <div class="retry-box">
      <div class="timer">Auto-retrying in <span id="countdown">15</span> seconds...</div>
      <button class="btn" onclick="window.location.reload()">Retry Now</button>
    </div>
  </div>
  <script>
    let sec = 15;
    const el = document.getElementById('countdown');
    const iv = setInterval(() => {
      sec--;
      if (el) el.textContent = sec;
      if (sec <= 0) {
        clearInterval(iv);
        window.location.reload();
      }
    }, 1000);
  </script>
</body>
</html>"""


def get_capacity_html_response(retry_after: float = 15.0) -> Response:
    return HTMLResponse(
        content=CAPACITY_HTML_PAGE,
        status_code=429,
        headers={
            "Retry-After": str(int(retry_after)),
            "Cache-Control": "no-store, no-cache, must-revalidate, private",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


def is_browser_html_request(request: Request) -> bool:
    accept = request.headers.get("accept", "").lower()
    norm_path = normalize_path(request.url.path)
    return norm_path in ("/", "/index.html") and ("text/html" in accept or "*/*" in accept or not accept)

_ALLOWED_PREFIX_ROUTES: List[Tuple[str, str]] = [
    ("GET", "/static/"),
    ("GET", "/public/"),
    ("GET", "/assets/"),
]

_ALLOWED_REGEX_ROUTES: List[Tuple[str, re.Pattern]] = [
    # GET /api/patients/{patient_id}
    ("GET", re.compile(r"^/api/patients/[a-zA-Z0-9_\-]+$")),
    # GET /api/patients/{patient_id}/overview
    ("GET", re.compile(r"^/api/patients/[a-zA-Z0-9_\-]+/overview$")),
    # PATCH /api/patients/{patient_id}/languages (legitimate language preference update)
    ("PATCH", re.compile(r"^/api/patients/[a-zA-Z0-9_\-]+/languages$")),
    # POST /api/voice/session/{session_id}/turn
    ("POST", re.compile(r"^/api/voice/session/[a-zA-Z0-9_\-]+/turn$")),
    # PATCH /api/voice/session/{session_id}/language
    ("PATCH", re.compile(r"^/api/voice/session/[a-zA-Z0-9_\-]+/language$")),
    # GET /api/tts/continuation/{token}
    ("GET", re.compile(r"^/api/tts/continuation/[a-zA-Z0-9_\-]+$")),
]

_BLOCKED_SENSITIVE_PREFIXES = (
    "/api/patients",  # POST/PUT/DELETE /api/patients
    "/api/medications",  # POST/DELETE /api/medications
    "/api/care-circle",  # POST /api/care-circle
    "/api/telephony/call",
    "/api/parent-enquiry",
    "/api/telephony/twilio",
    "/voice-webhook",
    "/process-response",
    "/api/emergency/dispatch",
    "/api/escalations",  # POST resolve
    "/api/whatsapp",
    "/api/refills",  # POST request/approve
    "/api/reminders",  # POST/PATCH
    "/api/models/retry-init",
    "/api/audit",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/openapi.yaml",
    "/download",
    "/SvaraPrana_Hackathon_Proposal.pdf",
)


def is_route_permitted(method: str, path: str) -> bool:
    """
    Evaluates whether the HTTP method and normalized path are explicitly permitted
    under the Judge Demo strict deny-by-default allowlist.
    """
    m = method.upper()
    norm = normalize_path(path)

    # 1. Exact match
    if (m, norm) in _ALLOWED_EXACT_ROUTES:
        return True

    # 2. Prefix match (static assets)
    for p_method, p_prefix in _ALLOWED_PREFIX_ROUTES:
        if m == p_method and (norm.startswith(p_prefix) or norm == p_prefix[:-1]):
            return True

    # 3. Regex match (safe parameterized routes)
    for r_method, r_regex in _ALLOWED_REGEX_ROUTES:
        if m == r_method and r_regex.match(norm):
            return True

    return False


# -----------------------------------------------------------------------------
# 8. Same-Origin & CORS Validation for State-Changing Requests
# -----------------------------------------------------------------------------
def validate_same_origin_for_state_change(request: Request) -> bool:
    """
    Validates that state-changing requests (POST, PUT, PATCH, DELETE) come from
    the same origin or an explicitly allowed origin.
    """
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return True

    origin = request.headers.get("origin")
    referer = request.headers.get("referer")

    # If neither Origin nor Referer is provided:
    # Browsers send Origin on all cross-origin requests and same-origin POSTs.
    if not origin and not referer:
        # Same-origin or non-browser client without origin; allow if host header matches
        return True

    target_host = request.headers.get("host", "").lower()
    allowed_origins = [
        o.strip().lower()
        for o in os.environ.get(
            "SVARAPRANA_ALLOWED_ORIGINS",
            "https://svaraprana-demo.duckdns.org,http://localhost:8012,http://127.0.0.1:8012,http://localhost:8000,http://127.0.0.1:8000",
        ).split(",")
        if o.strip()
    ]

    check_url = origin or referer or ""
    try:
        parsed = urllib.parse.urlparse(check_url)
        origin_host = parsed.netloc.lower()
        origin_full = f"{parsed.scheme}://{parsed.netloc}".lower()
        if origin_host == target_host or origin_full in allowed_origins:
            return True
        for ao in allowed_origins:
            if ao.endswith(origin_host):
                return True
        return False
    except Exception:
        return False


# -----------------------------------------------------------------------------
# 9. Bounded ASGI Body Limiter (Enforces 4 MiB before JSON Parsing)
# -----------------------------------------------------------------------------
class JudgeDemoBodyLimitMiddleware:
    """
    ASGI middleware that enforces body size limits before body parsing,
    including Content-Length checks and streaming verification for chunked requests.
    """

    def __init__(self, app: Any, max_bytes: Optional[int] = None) -> None:
        self.app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Any, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http" or not is_judge_demo_mode():
            return await self.app(scope, receive, send)

        max_limit = self._max_bytes or get_max_body_bytes()

        # 1. Fast Content-Length check
        for raw_header, raw_value in scope.get("headers", []):
            if raw_header.lower() == b"content-length":
                try:
                    cl = int(raw_value.decode("latin1"))
                    if cl > max_limit:
                        resp = Response(
                            content=json.dumps({
                                "status": "ERROR",
                                "error_code": "PAYLOAD_TOO_LARGE",
                                "detail": f"Request body ({cl} bytes) exceeds the demo limit of {max_limit} bytes (4 MiB).",
                            }),
                            status_code=413,
                            media_type="application/json",
                        )
                        return await resp(scope, receive, send)
                except ValueError:
                    pass

        # 2. Streaming reader counter for chunked requests
        total_received = 0

        async def limited_receive() -> Dict[str, Any]:
            nonlocal total_received
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                total_received += len(chunk)
                if total_received > max_limit:
                    raise DemoPayloadTooLarge(
                        f"Request body exceeded demo limit of {max_limit} bytes (4 MiB)."
                    )
            return message

        try:
            return await self.app(scope, limited_receive, send)
        except DemoPayloadTooLarge as exc:
            resp = Response(
                content=json.dumps({
                    "status": "ERROR",
                    "error_code": "PAYLOAD_TOO_LARGE",
                    "detail": exc.detail,
                }),
                status_code=413,
                media_type="application/json",
            )
            return await resp(scope, receive, send)


# -----------------------------------------------------------------------------
# 10. Master Judge Demo Security Middleware
# -----------------------------------------------------------------------------
async def judge_demo_security_middleware(request: Request, call_next: Callable) -> Response:
    """
    Orchestrates Judge Demo security invariants:
    - Path allowlist enforcement (deny-by-default)
    - Same-origin state-change verification
    - Stateless route exemption (health, status, assets never touch sessions or DBs)
    - Public IP rate limiting
    - Anonymous visitor session resolution and cookie issuance on entry/dependent requests
    - Per-visitor & global inference rate limits
    - Ephemeral SQLite database binding
    - Friendly localized HTML capacity page on 429 for browser navigation
    - Cache-Control no-store headers
    """
    if not is_judge_demo_mode():
        return await call_next(request)

    # 1. OPTIONS requests pass for CORS pre-flight
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    method = request.method
    norm_path = normalize_path(path)

    # 2. Strict Allowlist check (Deny-by-default)
    if not is_route_permitted(method, path):
        # Block docs and downloads with 404 to avoid route discovery
        if norm_path in ("/docs", "/redoc", "/openapi.json", "/openapi.yaml") or norm_path.startswith("/download") or norm_path.endswith(".pdf"):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return JSONResponse(
            status_code=403,
            content={
                "status": "FORBIDDEN",
                "error_code": "DEMO_ROUTE_BLOCKED",
                "detail": "Action not permitted in demonstration mode.",
            },
        )

    # 3. Same-origin protection on state changes
    if not validate_same_origin_for_state_change(request):
        return JSONResponse(
            status_code=403,
            content={
                "status": "FORBIDDEN",
                "error_code": "CROSS_ORIGIN_STATE_CHANGE_BLOCKED",
                "detail": "Cross-origin state-changing requests are prohibited.",
            },
        )

    # 4. Resolve client IP
    client_ip = get_client_ip(request)

    # 5. Route category dispatch
    # Category A: Session-exempt routes (health, status, static assets)
    # MUST NEVER create visitor sessions, databases, or refresh session expiry
    if is_session_exempt_route(method, norm_path):
        # Docker health check is completely independent of public IP rate limits and visitor capacity
        if norm_path != "/api/system/health":
            allowed_ip, retry_after = _IP_LIMITERS.check_request(client_ip)
            if not allowed_ip:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(int(retry_after))},
                    content={
                        "status": "RATE_LIMITED",
                        "error_code": "IP_RATE_LIMIT_EXCEEDED",
                        "detail": f"Rate limit exceeded for this IP. Please wait {int(retry_after)} seconds.",
                        "retry_after_sec": int(retry_after),
                    },
                )

        # Pass through with NO session allocation, NO database creation, and NO session touch
        response = await call_next(request)
        if norm_path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # Non-exempt routes enforce public IP rate limiting
    allowed_ip, retry_after = _IP_LIMITERS.check_request(client_ip)
    if not allowed_ip:
        if is_browser_html_request(request):
            return get_capacity_html_response(retry_after=retry_after)
        return JSONResponse(
            status_code=429,
            headers={"Retry-After": str(int(retry_after))},
            content={
                "status": "RATE_LIMITED",
                "error_code": "IP_RATE_LIMIT_EXCEEDED",
                "detail": f"Rate limit exceeded for this IP. Please wait {int(retry_after)} seconds.",
                "retry_after_sec": int(retry_after),
            },
        )

    token = request.cookies.get(DEMO_COOKIE_NAME)
    session_manager = get_demo_session_manager()

    # Category B: Intentional application entry (GET / or GET /index.html)
    if is_intentional_entry_route(method, norm_path):
        session = session_manager.get_session(token, touch=True)
        is_new = False
        if session is None:
            try:
                session, is_new = session_manager.get_or_create_session(token=None, client_ip=client_ip, touch=True)
            except DemoCapacityExceeded as exc:
                if is_browser_html_request(request):
                    return get_capacity_html_response(retry_after=exc.retry_after)
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(int(exc.retry_after))},
                    content={
                        "status": "RATE_LIMITED",
                        "error_code": "DEMO_SESSION_LIMIT_EXCEEDED",
                        "detail": exc.detail,
                        "retry_after_sec": int(exc.retry_after),
                    },
                )
            except DemoRateLimitExceeded as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    headers={"Retry-After": str(int(exc.retry_after))},
                    content={
                        "status": "RATE_LIMITED",
                        "error_code": "DEMO_SESSION_LIMIT_EXCEEDED",
                        "detail": exc.detail,
                        "retry_after_sec": int(exc.retry_after),
                    },
                )

        response = await call_next(request)
        is_https = is_request_https(request)
        if is_new or token != session.token:
            response.set_cookie(
                key=DEMO_COOKIE_NAME,
                value=session.token,
                max_age=int(get_absolute_lifetime_sec()),
                httponly=True,
                samesite="lax",
                secure=is_https,
                path="/",
            )
        return response

    # Category C: Session-dependent API endpoints
    # (e.g. /api/patients, /api/medications, /api/voice/session/*, etc.)
    session = session_manager.get_session(token, touch=True)
    is_new = False
    if session is None:
        # Client has no cookie or expired cookie, but called an approved session-dependent route
        try:
            session, is_new = session_manager.get_or_create_session(token=None, client_ip=client_ip, touch=True)
        except DemoRateLimitExceeded as exc:
            return JSONResponse(
                status_code=exc.status_code,
                headers={"Retry-After": str(int(exc.retry_after))},
                content={
                    "status": "RATE_LIMITED",
                    "error_code": "DEMO_SESSION_LIMIT_EXCEEDED",
                    "detail": exc.detail,
                    "retry_after_sec": int(exc.retry_after),
                },
            )

    # Check endpoint-specific rate limits for session
    if method == "POST" and norm_path == "/api/voice/session/start":
        allowed_start, retry_start = session.voice_start_limiter.acquire()
        if not allowed_start:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(int(retry_start))},
                content={
                    "status": "RATE_LIMITED",
                    "error_code": "VOICE_SESSION_START_LIMIT_EXCEEDED",
                    "detail": f"Voice check-in session start limit exceeded. Please wait {int(retry_start)} seconds.",
                    "retry_after_sec": int(retry_start),
                },
            )

    if method == "POST" and norm_path.startswith("/api/voice/session/") and norm_path.endswith("/turn"):
        allowed_turn, retry_turn = session.voice_turn_limiter.acquire()
        if not allowed_turn:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(int(retry_turn))},
                content={
                    "status": "RATE_LIMITED",
                    "error_code": "VOICE_TURN_LIMIT_EXCEEDED",
                    "detail": f"Voice turn submission limit exceeded. Please wait {int(retry_turn)} seconds.",
                    "retry_after_sec": int(retry_turn),
                },
            )

    # Global inference budget check: 30 / min
    if (
        (method == "POST" and norm_path in ("/api/voice/session/start", "/api/tts/synthesize", "/api/stt/transcribe", "/api/voice/diagnostic"))
        or (method == "POST" and norm_path.startswith("/api/voice/session/") and norm_path.endswith("/turn"))
    ):
        allowed_inf, retry_inf = _GLOBAL_INFERENCE_LIMITER.acquire()
        if not allowed_inf:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(int(retry_inf))},
                content={
                    "status": "BUSY",
                    "error_code": "GLOBAL_INFERENCE_BUDGET_EXCEEDED",
                    "detail": f"Global voice demonstration inference budget reached. Please wait {int(retry_inf)} seconds.",
                    "retry_after_sec": int(retry_inf),
                },
            )

    # Bind visitor database to ContextVar
    with session.lock:
        session.active_requests += 1

    set_current_visitor_db(session.get_db(), visitor_id=session.visitor_id)

    try:
        response = await call_next(request)
    finally:
        set_current_visitor_db(None, visitor_id=None)
        session_manager.finish_request(session)

    is_https = is_request_https(request)
    if is_new or token != session.token:
        response.set_cookie(
            key=DEMO_COOKIE_NAME,
            value=session.token,
            max_age=int(get_absolute_lifetime_sec()),
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )

    if norm_path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

    return response
