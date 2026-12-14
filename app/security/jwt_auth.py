"""Verify Supabase access tokens.

Supabase signs user tokens with an asymmetric key and publishes the public keys at
`<project>/auth/v1/.well-known/jwks.json`. We accept only ES256 and RS256, never `none` and
never a shared-secret algorithm, so a token cannot be forged by presenting the public key as a
secret. Audience, issuer, expiry and subject are all required.
"""
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from app.config import Settings, get_settings
from app.database.owner import normalise

log = logging.getLogger(__name__)

# PyJWT is imported inside the functions that need it, so the local backend (no sign-in)
# keeps working in an environment that does not have it installed.

ALLOWED_ALGORITHMS = ("ES256", "RS256")
MAX_TOKEN_CHARS = 4096
KEYS_TTL_SECONDS = 3600      # refresh the published keys at least this often
MIN_REFETCH_SECONDS = 30     # never fetch more often than this, whatever kid an attacker sends
MAX_JWKS_BYTES = 100_000


class AuthError(Exception):
    """The token is missing, malformed, expired or not for this service (401)."""


class AuthUnavailable(Exception):
    """The token could not be checked right now, e.g. the key set is unreachable (503)."""


@dataclass(frozen=True)
class Identity:
    user_id: str
    email: str | None = None


def fetch_jwks(url: str) -> dict:
    parsed = urlparse(url)
    local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise AuthUnavailable("The key set URL must use https.")
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310  (scheme checked above)
        body = resp.read(MAX_JWKS_BYTES + 1)
    if len(body) > MAX_JWKS_BYTES:
        raise AuthUnavailable("The key set is unexpectedly large.")
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("keys"), list):
        raise AuthUnavailable("The key set has an unexpected shape.")
    return data


class JwksCache:
    def __init__(self, fetch=None):
        self._fetch = fetch or (lambda url: fetch_jwks(url))  # looked up at call time
        self._keys: dict = {}
        self._fetched_at = 0.0
        self._attempted_at = float("-inf")
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._keys, self._fetched_at, self._attempted_at = {}, 0.0, float("-inf")

    def key_for(self, kid: str, url: str):
        import jwt
        from jwt import PyJWK

        now = time.monotonic()
        with self._lock:
            fresh = self._keys and now - self._fetched_at < KEYS_TTL_SECONDS
            if kid in self._keys and fresh:
                return self._keys[kid]
            if now - self._attempted_at >= MIN_REFETCH_SECONDS:
                self._attempted_at = now
                try:
                    keys = {}
                    for jwk in self._fetch(url)["keys"]:
                        if isinstance(jwk, dict) and isinstance(jwk.get("kid"), str):
                            try:
                                keys[jwk["kid"]] = PyJWK(jwk)
                            except jwt.PyJWTError:
                                log.warning("ignoring a key we cannot use: %s", jwk.get("kid"))
                    self._keys, self._fetched_at = keys, now
                except AuthUnavailable:
                    raise
                except Exception as exc:
                    log.warning("could not fetch the signing keys: %s", exc)
                    if not self._keys:
                        raise AuthUnavailable("Signing keys unavailable.") from exc
                    # keep serving from the keys we already have
            if kid in self._keys:
                return self._keys[kid]
            if not self._keys:
                raise AuthUnavailable("Signing keys unavailable.")
        raise AuthError("unknown signing key")


_cache = JwksCache()


def reset_key_cache() -> None:
    _cache.clear()


def verify_token(token: str, settings: Settings | None = None) -> Identity:
    """Return who the token belongs to, or raise AuthError / AuthUnavailable."""
    import jwt

    s = settings or get_settings()
    if not s.supabase_url and not s.jwks_url:
        raise AuthUnavailable("SUPABASE_URL is not configured.")
    if not token or len(token) > MAX_TOKEN_CHARS:
        raise AuthError("malformed token")
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise AuthError("malformed token") from exc
    alg, kid = header.get("alg"), header.get("kid")
    if alg not in ALLOWED_ALGORITHMS:
        raise AuthError(f"algorithm {alg!r} is not accepted")
    if not isinstance(kid, str):
        raise AuthError("token has no key id")

    key = _cache.key_for(kid, s.jwks_endpoint)
    try:
        claims = jwt.decode(
            token, key.key, algorithms=[alg],
            audience=s.jwt_audience, issuer=s.jwt_issuer_url,
            leeway=s.jwt_leeway_seconds,
            options={"require": ["exp", "sub", "aud", "iss"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(type(exc).__name__) from exc

    if claims.get("role") != "authenticated":
        raise AuthError("not a signed-in user token")
    if claims.get("is_anonymous") is True:
        raise AuthError("anonymous sessions are not accepted")
    try:
        user_id = normalise(claims["sub"])
    except (ValueError, TypeError, AttributeError) as exc:
        raise AuthError("subject is not a user id") from exc
    email = claims.get("email")
    return Identity(user_id=user_id, email=email if isinstance(email, str) else None)
