"""Per-user rate limits.

Fixed windows. With REDIS_URL (Upstash) the counters are shared by every serverless instance;
without it they live in the process, which only limits one server. If Redis fails the limiter
falls back to the in-process counters instead of letting everything through.
"""
import logging
import threading
import time
from dataclasses import dataclass

from app.config import get_settings

log = logging.getLogger(__name__)


class RateLimited(Exception):
    def __init__(self, retry_after: int):
        super().__init__("rate limited")
        self.retry_after = max(1, int(retry_after))


class MemoryLimiter:
    def __init__(self):
        self._counts: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, window: int) -> tuple[int, int]:
        """Count one request. Returns (requests so far in this window, seconds until it resets)."""
        now = time.monotonic()
        with self._lock:
            if len(self._counts) > 10_000:
                self._counts = {k: v for k, v in self._counts.items() if v[1] > now}
            count, expires = self._counts.get(key, (0, 0.0))
            if expires <= now:
                count, expires = 0, now + window
            count += 1
            self._counts[key] = (count, expires)
            return count, max(1, int(expires - now + 0.999))


class RedisLimiter:
    def __init__(self, url: str):
        import redis

        self._redis = redis.Redis.from_url(
            url, socket_timeout=2, socket_connect_timeout=2, health_check_interval=30,
        )
        self._fallback = MemoryLimiter()

    def hit(self, key: str, window: int) -> tuple[int, int]:
        import redis

        try:
            pipe = self._redis.pipeline(transaction=True)  # one atomic step: no key without an expiry
            pipe.set(key, 0, nx=True, ex=window)
            pipe.incr(key)
            pipe.ttl(key)
            _, count, ttl = pipe.execute()
            return int(count), max(1, int(ttl)) if ttl and ttl > 0 else window
        except redis.RedisError as exc:
            log.warning("redis unavailable, using per-process limits: %s", exc)
            return self._fallback.hit(key, window)


_limiters: dict[str, object] = {}
_lock = threading.Lock()


def get_limiter():
    url = get_settings().redis_url
    with _lock:
        if url not in _limiters:
            _limiters[url] = RedisLimiter(url) if url else MemoryLimiter()
        return _limiters[url]


def reset_limiters() -> None:
    with _lock:
        _limiters.clear()


@dataclass(frozen=True)
class Rule:
    name: str
    limit: int
    window: int  # seconds


def rules_for(kind: str) -> list[Rule]:
    s = get_settings()
    if kind == "chat":
        return [Rule("chat-min", s.rate_limit_chat_per_min, 60), Rule("chat-day", s.rate_limit_chat_per_day, 86400)]
    if kind == "upload":
        return [Rule("upload-hour", s.rate_limit_upload_per_hour, 3600)]
    return [Rule("read-min", s.rate_limit_read_per_min, 60)]


def enforce(kind: str, user_id: str) -> None:
    """Raise RateLimited if this user is over any limit for this kind of request."""
    limiter = get_limiter()
    for rule in rules_for(kind):
        count, reset_in = limiter.hit(f"rl:{rule.name}:{user_id}", rule.window)
        if count > rule.limit:
            raise RateLimited(reset_in)
