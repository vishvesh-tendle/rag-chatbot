"""Refuse to start in production with settings that would make it unsafe."""
from app.config import Settings


class ConfigError(RuntimeError):
    pass


def problems(s: Settings) -> list[str]:
    found = []
    if s.app_env == "production":
        if s.storage_backend == "local":
            found.append("STORAGE_BACKEND=local is for one person on one machine; use postgres")
        if not s.auth_enabled:
            found.append("sign-in is off (AUTH_MODE)")
        elif not (s.supabase_url or s.jwks_url):
            found.append("SUPABASE_URL is not set")
        if not s.rate_limits_enabled:
            found.append("rate limits are off (RATE_LIMIT_MODE)")
        elif not s.redis_url:
            found.append("REDIS_URL is not set, so limits would count per server instead of per user")
        origins = s.cors_origin_list
        if not origins or any(o == "*" or not o.startswith("https://") for o in origins):
            found.append("CORS_ORIGINS must list your https site(s), not * or http")
    return found


def check(s: Settings) -> None:
    issues = problems(s)
    if issues:
        raise ConfigError("Refusing to start: " + "; ".join(issues) + ".")
