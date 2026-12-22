"""Hard request budget per provider, enforced before any network call."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from app.api.store import Store

DAY = 86_400.0
USAGE = text(
    "SELECT COALESCE(SUM(cost), 0), MAX(at) FROM requests WHERE provider = :provider AND at > :since"
)


class RateLimited(RuntimeError):
    """The request was refused locally; nothing was sent."""


@dataclass(frozen=True)
class Policy:
    daily_limit: int
    min_interval: float  # seconds between two requests


class RateLimiter:
    """Checks and records in one transaction, so concurrent callers cannot overspend."""

    def __init__(self, store: Store, policies: dict[str, Policy]) -> None:
        self.store = store
        self.policies = policies

    def acquire(self, provider: str, cost: int = 1) -> None:
        """Reserve budget for one request, or raise RateLimited."""
        policy, now = self.policies[provider], self.store.now()
        with self.store.database.transaction(exclusive=True) as connection:
            block = connection.execute(
                text("SELECT until, reason FROM blocks WHERE provider = :provider"), {"provider": provider}
            ).first()
            if block and block[0] > now:
                raise RateLimited(f"{provider}: paused for {block[0] - now:.0f}s ({block[1]})")
            used, last = connection.execute(USAGE, {"provider": provider, "since": now - DAY}).one()
            if used + cost > policy.daily_limit:
                raise RateLimited(f"{provider}: daily budget of {policy.daily_limit} used")
            if last is not None and now - last < policy.min_interval:
                raise RateLimited(f"{provider}: minimum interval of {policy.min_interval:g}s")
            connection.execute(
                text("INSERT INTO requests VALUES (:provider, :at, :cost)"),
                {"provider": provider, "at": now, "cost": cost},
            )
            connection.execute(text("DELETE FROM requests WHERE at < :cutoff"), {"cutoff": now - 2 * DAY})

    def remaining(self, provider: str) -> int:
        """Budget left in the trailing 24 hours."""
        with self.store.database.transaction() as connection:
            used, _ = connection.execute(USAGE, {"provider": provider, "since": self.store.now() - DAY}).one()
        return max(0, self.policies[provider].daily_limit - used)

    def block(self, provider: str, seconds: float, reason: str) -> None:
        """Stop all requests for a while, e.g. after HTTP 429. Never shortens a longer block."""
        with self.store.database.transaction() as connection:
            connection.execute(
                text(
                    "INSERT INTO blocks VALUES (:provider, :until, :reason) ON CONFLICT (provider) DO UPDATE "
                    "SET until = excluded.until, reason = excluded.reason WHERE excluded.until > blocks.until"
                ),
                {"provider": provider, "until": self.store.now() + seconds, "reason": reason},
            )
