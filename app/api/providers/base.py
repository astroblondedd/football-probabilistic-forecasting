"""Provider interfaces and the single gateway through which requests are sent."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.api.domain import MarketOdds, MatchState
from app.api.ratelimit import RateLimiter

# httpx logs full URLs at INFO, and The Odds API carries its key in the query string.
logging.getLogger("httpx").setLevel(logging.WARNING)

BACKOFF_SECONDS = 15 * 60


class ProviderError(RuntimeError):
    """A request failed. The message never contains a URL or a key."""


class ScoresProvider(Protocol):
    async def fixtures(self) -> list[MatchState]: ...

    async def live(self, match_ids: list[str]) -> list[MatchState]: ...


@dataclass(frozen=True)
class QuotedMatch:
    home_team: str
    away_team: str
    odds: MarketOdds


class OddsProvider(Protocol):
    async def odds(self) -> list[QuotedMatch]: ...


class Gateway:
    """Spends budget first, then sends. Backs off when a provider pushes back."""

    def __init__(self, provider: str, limiter: RateLimiter, client: httpx.AsyncClient) -> None:
        self.provider = provider
        self.limiter = limiter
        self.client = client

    async def get_json(self, url: str, params: dict[str, str], headers: dict[str, str] | None = None) -> Any:
        self.limiter.acquire(self.provider)
        try:
            response = await self.client.get(url, params=params, headers=headers, timeout=15)
        except httpx.HTTPError as error:
            raise ProviderError(f"{self.provider}: {type(error).__name__}") from None
        if response.status_code in (401, 403, 429):
            self.limiter.block(self.provider, BACKOFF_SECONDS, f"HTTP {response.status_code}")
        if response.status_code != 200:
            raise ProviderError(f"{self.provider}: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError:
            raise ProviderError(f"{self.provider}: response is not JSON") from None
