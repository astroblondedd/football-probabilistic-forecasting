"""The Odds API v4: 1X2 prices. One request covers the whole league for one credit."""

from __future__ import annotations

from statistics import median
from typing import Any

from app.api.domain import MarketOdds
from app.api.providers.base import Gateway, QuotedMatch
from app.api.team_names import canonical

URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"


class OddsApi:
    def __init__(self, gateway: Gateway, key: str) -> None:
        self._gateway = gateway
        self._key = key

    async def odds(self) -> list[QuotedMatch]:
        params = {"apiKey": self._key, "regions": "uk", "markets": "h2h", "oddsFormat": "decimal"}
        payload = await self._gateway.get_json(URL, params)
        quotes = (parse_event(event) for event in payload)
        return [quote for quote in quotes if quote]


def parse_event(event: dict[str, Any]) -> QuotedMatch | None:
    """Median price per outcome across bookmakers that quote all three."""
    names = (event["home_team"], "Draw", event["away_team"])
    books = []
    for bookmaker in event.get("bookmakers", []):
        for market in bookmaker["markets"]:
            prices = {outcome["name"]: float(outcome["price"]) for outcome in market["outcomes"]}
            if market["key"] == "h2h" and all(name in prices for name in names):
                books.append([prices[name] for name in names])
    if not books:
        return None
    home, draw, away = (median(column) for column in zip(*books, strict=True))
    source = f"Median of {len(books)} bookmakers"
    return QuotedMatch(canonical(names[0]), canonical(names[2]), MarketOdds(home, draw, away, source))
