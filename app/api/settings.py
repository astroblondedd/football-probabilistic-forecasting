"""Runtime settings, read once from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.config import ROOT

FIXTURES_TTL = 6 * 3600
LIVE_TTL = 60
ODDS_LIVE_TTL = 10 * 60
ODDS_IDLE_TTL = 6 * 3600


@dataclass(frozen=True)
class Settings:
    """Provider keys are excluded from ``repr`` so they cannot reach a log."""

    api_football_key: str | None = field(default=None, repr=False)
    odds_api_key: str | None = field(default=None, repr=False)
    api_football_daily_limit: int = 95  # free plan: 100 requests a day
    odds_api_daily_limit: int = 16  # keeps a 500-credit month within budget
    database: Path = ROOT / "data" / "live" / "app.sqlite3"  # used when database_url is unset
    database_url: str | None = field(default=None, repr=False)
    cors_origins: tuple[str, ...] = ()
    train_in_web: bool = True  # off on small hosts, where the scheduled jobs publish forecasts

    @property
    def live_enabled(self) -> bool:
        return self.api_football_key is not None

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Settings:
        return cls(
            api_football_key=env.get("API_FOOTBALL_KEY", "").strip() or None,
            odds_api_key=env.get("ODDS_API_KEY", "").strip() or None,
            api_football_daily_limit=int(env.get("API_FOOTBALL_DAILY_LIMIT", cls.api_football_daily_limit)),
            odds_api_daily_limit=int(env.get("ODDS_API_DAILY_LIMIT", cls.odds_api_daily_limit)),
            database=Path(env.get("APP_DATABASE", cls.database)),
            database_url=env.get("DATABASE_URL", "").strip() or None,
            cors_origins=tuple(
                origin.strip().rstrip("/") for origin in env.get("CORS_ORIGINS", "").split(",") if origin.strip()
            ),
            train_in_web=env.get("TRAIN_IN_WEB", "true").strip().lower() not in ("false", "0", "no"),
        )
