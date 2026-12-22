"""``predictions_ledger``: forecasts locked before kickoff and graded afterwards.

A row can be inserted once and graded once. The database itself refuses a lock time at or
after kickoff, so a forecast cannot be added or changed with hindsight.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import text

from app.api.database import Database

# Rows locked before the column existed came from the first stack, LightGBM and Elo.
MODEL_VERSION_COLUMN = "model_version TEXT NOT NULL DEFAULT 'v1.0-lgbm-elo'"
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS predictions_ledger (
    match_key TEXT PRIMARY KEY,
    season INTEGER NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    kickoff DOUBLE PRECISION NOT NULL,
    p_home DOUBLE PRECISION NOT NULL,
    p_draw DOUBLE PRECISION NOT NULL,
    p_away DOUBLE PRECISION NOT NULL,
    model TEXT NOT NULL,
    {MODEL_VERSION_COLUMN},
    locked_at DOUBLE PRECISION NOT NULL,
    home_goals INTEGER,
    away_goals INTEGER,
    close_home DOUBLE PRECISION,
    close_draw DOUBLE PRECISION,
    close_away DOUBLE PRECISION,
    close_source TEXT,
    graded_at DOUBLE PRECISION,
    CHECK (locked_at < kickoff),
    CHECK (ABS(p_home + p_draw + p_away - 1) < 0.000001)
)
"""
INSERT = """
INSERT INTO predictions_ledger
    (match_key, season, home_team, away_team, kickoff, p_home, p_draw, p_away, model, model_version,
     locked_at)
VALUES (:match_key, :season, :home_team, :away_team, :kickoff, :p_home, :p_draw, :p_away, :model,
    :model_version, :locked_at)
ON CONFLICT (match_key) DO NOTHING
"""
GRADE = """
UPDATE predictions_ledger SET
    home_goals = :home_goals, away_goals = :away_goals, close_home = :close_home, close_draw = :close_draw,
    close_away = :close_away, close_source = :close_source, graded_at = :graded_at
WHERE match_key = :match_key AND graded_at IS NULL AND locked_at < :kickoff
"""


class TooLate(ValueError):
    """The match has kicked off, so nothing may be locked."""


@dataclass(frozen=True)
class Prediction:
    season: int
    home_team: str
    away_team: str
    kickoff: float  # epoch seconds
    p_home: float
    p_draw: float
    p_away: float
    model: str
    model_version: str

    @property
    def match_key(self) -> str:
        return match_key(self.season, self.home_team, self.away_team)


@dataclass(frozen=True)
class FinalResult:
    match_key: str
    kickoff: float  # when it was really played
    home_goals: int
    away_goals: int
    close_home: float | None
    close_draw: float | None
    close_away: float | None
    close_source: str | None


def match_key(season: int, home: str, away: str) -> str:
    """A league fixture happens once per season, whatever the provider or date."""
    return f"{season}:{home}:{away}"


class Ledger:
    def __init__(self, database: Database, now: Callable[[], float] = time.time) -> None:
        self.database = database
        self.now = now
        database.create(SCHEMA)
        database.add_column("predictions_ledger", MODEL_VERSION_COLUMN)

    def lock(self, prediction: Prediction) -> bool:
        """Store a forecast. False if the match was already locked; the first one stands."""
        locked_at = self.now()
        if locked_at >= prediction.kickoff:
            raise TooLate(f"{prediction.home_team} v {prediction.away_team} has already kicked off")
        row = asdict(prediction) | {"match_key": prediction.match_key, "locked_at": locked_at}
        with self.database.transaction() as connection:
            return connection.execute(text(INSERT), row).rowcount == 1

    def grade(self, result: FinalResult) -> bool:
        """Record the score and closing odds once. False if there was nothing to grade."""
        with self.database.transaction() as connection:
            return connection.execute(text(GRADE), asdict(result) | {"graded_at": self.now()}).rowcount == 1

    def rows(self) -> list[dict[str, Any]]:
        """Every locked prediction, oldest kickoff first."""
        with self.database.transaction() as connection:
            found = connection.execute(text("SELECT * FROM predictions_ledger ORDER BY kickoff, match_key"))
            return [dict(row) for row in found.mappings()]

    def ungraded(self) -> list[dict[str, Any]]:
        return [row for row in self.rows() if row["graded_at"] is None]
