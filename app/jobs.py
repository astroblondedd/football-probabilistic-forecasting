"""Scheduled work: ``python -m app.jobs refresh|lock|grade``.

GitHub Actions runs these against the shared Postgres database, so forecasts are locked and
graded even while the free web server sleeps. Every job is safe to run twice.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime

import pandas as pd

from app.api.database import Database
from app.api.domain import Forecast
from app.api.ledger import FinalResult, Ledger, Prediction, TooLate, match_key
from app.api.published import publish, published_entry
from app.api.settings import Settings
from app.api.store import Store
from src.config import CURRENT_SEASON
from src.data.canonical import add_closing_odds
from src.data.current_season import load_results, load_schedule, update_current_season

LOGGER = logging.getLogger(__name__)
# Runs start every 15 minutes, so each match is first seen 30 to 45 minutes before kickoff.
# GitHub can delay runs; a later one still locks the match until the moment it kicks off.
LOCK_WINDOW = pd.Timedelta(minutes=45)
PUBLISH_AHEAD = pd.Timedelta(days=10)
OVERDUE = pd.Timedelta(days=5)


def refresh(store: Store, now: pd.Timestamp) -> None:
    """Weekly: new results, refitted models, fresh forecasts for the coming matches."""
    from app.api.forecaster import ForecastEngine  # heavy: LightGBM and scikit-learn

    season = update_current_season()
    engine = ForecastEngine.train(now, season)
    soon = season.fixtures[season.fixtures["kickoff"].between(now, now + PUBLISH_AHEAD)]
    entries = [_entry(match, engine.forecast(match.home_team, match.away_team, match.kickoff), locked=False)
               for match in soon.itertuples()]  # fmt: skip
    publish(store, entries)
    print(f"Published forecasts for {len(entries)} upcoming matches")


def lock(store: Store, ledger: Ledger, now: pd.Timestamp) -> int:
    """Lock every match about to start. Trains only when there is something to lock."""
    schedule = load_schedule(CURRENT_SEASON)
    kickoff = schedule["xg_kickoff"].dt.tz_localize("UTC")
    due = schedule.assign(kickoff=kickoff)[(kickoff > now) & (kickoff <= now + LOCK_WINDOW)]
    locked = {row["match_key"] for row in ledger.ungraded()}
    due = [m for m in due.itertuples() if match_key(m.season, m.home_team, m.away_team) not in locked]
    if not due:
        print("No match to lock in this window")
        return 0
    from app.api.forecaster import ForecastEngine

    engine = ForecastEngine.train(now)
    entries = []
    for match in due:
        forecast = engine.forecast(match.home_team, match.away_team, match.kickoff)
        prediction = Prediction(
            int(match.season), match.home_team, match.away_team, match.kickoff.timestamp(),
            forecast.home, forecast.draw, forecast.away, model=forecast.source,
            model_version=forecast.model_version,
        )  # fmt: skip
        try:
            if ledger.lock(prediction):
                entries.append(_entry(match, forecast, locked=True))
                print(f"Locked {match.home_team} v {match.away_team}")
        except TooLate as error:
            LOGGER.error("%s; it stays out of the ledger", error)
    publish(store, entries)
    return len(entries)


def grade(ledger: Ledger, now: pd.Timestamp) -> int:
    """Grade locked matches once Football-Data has the result and closing odds."""
    waiting = {row["match_key"]: row for row in ledger.ungraded()}
    if not waiting:
        print("Nothing to grade")
        return 0
    results, note = load_results(CURRENT_SEASON)
    print(f"{len(results)} results available ({note})")
    count = 0
    for match in add_closing_odds(results).itertuples():
        key = match_key(match.season, match.home_team, match.away_team)
        if key in waiting:
            count += ledger.grade(_final_result(key, match))
    left = ledger.ungraded()
    overdue = [r["match_key"] for r in left if now.timestamp() - r["kickoff"] > OVERDUE.total_seconds()]
    print(f"Graded {count} matches, {len(left)} still waiting")
    if overdue:
        LOGGER.warning("No usable result %d days after kickoff: %s", OVERDUE.days, ", ".join(overdue))
    return count


def _final_result(key: str, match) -> FinalResult:
    odds = [None if pd.isna(price) else float(price) for price in (match.close_home, match.close_draw, match.close_away)]
    return FinalResult(
        key, match.kickoff.timestamp(), int(match.home_goals), int(match.away_goals), *odds,
        close_source=None if match.close_source == "missing" else match.close_source,
    )  # fmt: skip


def _entry(match, forecast: Forecast, locked: bool) -> dict:
    kickoff: datetime = match.kickoff.to_pydatetime(warn=False)
    return published_entry(match.home_team, match.away_team, kickoff, forecast, locked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", choices=("refresh", "lock", "grade"))
    job = parser.parse_args().job
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = Settings.from_env()
    if os.environ.get("GITHUB_ACTIONS") and not settings.database_url:
        sys.exit("DATABASE_URL is not set. Add it under Settings > Secrets and variables > Actions.")
    database = Database(settings.database_url or settings.database)
    now = pd.Timestamp.now(tz="UTC")
    try:
        if job == "refresh":
            refresh(Store(database), now)
        elif job == "lock":
            lock(Store(database), Ledger(database), now)
        else:
            grade(Ledger(database), now)
    finally:
        database.close()


if __name__ == "__main__":
    main()
