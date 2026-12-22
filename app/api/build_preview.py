"""Build the Track Record preview: ``python -m app.api.build_preview``.

Out-of-sample forecasts for the last completed season. They were produced afterwards by the
walk-forward back-test, so they carry no lock time and are labelled as a preview.
"""

from __future__ import annotations

import json

import pandas as pd

from app.api.ledger import match_key
from app.api.track_record import PREVIEW_FILE
from src.config import MODEL_VERSION, PROCESSED_DIR, SEASONS, season_label
from src.eval.walkforward import STACK


def main() -> None:
    season = SEASONS[-1]
    keys = ["season", "home_team", "away_team"]
    predictions = pd.read_parquet(PROCESSED_DIR / "predictions.parquet").query("season == @season")
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    columns = [*keys, "home_goals", "away_goals", "close_home", "close_draw", "close_away"]
    table = predictions.merge(matches[columns], on=keys, how="left", validate="one_to_one").sort_values("kickoff")
    rows = [
        {
            "match_key": match_key(row.season, row.home_team, row.away_team),
            "kickoff": row.kickoff.timestamp(), "home_team": row.home_team, "away_team": row.away_team,
            "locked_at": None, "model_version": MODEL_VERSION,
            # Unrounded: the scores require probabilities that sum to 1 within 1e-6.
            **{f"p_{side}": getattr(row, f"{STACK}_{side}") for side in ("home", "draw", "away")},
            "home_goals": int(row.home_goals), "away_goals": int(row.away_goals),
            "close_home": row.close_home, "close_draw": row.close_draw, "close_away": row.close_away,
            "close_source": row.close_source,
        }
        for row in table.itertuples()
    ]  # fmt: skip
    PREVIEW_FILE.parent.mkdir(exist_ok=True)
    label = f"Back-test preview, {season_label(season)}"
    PREVIEW_FILE.write_text(json.dumps({"label": label, "rows": rows}, separators=(",", ":")), encoding="utf-8")
    print(f"{PREVIEW_FILE.name}: {len(rows)} matches")


if __name__ == "__main__":
    main()
