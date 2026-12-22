"""Build the bundled replay matches: ``python -m app.api.build_replays``.

Real in every bundle: goals, shots, xG, scorers, red-card minutes, closing odds and the
pre-match forecast, which is out-of-sample. Estimated: yellow-card minutes. Only card
totals are published, so times are drawn at random and flagged ``time_estimated``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

from app.api.domain import Forecast, MarketOdds, MatchEvent, Side
from app.api.forecaster import explain, fit_gbm
from app.api.goal_rates import implied_goal_rates
from src.config import MODEL_VERSION, PROCESSED_DIR, RAW_DIR
from src.data.football_data import season_code
from src.eval.walkforward import STACK
from src.features.build import build_features

REPLAY_DIR = Path(__file__).parent / "replay_data"
OTHER: dict[Side, Side] = {"home": "away", "away": "home"}


@dataclass(frozen=True)
class ReplaySpec:
    slug: str
    season: int
    home: str
    away: str
    understat_names: tuple[str, str]
    headline: str
    red_cards: tuple[MatchEvent, ...]  # minutes from published match reports


def red(clock: int, label: str, side: Side, player: str) -> MatchEvent:
    return MatchEvent(clock, label, "red", side, player)


SPECS = (
    ReplaySpec(
        "man-city-arsenal-2024", 2024, "Man City", "Arsenal", ("Manchester City", "Arsenal"),
        "Ten men hold out until the 98th minute", (red(45, "45+8'", "away", "Leandro Trossard"),),
    ),
    ReplaySpec(
        "newcastle-west-ham-2024", 2023, "Newcastle", "West Ham", ("Newcastle United", "West Ham"),
        "From 3-1 down to 4-3 in thirteen minutes", (red(95, "90+5'", "home", "Anthony Gordon"),),
    ),
    ReplaySpec(
        "everton-brentford-2022", 2021, "Everton", "Brentford", ("Everton", "Brentford"),
        "Two red cards and a nine-man collapse",
        (red(18, "18'", "home", "Jarrad Branthwaite"), red(88, "88'", "home", "Salomon Rondon")),
    ),
)  # fmt: skip


def shot_events(shots: pd.DataFrame, half_time_goals: int) -> list[MatchEvent]:
    """Understat minutes start at 0. Goals in first-half stoppage are found from the HT score."""
    events, goals = [], 0
    for shot in shots.sort_values("minute", kind="stable").itertuples():
        minute, is_goal = int(shot.minute) + 1, shot.result in ("Goal", "OwnGoal")
        goals += is_goal
        clock, label = minute, f"{minute}'"
        if minute > 90:
            label = f"90+{minute - 90}'"
        elif minute > 45 and is_goal and goals <= half_time_goals:
            clock, label = 45, f"45+{minute - 45}'"
        side: Side = "home" if shot.side == "h" else "away"
        own_goal = shot.result == "OwnGoal"
        events.append(
            MatchEvent(
                clock, label, "own_goal" if own_goal else "goal" if is_goal else "shot",
                OTHER[side] if own_goal else side, shot.player,
                None if own_goal else round(float(shot.xG), 3), shot.result in ("Goal", "SavedShot"),
            )
        )  # fmt: skip
    return events


def yellow_events(totals: dict[Side, int], rng: np.random.Generator) -> list[MatchEvent]:
    """Bookings become more common as a match goes on, hence the triangular draw."""
    events = []
    for side, total in totals.items():
        for clock in sorted(rng.triangular(10, 75, 90, total).astype(int)):
            events.append(MatchEvent(int(clock), f"{clock}'", "yellow", side, time_estimated=True))
    return events


def build_bundle(spec: ReplaySpec, shots: pd.DataFrame, matches: pd.DataFrame, features: pd.DataFrame) -> dict:
    keys = {"season": spec.season, "home_team": spec.home, "away_team": spec.away}
    row = _one(matches, keys)
    raw = pd.read_csv(RAW_DIR / "football_data" / f"E0_{season_code(spec.season)}.csv", encoding="utf-8-sig")
    totals = _one(raw, {"HomeTeam": spec.home, "AwayTeam": spec.away})
    chosen = shots[
        (shots["season"].astype(int) == spec.season)
        & (shots["home_team"] == spec.understat_names[0])
        & (shots["away_team"] == spec.understat_names[1])
    ]
    chosen = chosen.assign(side=chosen["h_a"].fillna(chosen["home_away"]))
    events = shot_events(chosen, int(totals["HTHG"] + totals["HTAG"]))
    events += yellow_events({"home": int(totals["HY"]), "away": int(totals["AY"])}, np.random.default_rng(spec.season))
    # At equal clocks a goal precedes a card: Gabriel scored at 45+1', Trossard left at 45+8'.
    events = sorted([*events, *spec.red_cards], key=lambda event: (event.clock, event.kind == "red"))
    _check_score(events, row)
    return {
        "id": spec.slug, "headline": spec.headline, "season": spec.season,
        "home_team": spec.home, "away_team": spec.away, "kickoff": row["kickoff"].isoformat(),
        "forecast": asdict(_forecast(spec, row, matches, features)),
        "closing_odds": asdict(MarketOdds(
            *(float(row[f"close_{side}"]) for side in ("home", "draw", "away")),
            source=f"{str(row['close_source']).title()} closing odds",
        )),
        "events": [asdict(event) for event in events],
    }  # fmt: skip


def _forecast(spec: ReplaySpec, row: pd.Series, matches: pd.DataFrame, features: pd.DataFrame) -> Forecast:
    predictions = pd.read_parquet(PROCESSED_DIR / "predictions.parquet")
    saved = _one(predictions, {"season": spec.season, "home_team": spec.home, "away_team": spec.away})
    probabilities = [float(saved[f"{STACK}_{side}"]) for side in ("home", "draw", "away")]
    earlier = matches["season"] < spec.season
    model = fit_gbm(features[earlier], matches.loc[earlier, "result"])
    return Forecast(
        *probabilities, *implied_goal_rates(*probabilities), explain(model, features.loc[[row.name]]),
        source="Stacked meta-model, out-of-sample", model_version=MODEL_VERSION,
    )  # fmt: skip


def _one(frame: pd.DataFrame, keys: dict) -> pd.Series:
    found = frame[np.logical_and.reduce([frame[column] == value for column, value in keys.items()])]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(found)}")
    return found.iloc[0]


def _check_score(events: list[MatchEvent], row: pd.Series) -> None:
    goals = [event.side for event in events if event.kind in ("goal", "own_goal")]
    if (goals.count("home"), goals.count("away")) != (row["home_goals"], row["away_goals"]):
        raise ValueError(f"Events do not add up to the final score of {row['home_team']} v {row['away_team']}")


def main() -> None:
    matches = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
    features = build_features(matches)
    shots = pyreadr.read_r(str(RAW_DIR / "understat" / "epl_shot_data.rds"))[None]
    REPLAY_DIR.mkdir(exist_ok=True)
    for spec in SPECS:
        bundle = build_bundle(spec, shots, matches, features)
        path = REPLAY_DIR / f"{spec.slug}.json"
        path.write_text(json.dumps(bundle, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(bundle['events'])} events")


if __name__ == "__main__":
    main()
