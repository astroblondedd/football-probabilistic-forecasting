"""Pre-match forecasts for real fixtures, using the existing engine in ``src``.

The stack is refitted for serving exactly as in the walk-forward evaluation: the
meta-model and temperature see only the saved out-of-fold base forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from app.api.domain import Driver, Forecast
from app.api.goal_rates import implied_goal_rates
from app.api.errors import ForecastUnavailable
from app.api.published import season_of
from src.config import MODEL_VERSION, MODEL_VERSION_NO_DC, PROCESSED_DIR
from src.data.current_season import HISTORY, CurrentSeason, join_history, load_current_season, read_snapshots
from src.data.elo_join import attach_elo
from src.data.promoted import add_promoted_ratings
from src.eval.metrics import encode_outcomes
from src.eval.walkforward import DC, GBM, STACK_RAW
from src.features.build import FEATURE_COLUMNS, build_features
from src.models.calibration import apply_temperature, fit_temperature
from src.models.dixon_coles import DixonColesModel
from src.models.gbm import PARAMS
from src.models.stacking import fit_predict_meta, meta_features

FAMILIES = {
    "elo": "Club Elo rating",
    "xg": "Chance quality (xG form)",
    "goals": "Goals form",
    "points": "Points form",
    "rest": "Rest and congestion",
}


def family(feature: str) -> str:
    """Group the 27 model inputs into five readable drivers."""
    if "elo" in feature:
        return "elo"
    if "rest" in feature or "congestion" in feature:
        return "rest"
    return next(name for name in ("xg", "goals", "points") if name in feature)


def explain(model: LGBMClassifier, row: pd.DataFrame) -> tuple[Driver, ...]:
    """LightGBM contributions to home-versus-away log-odds, grouped by family."""
    raw = model.predict(row, pred_contrib=True)[0].reshape(3, len(FEATURE_COLUMNS) + 1)
    difference = raw[0, :-1] - raw[2, :-1]  # the last column is the baseline
    totals = pd.Series(difference).groupby([family(name) for name in FEATURE_COLUMNS]).sum()
    ordered = totals.reindex(totals.abs().sort_values(ascending=False).index)
    return tuple(Driver(FAMILIES[name], float(value)) for name, value in ordered.items())


def fit_gbm(features: pd.DataFrame, results: pd.Series) -> LGBMClassifier:
    return LGBMClassifier(**PARAMS).fit(features, encode_outcomes(results.to_numpy()))


@dataclass
class ForecastEngine:
    """Fitted serving models plus the history needed to build features."""

    history: pd.DataFrame
    snapshots: pd.DataFrame
    gbm: LGBMClassifier
    dixon_coles: DixonColesModel | None
    oof: pd.DataFrame
    notes: dict[str, str]
    prior: float  # starting Elo for a club the engine has never seen
    fixtures: pd.DataFrame  # league matches still to play

    @classmethod
    def train(cls, now: pd.Timestamp, season: CurrentSeason | None = None) -> ForecastEngine:
        """Fit on all matches completed before ``now``. Blocking: call from a worker thread."""
        try:
            archive = pd.read_parquet(PROCESSED_DIR / "matches.parquet")
            oof = pd.read_parquet(PROCESSED_DIR / "predictions.parquet")
            snapshots = read_snapshots()
        except FileNotFoundError as error:
            raise ForecastUnavailable("Run `python -m src.cli` once to build the model data.") from error
        season = season or load_current_season(archive, snapshots)
        history = join_history(archive, season.matches)
        history = history[history["kickoff"] < now].reset_index(drop=True)
        rated = attach_elo(history, season.snapshots)
        gbm = fit_gbm(build_features(rated), rated["result"])
        dixon_coles = None
        if f"{DC}_home" in oof:  # absent in files from the first model version
            teams = sorted(set(history["home_team"]) | set(history["away_team"]))
            dixon_coles = DixonColesModel(teams).fit(history, now)
        return cls(history, season.snapshots, gbm, dixon_coles, _with_elo(oof, archive), season.notes,
                   season.prior, season.fixtures)  # fmt: skip

    def forecast(self, home: str, away: str, kickoff: pd.Timestamp) -> Forecast:
        """Calibrated 1X2 forecast, implied goal rates and drivers for one fixture."""
        snapshots, notes = self._snapshots_for([home, away], kickoff)
        row = self._features(home, away, kickoff, snapshots)
        base = [self.gbm.predict_proba(row)]
        # Dixon-Coles has no parameters for a club without matches; the stack then runs without it.
        if self.dixon_coles is not None and {home, away} <= set(self.dixon_coles.teams):
            fixture = pd.DataFrame({"home_team": [home], "away_team": [away]})
            base.append(self.dixon_coles.predict_proba(fixture))
        probabilities = self._stack(base, float(row["elo_diff"].iloc[0]))
        return Forecast(
            *probabilities, *implied_goal_rates(*probabilities), explain(self.gbm, row),
            source="Stacked meta-model", notes=tuple(notes[t] for t in (home, away) if t in notes),
            model_version=MODEL_VERSION if len(base) == 2 else MODEL_VERSION_NO_DC,
        )  # fmt: skip

    def _snapshots_for(self, clubs: list[str], kickoff: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
        """Give clubs without any rating the promoted-club prior instead of failing."""
        rated = set(self.snapshots["team"])
        unseen = [club for club in clubs if club not in rated]
        if not unseen:
            return self.snapshots, self.notes
        frame = pd.DataFrame({"team": unseen, "first_kickoff": kickoff})
        snapshots, notes = add_promoted_ratings(self.snapshots, frame, set(), self.prior)
        return snapshots, self.notes | notes

    def _features(self, home: str, away: str, kickoff: pd.Timestamp, snapshots: pd.DataFrame) -> pd.DataFrame:
        """Append the fixture with a dummy result; features never look at their own match."""
        fixture = {
            "season": season_of(kickoff), "kickoff": kickoff, "home_team": home, "away_team": away,
            "home_goals": 0, "away_goals": 0, "result": "D", "home_xg": np.nan, "away_xg": np.nan,
        }  # fmt: skip
        played = self.history[self.history["kickoff"] < kickoff]
        table = pd.concat([played[HISTORY], pd.DataFrame([fixture])], ignore_index=True)
        table["kickoff"] = pd.to_datetime(table["kickoff"], utc=True)
        return build_features(attach_elo(table, snapshots)).iloc[[-1]]

    def _stack(self, base: list[np.ndarray], elo_diff: float) -> list[float]:
        names = [GBM, DC][: len(base)]
        outcomes = encode_outcomes(self.oof["result"].to_numpy())
        train = meta_features([_columns(self.oof, name) for name in names], self.oof["elo_diff"].to_numpy())
        raw = fit_predict_meta(train, outcomes, meta_features(base, np.array([elo_diff])))
        stacked = _columns(self.oof, STACK_RAW)
        usable = np.isfinite(stacked).all(axis=1)  # the first matches have base forecasts only
        temperature = fit_temperature(stacked[usable], outcomes[usable])
        return apply_temperature(raw, temperature)[0].tolist()


def _columns(frame: pd.DataFrame, model: str) -> np.ndarray:
    return frame[[f"{model}_{side}" for side in ("home", "draw", "away")]].to_numpy()


def _with_elo(oof: pd.DataFrame, archive: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "home_team", "away_team"]
    ratings = archive[[*keys, "elo_home", "elo_away"]]
    joined = oof.merge(ratings, on=keys, validate="one_to_one")
    if len(joined) != len(oof):
        raise ValueError(f"{len(oof) - len(joined)} predictions have no canonical match")
    return joined.assign(elo_diff=joined["elo_home"] - joined["elo_away"])
