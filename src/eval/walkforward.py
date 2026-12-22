"""Chronological walk-forward engine for base models, stacker and calibration.

One pass over the folds is enough to keep all three levels honest:

* base models train on matches before the fold;
* the meta-model trains on base forecasts that were themselves out-of-fold, for matches
  before the fold;
* the temperature is fitted on out-of-fold meta forecasts for matches before the fold.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import MIN_META_ROWS, MIN_TEMPERATURE_ROWS
from src.eval.metrics import encode_outcomes
from src.eval.splits import Split
from src.models.baseline import FrequencyBaseline
from src.models.calibration import apply_temperature, fit_temperature
from src.models.dixon_coles import DixonColesModel
from src.models.gbm import fit_predict_gbm
from src.models.stacking import fit_predict_meta, meta_features

LOGGER = logging.getLogger(__name__)
NAIVE, DC, GBM, STACK_RAW, STACK = "naive", "dixon_coles", "lightgbm", "stack_raw", "stack"


class LeakageError(AssertionError):
    """Raised when a fold could see the future."""


def assert_no_leakage(kickoff: pd.Series, train: NDArray, test: NDArray) -> None:
    """Every training match must kick off before the fold's first test match."""
    if len(train) == 0 or len(test) == 0:
        raise LeakageError("Empty training or test fold")
    if kickoff.iloc[train].max() >= kickoff.iloc[test].min():
        raise LeakageError("Training data overlaps or follows the test fold")


def run_walk_forward(
    matches: pd.DataFrame,
    features: pd.DataFrame,
    splits: Iterable[Split],
    use_dixon_coles: bool,
) -> dict[str, NDArray[np.float64]]:
    """Out-of-fold (M, 3) probabilities per model. Rows never predicted stay NaN."""
    outcomes = encode_outcomes(matches["result"].to_numpy())
    names = [NAIVE, GBM, STACK_RAW, STACK] + ([DC] if use_dixon_coles else [])
    oof = {name: np.full((len(matches), 3), np.nan) for name in names}
    teams = sorted(set(matches["home_team"]) | set(matches["away_team"]))
    dixon_coles = DixonColesModel(teams) if use_dixon_coles else None

    for number, (train, test) in enumerate(splits, start=1):
        assert_no_leakage(matches["kickoff"], train, test)
        oof[NAIVE][test] = FrequencyBaseline().fit(outcomes[train]).predict_proba(len(test))
        oof[GBM][test] = fit_predict_gbm(features.iloc[train], outcomes[train], features.iloc[test])
        if dixon_coles is not None:
            as_of = matches["kickoff"].iloc[test].min()
            dixon_coles.fit(matches.iloc[train], as_of)
            oof[DC][test] = dixon_coles.predict_proba(matches.iloc[test])
        _stack_fold(oof, features["elo_diff"].to_numpy(), outcomes, train, test)
        if number % 50 == 0:
            LOGGER.info("  %d folds done", number)
    return oof


def _stack_fold(
    oof: dict[str, NDArray[np.float64]],
    elo_diff: NDArray[np.float64],
    outcomes: NDArray[np.int64],
    train: NDArray[np.int64],
    test: NDArray[np.int64],
) -> None:
    """Fill the raw and calibrated stack for one fold, once enough history exists."""
    inputs = meta_features([oof[name] for name in (GBM, DC) if name in oof], elo_diff)
    rows = train[np.isfinite(inputs[train]).all(axis=1)]
    if len(rows) < MIN_META_ROWS:
        return
    oof[STACK_RAW][test] = fit_predict_meta(inputs[rows], outcomes[rows], inputs[test])
    history = train[np.isfinite(oof[STACK_RAW][train]).all(axis=1)]
    temperature = 1.0  # identity until enough out-of-fold forecasts exist
    if len(history) >= MIN_TEMPERATURE_ROWS:
        temperature = fit_temperature(oof[STACK_RAW][history], outcomes[history])
    oof[STACK][test] = apply_temperature(oof[STACK_RAW][test], temperature)
