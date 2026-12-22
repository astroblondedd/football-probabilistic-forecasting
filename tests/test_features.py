"""Causality and correctness of engineered features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FORM_PRIOR_WEIGHT, MAX_REST_DAYS
from src.data.canonical import build_canonical
from src.features.build import FEATURE_COLUMNS, assert_finite, build_features
from src.features.form import METRICS, _team_form


def test_features_are_finite_aligned_and_free_of_odds(matches):
    features = build_features(matches)
    assert list(features.columns) == FEATURE_COLUMNS
    assert features.index.equals(matches.index)
    assert np.isfinite(features.to_numpy()).all()
    banned = ("pinnacle", "bet365", "close", "result")
    assert not [name for name in features if any(word in name for word in banned)]


@pytest.mark.parametrize("position", [0, 20, 45, 80])
def test_changing_the_present_and_future_never_changes_past_features(sources, position):
    """Rewrite match t and everything after it; features up to and including t must hold."""
    results, xg, snapshots = sources
    before = build_features(build_canonical(results, xg, snapshots).matches)

    cutoff = results["kickoff"].sort_values().iloc[position]
    future = results["kickoff"] >= cutoff
    results, xg, snapshots = results.copy(), xg.copy(), snapshots.copy()
    results.loc[future, ["home_goals", "away_goals", "result"]] = [9, 0, "H"]
    xg.loc[future, ["home_xg", "away_xg"]] = [8.0, 0.0]
    later = snapshots["effective_date"] >= cutoff.tz_localize(None).normalize()
    snapshots.loc[later, "elo"] += 500
    after = build_features(build_canonical(results, xg, snapshots).matches)

    pd.testing.assert_frame_equal(before.iloc[: position + 1], after.iloc[: position + 1])
    if position < len(results) - 10:
        assert not before.iloc[position + 1 :].equals(after.iloc[position + 1 :])


def test_form_matches_hand_calculation_and_window_limit():
    n, window = 8, 5
    values = np.arange(1.0, n + 1)[:, None] * np.ones(len(METRICS))
    prior = np.full_like(values, 2.0)
    kickoff = np.datetime64("2024-01-01") + np.arange(n) * np.timedelta64(7, "D")
    form = _team_form(values, prior, kickoff, window)
    weights = (2 / 3) ** np.arange(window)
    expected = (weights @ [7, 6, 5, 4, 3] + FORM_PRIOR_WEIGHT * 2) / (weights.sum() + FORM_PRIOR_WEIGHT)
    assert form[0, 0] == 2.0  # no history: league average
    assert form[7, 0] == pytest.approx(expected)


def test_fatigue_counts_rest_and_congestion(sources):
    features = build_features(build_canonical(*sources).matches)
    assert features["home_days_rest"].iloc[0] == MAX_REST_DAYS
    assert features["home_congestion_14d"].iloc[0] == 0
    # One fixture per week: at most two earlier matches fit in 14 days.
    assert features[["home_congestion_14d", "away_congestion_14d"]].max().max() == 2


def test_non_finite_inputs_are_rejected():
    with pytest.raises(ValueError, match="bad"):
        assert_finite(pd.DataFrame({"good": [1.0], "bad": [np.nan]}))
