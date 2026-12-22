"""Models, walk-forward engine, scoring and graceful handling of pending TODOs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import pending
from src.eval.comparison import LABELS, PENDING, assert_probabilities, compare
from src.eval.fallback_splits import season_block_splits
from src.eval.metrics import brier_score, encode_outcomes, log_loss
from src.eval.splits import walk_forward_splits
from src.eval.plots import plot_by_season, plot_reliability, reliability_bins
from src.eval.walkforward import (
    DC, GBM, NAIVE, STACK, LeakageError, assert_no_leakage, run_walk_forward,
)  # fmt: skip
from src.features.build import build_features
from src.models.baseline import FrequencyBaseline
from src.models.calibration import apply_temperature, fit_temperature
from src.models.dixon_coles import outcome_probabilities


@pytest.fixture
def forecasts(matches, monkeypatch):
    monkeypatch.setattr("src.eval.walkforward.MIN_META_ROWS", 20)
    monkeypatch.setattr("src.eval.walkforward.MIN_TEMPERATURE_ROWS", 20)
    splits = season_block_splits(matches["season"])
    return run_walk_forward(matches, build_features(matches), splits, use_dixon_coles=False)


def test_fallback_splits_are_chronological(matches):
    folds = list(season_block_splits(matches["season"]))
    assert len(folds) == 2
    for train, test in folds:
        assert_no_leakage(matches["kickoff"], train, test)


def test_leakage_guard_rejects_overlap_and_simultaneous_kickoffs():
    kickoff = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-08"]).tz_localize("UTC"))
    assert_no_leakage(kickoff, np.array([0]), np.array([1, 2]))
    for train, test in (([0, 1], [2]), ([2], [0]), ([], [0])):
        with pytest.raises(LeakageError):
            assert_no_leakage(kickoff, np.array(train, dtype=int), np.array(test))


def test_walk_forward_probabilities_are_valid(matches, forecasts):
    last = (matches["season"] == 2021).to_numpy()
    for name in (NAIVE, GBM, STACK):
        assert_probabilities(forecasts[name][last], name)
    assert np.isnan(forecasts[NAIVE][matches["season"] == 2019]).all()  # never back-filled
    assert DC not in forecasts


def test_forecasts_do_not_depend_on_later_results(matches, forecasts, monkeypatch):
    altered = matches.copy()
    altered.loc[altered["season"] == 2021, "result"] = "A"
    splits = season_block_splits(altered["season"])
    again = run_walk_forward(altered, build_features(matches), splits, use_dixon_coles=False)
    for name in (NAIVE, GBM, STACK):
        np.testing.assert_allclose(forecasts[name], again[name])


def test_full_stack_with_weekly_refits_never_uses_later_matches(matches, monkeypatch):
    """Rewrite the last season; every forecast up to its first round must stay identical."""
    monkeypatch.setattr("src.eval.walkforward.MIN_META_ROWS", 20)
    monkeypatch.setattr("src.eval.walkforward.MIN_TEMPERATURE_ROWS", 20)

    def run(table: pd.DataFrame) -> dict[str, np.ndarray]:
        splits = walk_forward_splits(table["kickoff"], table["matchweek"], 40)
        return run_walk_forward(table, build_features(table), splits, use_dixon_coles=True)

    first = int((matches["season"] == 2021).to_numpy().argmax())
    altered = matches.copy()
    altered.loc[first:, ["home_goals", "away_goals", "home_xg", "away_xg"]] = [0, 7, 0.1, 6.0]
    altered.loc[first:, "result"] = "A"
    before, after = run(matches), run(altered)
    for name in (NAIVE, GBM, DC, STACK):
        assert np.isfinite(before[name][first]).all()
        np.testing.assert_allclose(before[name][: first + 1], after[name][: first + 1])
    assert not np.allclose(before[DC][first + 1 :], after[DC][first + 1 :])


def test_baseline_learns_frequencies():
    probs = FrequencyBaseline().fit(np.array([0] * 5 + [1] * 2 + [2] * 2)).predict_proba(4)
    np.testing.assert_allclose(probs, np.tile([0.5, 0.25, 0.25], (4, 1)))


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(1)
    truth = rng.dirichlet([4, 3, 3], 20_000)
    outcomes = (rng.random(20_000)[:, None] > truth.cumsum(axis=1)).sum(axis=1)
    overconfident = apply_temperature(truth, 0.5)
    assert fit_temperature(overconfident, outcomes) == pytest.approx(2.0, rel=0.05)
    np.testing.assert_allclose(apply_temperature(truth, 1.0), truth)


def test_dixon_coles_score_matrix_probabilities():
    home, away = np.array([1.6, 1.2]), np.array([1.1, 1.2])
    plain, corrected = (outcome_probabilities(home, away, rho) for rho in (0.0, -0.1))
    assert_probabilities(corrected, "dc")
    assert plain[1, 0] == pytest.approx(plain[1, 2])
    assert (corrected[:, 1] > plain[:, 1]).all()  # negative rho adds draws


def test_log_loss_and_brier_known_values():
    probs, outcomes = np.array([[0.5, 0.3, 0.2]]), encode_outcomes(np.array(["D"], dtype=object))
    assert log_loss(probs, outcomes)[0] == pytest.approx(-np.log(0.3))
    assert brier_score(probs, outcomes)[0] == pytest.approx(0.25 + 0.49 + 0.04)


def test_invalid_probabilities_are_rejected():
    for bad in ([0.5, 0.5, 0.5], [np.nan, 0.5, 0.5], [1.2, -0.1, -0.1]):
        with pytest.raises(ValueError, match="invalid"):
            assert_probabilities(np.array([bad]), "bad")


def test_comparison_marks_pending_components_instead_of_inventing_numbers(matches, forecasts):
    result = compare(matches, forecasts, 2021, has_rps=False)
    table = result.table()
    assert list(table.index) == list(LABELS.values())
    assert (table["RPS"] == PENDING).all()
    assert (table.loc[["Dixon-Coles", "De-vigged Closing Odds"]] == PENDING).all().all()
    assert float(table.loc["Naive Baseline", "Log-Loss"]) > 0
    assert len(result.evaluated) == (matches["season"] == 2021).sum()


def test_pending_probe_only_swallows_not_implemented():
    def stub():
        raise NotImplementedError

    def buggy():
        raise KeyError("bug")

    assert not pending.is_implemented(stub)
    assert pending.is_implemented(lambda: 1.0)
    with pytest.raises(KeyError):
        pending.is_implemented(buggy)


def test_reliability_bins_and_figures(matches, forecasts, tmp_path):
    predicted = np.repeat([0.25, 0.75], 40)
    occurred = np.tile([True, False, False, False], 20)
    bins = reliability_bins(predicted, occurred)
    assert bins["y"].tolist() == [0.25, 0.25]
    assert ((bins["low"] < bins["y"]) & (bins["y"] < bins["high"])).all()

    result = compare(matches, forecasts, 2020, has_rps=False)
    outcomes = encode_outcomes(matches["result"].to_numpy()[result.evaluated])
    shown = {name: probs[result.evaluated] for name, probs in forecasts.items()}
    plot_reliability(shown, outcomes, tmp_path / "a.png")
    plot_by_season(result.by_season("Log-Loss"), "Log-Loss", tmp_path / "b.png")
    assert all((tmp_path / name).stat().st_size > 10_000 for name in ("a.png", "b.png"))
