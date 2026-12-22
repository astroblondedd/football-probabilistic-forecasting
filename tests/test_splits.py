"""Specification tests for walk_forward_splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval.splits import walk_forward_splits


def schedule(weeks: int = 6, per_week: int = 4) -> pd.DataFrame:
    """Saturday 15:00 fixtures, plus the last match of each week on Sunday."""
    start = pd.Timestamp("2024-08-17 15:00", tz="UTC")
    rows = [
        (start + pd.Timedelta(days=7 * week + (match == per_week - 1)), week + 1)
        for week in range(weeks)
        for match in range(per_week)
    ]
    return pd.DataFrame(rows, columns=["kickoff", "matchweek"])


def folds(frame: pd.DataFrame, burn_in: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(walk_forward_splits(frame["kickoff"], frame["matchweek"], burn_in))


def test_expanding_window_on_a_regular_schedule():
    result = folds(schedule())
    assert len(result) == 4
    for number, (train, test) in enumerate(result):
        np.testing.assert_array_equal(train, np.arange(4 * (number + 2)))
        np.testing.assert_array_equal(test, np.arange(4) + 4 * (number + 2))


def test_every_match_after_burn_in_is_tested_exactly_once():
    tested = np.concatenate([test for _, test in folds(schedule())])
    np.testing.assert_array_equal(np.sort(tested), np.arange(8, 24))


def test_training_always_precedes_the_first_test_kickoff():
    frame = schedule()
    for train, test in folds(frame):
        assert frame["kickoff"].iloc[train].max() < frame["kickoff"].iloc[test].min()


def test_postponed_match_does_not_leak_through_its_label():
    frame = schedule()
    frame.loc[0, "kickoff"] = pd.Timestamp("2024-09-18 19:00", tz="UTC")  # week 1, played after week 5
    by_week = {frame["matchweek"].iloc[test[0]]: train for train, test in folds(frame)}
    assert all(0 not in by_week[week] for week in (3, 4, 5))
    assert 0 in by_week[6]


def test_postponed_test_match_does_not_extend_training():
    frame = schedule()
    frame.loc[8, "kickoff"] = pd.Timestamp("2024-09-18 19:00", tz="UTC")  # week 3, played after week 5
    train, test = folds(frame)[0]
    np.testing.assert_array_equal(test, [8, 9, 10, 11])
    np.testing.assert_array_equal(train, np.arange(8))


def test_simultaneous_kickoff_is_excluded_from_training():
    frame = schedule()
    frame.loc[7, "kickoff"] = frame.loc[8, "kickoff"]
    train, _ = folds(frame)[0]
    assert 7 not in train


def test_unsorted_input_with_duplicate_index_returns_sorted_positions():
    shuffled = schedule().sample(frac=1, random_state=4)
    shuffled.index = [0] * len(shuffled)
    result = folds(shuffled)
    assert len(result) == 4
    for train, test in result:
        assert (np.diff(train) > 0).all() and (np.diff(test) > 0).all()
        assert shuffled["matchweek"].iloc[train].max() < shuffled["matchweek"].iloc[test].min()


def test_labels_need_not_be_contiguous():
    frame = schedule()
    frame["matchweek"] *= 10
    assert len(folds(frame)) == 4


@pytest.mark.parametrize("burn_in", [6, 7])
def test_too_few_weeks_yields_nothing(burn_in):
    assert folds(schedule(), burn_in) == []


def test_fold_with_empty_training_set_is_skipped():
    frame = schedule(weeks=2)
    frame.loc[frame["matchweek"] == 1, "kickoff"] += pd.Timedelta(days=60)
    assert folds(frame, burn_in=1) == []


def test_invalid_inputs_raise():
    frame = schedule()
    missing = frame["kickoff"].copy()
    missing.iloc[3] = pd.NaT
    for kickoff, week, burn_in in (
        (frame["kickoff"], frame["matchweek"], 0),
        (frame["kickoff"].iloc[:-1], frame["matchweek"], 2),
        (missing, frame["matchweek"], 2),
    ):
        with pytest.raises(ValueError):
            list(walk_forward_splits(kickoff, week, burn_in))
