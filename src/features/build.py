"""Assemble the match-level model matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FORM_WINDOWS
from src.features.fatigue import add_fatigue
from src.features.form import METRICS, add_form, team_match_table

TEAM_FEATURES = [
    *(f"form{window}_{metric}" for window in FORM_WINDOWS for metric in METRICS),
    "days_rest",
    "congestion_14d",
]
FEATURE_COLUMNS = [
    *(f"{side}_{name}" for side in ("home", "away") for name in TEAM_FEATURES),
    "elo_home",
    "elo_away",
    "elo_diff",
]


def build_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Pre-match features aligned to ``matches.index``. Bookmaker odds never enter."""
    table = add_fatigue(add_form(team_match_table(matches), FORM_WINDOWS))
    sides = [
        table[table["side"] == side].set_index("match_index")[TEAM_FEATURES].add_prefix(f"{side}_")
        for side in ("home", "away")
    ]
    features = pd.concat(sides, axis=1).reindex(matches.index)
    features["elo_home"] = matches["elo_home"]
    features["elo_away"] = matches["elo_away"]
    features["elo_diff"] = matches["elo_home"] - matches["elo_away"]
    features = features[FEATURE_COLUMNS]
    assert_finite(features)
    return features


def assert_finite(features: pd.DataFrame) -> None:
    """Fail loudly rather than pass NaN or infinity to a model."""
    bad = ~np.isfinite(features.to_numpy(dtype=float)).all(axis=0)
    if bad.any():
        raise ValueError(f"Non-finite model inputs: {list(features.columns[bad])}")
