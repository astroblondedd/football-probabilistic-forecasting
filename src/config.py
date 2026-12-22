"""Project-wide paths and fixed hyperparameters.

Hyperparameters are set a priori, not tuned on the evaluation seasons.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# A season is identified by its starting year: 2019 means 2019-20.
SEASONS: tuple[int, ...] = tuple(range(2019, 2026))
MATCHES_PER_SEASON = 380
# Used for live forecasts only. The scored back-test stays on the completed SEASONS.
CURRENT_SEASON = 2026

# Seasons 1-2 are burn-in: base models need history, then the stacker and the
# temperature need out-of-fold predictions. Scoring starts in 2021-22.
FIRST_EVAL_SEASON = 2021

# Feature engineering
FORM_WINDOWS: tuple[int, ...] = (5, 15)
FORM_PRIOR_WEIGHT = 1.0  # pseudo-matches of causal league average
FORM_MAX_AGE_DAYS = 365  # ignore form from a previous top-flight spell
MAX_REST_DAYS = 21
CONGESTION_DAYS = 14

# Club Elo catch-up between published snapshots (Club Elo uses K = 20)
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 65.0
ELO_STALE_DAYS = 16

# Promoted clubs: how much of a stale second-tier rating survives into August. Predicting the
# 2021-2025 promotions from earlier ones only, 0.5 gave an RMSE of 47 Elo points, against 59
# for ignoring the old rating and 55 for trusting it fully.
PROMOTED_RATING_WEIGHT = 0.5
PROMOTED_STALE_DAYS = 90

# Dixon-Coles
DC_XI = 0.0019  # per day, half-life of about one year
DC_XG_WEIGHT = 0.6
DC_L2 = 3.0
DC_MAX_GOALS = 12

# Stored with every locked forecast. Change it whenever the forecasts of the stack change.
MODEL_VERSION = "v2.0-dc-lgbm-elo"
# A club without any earlier match has no Dixon-Coles strengths; the stack then runs without it.
MODEL_VERSION_NO_DC = "v2.0-lgbm-elo"

# Walk-forward
MIN_TRAIN_MATCHWEEKS = 20
MIN_META_ROWS = 150
MIN_TEMPERATURE_ROWS = 150
META_L2 = 10.0  # penalty strength of the stacking regression
SEED = 7


def season_label(season: int) -> str:
    """Format a starting year as a season, e.g. 2019 -> '2019-20'."""
    return f"{season}-{(season + 1) % 100:02d}"
