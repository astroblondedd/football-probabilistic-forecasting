"""Score the ledger for the Track Record tab.

Live rows come from the ledger. The preview rows come from the walk-forward back-test.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.eval.market import devig_closing_odds
from src.eval.metrics import brier_score, log_loss, ranked_probability_score

LOGGER = logging.getLogger(__name__)
PREVIEW_FILE = Path(__file__).parent / "preview_data" / "track_record.json"
N_BINS = 10
Scores = NDArray[np.float64]


def track_record(ledger_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Live ledger when anything has been graded, otherwise the labelled back-test preview."""
    graded = [row for row in ledger_rows if row["graded_at"] is not None]
    waiting = [_public(row) for row in ledger_rows if row["graded_at"] is None]
    if graded:
        return {"mode": "live", "label": "Locked before kickoff", "locked": waiting, **score(graded)}
    preview = json.loads(PREVIEW_FILE.read_text("utf-8"))
    return {"mode": "preview", "label": preview["label"], "locked": waiting, **score(preview["rows"])}


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    probabilities = np.array([[row["p_home"], row["p_draw"], row["p_away"]] for row in rows], dtype=float)
    outcomes = np.array([_outcome(row) for row in rows], dtype=np.int64)
    market = _attempt(lambda: devig_closing_odds(_closing_odds(rows)))
    even = np.full_like(probabilities, 1 / 3)
    model_scores = _all_scores(probabilities, outcomes)
    market_scores = _all_scores(market, outcomes)
    pending = {
        "ranked_probability_score": model_scores["rps"] is None,
        "devig_closing_odds": market is None,
    }
    return {
        "matches": len(rows),
        "summary": [
            {"name": "Model", **_means(model_scores)},
            {"name": "Closing odds", **_means(market_scores)},
            {"name": "Even thirds", **_means(_all_scores(even, outcomes))},
        ],
        "market_matches": None if market is None else int(np.isfinite(market).all(axis=1).sum()),
        "pending": [name for name, missing in pending.items() if missing],
        "cumulative": _cumulative(rows, model_scores, market_scores),
        "calibration": calibration(probabilities, outcomes),
        "history": _history(rows, model_scores)[::-1],
    }


def _attempt(compute: Callable[[], Scores]) -> Scores | None:
    try:
        return compute()
    except NotImplementedError:
        return None
    except Exception:  # a bug in a learning component must not take the page down
        LOGGER.exception("A scoring component failed; its numbers are left out")
        return None


def _all_scores(probabilities: Scores | None, outcomes: NDArray[np.int64]) -> dict[str, Scores | None]:
    """Per-match scores; matches without a forecast (no closing odds) are NaN."""
    if probabilities is None:
        return dict.fromkeys(("log_loss", "brier", "rps"))
    usable = np.isfinite(probabilities).all(axis=1)

    def fill(metric: Callable[[Scores, NDArray[np.int64]], Scores]) -> Scores | None:
        values = _attempt(lambda: metric(probabilities[usable], outcomes[usable]))
        if values is None:
            return None
        full = np.full(len(outcomes), np.nan)
        full[usable] = values
        return full

    return {"log_loss": fill(log_loss), "brier": fill(brier_score), "rps": fill(ranked_probability_score)}


def _means(scores: dict[str, Scores | None]) -> dict[str, float | None]:
    return {name: _mean(values) for name, values in scores.items()}


def _mean(values: Scores | None) -> float | None:
    return None if values is None or np.isnan(values).all() else float(np.nanmean(values))


def _running_mean(values: Scores | None) -> list[float | None]:
    if values is None:
        return []
    seen = np.cumsum(np.isfinite(values))
    total = np.nancumsum(values)
    return [float(t / n) if n else None for t, n in zip(total, seen, strict=True)]


def _cumulative(rows: list[dict], model: dict[str, Scores | None], market: dict[str, Scores | None]) -> list[dict]:
    """Running averages after each match."""
    points = [{"match": number, "kickoff": row["kickoff"]} for number, row in enumerate(rows, start=1)]
    for metric in ("log_loss", "rps"):
        for name, scores in (("model", model), ("market", market)):
            for point, value in zip(points, _running_mean(scores[metric]), strict=False):
                point[f"{name}_{metric}"] = value
    return points


def calibration(probabilities: Scores, outcomes: NDArray[np.int64]) -> list[dict[str, float]]:
    """Forecast against observed frequency, pooling home, draw and away probabilities."""
    forecast = probabilities.ravel()
    happened = np.eye(3)[outcomes].ravel()
    bins = np.minimum((forecast * N_BINS).astype(int), N_BINS - 1)
    return [
        {"forecast": float(forecast[bins == b].mean()), "observed": float(happened[bins == b].mean()),
         "count": int((bins == b).sum())}
        for b in np.unique(bins)
    ]  # fmt: skip


def _history(rows: list[dict], scores: dict[str, Scores | None]) -> list[dict[str, Any]]:
    rps = scores["rps"]
    return [
        _public(row)
        | {
            "score": [row["home_goals"], row["away_goals"]],
            "outcome": ("home", "draw", "away")[_outcome(row)],
            "log_loss": float(scores["log_loss"][index]),
            "rps": None if rps is None else float(rps[index]),
        }
        for index, row in enumerate(rows)
    ]


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": row["match_key"], "kickoff": row["kickoff"], "home_team": row["home_team"],
        "away_team": row["away_team"], "locked_at": row["locked_at"], "model_version": row["model_version"],
        "probabilities": [row["p_home"], row["p_draw"], row["p_away"]],
        "closing_odds": [row["close_home"], row["close_draw"], row["close_away"]],
    }  # fmt: skip


def _closing_odds(rows: list[dict[str, Any]]) -> Scores:
    return np.array([[row["close_home"], row["close_draw"], row["close_away"]] for row in rows], dtype=float)


def _outcome(row: dict[str, Any]) -> int:
    return 1 - int(np.sign(row["home_goals"] - row["away_goals"]))
