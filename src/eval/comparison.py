"""Score every forecaster on exactly the same out-of-sample matches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import season_label
from src.eval.metrics import brier_score, encode_outcomes, log_loss, ranked_probability_score
from src.eval.walkforward import DC, NAIVE, STACK

MARKET = "market"
LABELS = {
    NAIVE: "Naive Baseline",
    DC: "Dixon-Coles",
    STACK: "Stacked Meta-Model",
    MARKET: "De-vigged Closing Odds",
}
PENDING = "TODO"


@dataclass(frozen=True)
class Comparison:
    """Per-match scores (long format) and the rows they cover."""

    scores: pd.DataFrame
    evaluated: NDArray[np.int64]
    has_rps: bool

    def table(self) -> pd.DataFrame:
        """Mean score per model. Unimplemented components read 'TODO', never a number."""
        means = self.scores.groupby("model")[self._metrics()].mean()
        table = means.reindex(LABELS).map(lambda x: PENDING if pd.isna(x) else f"{x:.4f}")
        if not self.has_rps:
            table["RPS"] = [PENDING] * len(table)
        table.index = pd.Index(LABELS.values(), name="Model")
        return table[["Log-Loss", "RPS", "Brier"]]

    def by_season(self, metric: str) -> pd.DataFrame:
        table = self.scores.pivot_table(index="season", columns="model", values=metric)
        table.index = table.index.map(season_label)
        return table[[name for name in LABELS if name in table]]

    def _metrics(self) -> list[str]:
        return ["Log-Loss", "Brier", *(["RPS"] if self.has_rps else [])]


def compare(
    matches: pd.DataFrame,
    forecasts: dict[str, NDArray[np.float64]],
    first_season: int,
    has_rps: bool,
) -> Comparison:
    """Score models on the common set of matches where all of them have a forecast."""
    shown = {name: probs for name, probs in forecasts.items() if name in LABELS}
    in_window = (matches["season"] >= first_season).to_numpy()
    complete = np.logical_and.reduce([np.isfinite(p).all(axis=1) for p in shown.values()])
    rows = np.flatnonzero(in_window & complete)
    outcomes = encode_outcomes(matches["result"].to_numpy()[rows])
    frames = []
    for name, probs in shown.items():
        assert_probabilities(probs[rows], name)
        frame = pd.DataFrame(
            {
                "model": name,
                "season": matches["season"].to_numpy()[rows],
                "Log-Loss": log_loss(probs[rows], outcomes),
                "Brier": brier_score(probs[rows], outcomes),
            }
        )
        if has_rps:
            frame["RPS"] = ranked_probability_score(probs[rows], outcomes)
        frames.append(frame)
    return Comparison(pd.concat(frames, ignore_index=True), rows, has_rps)


def assert_probabilities(probs: NDArray[np.float64], name: str) -> None:
    valid = np.isfinite(probs).all() and (probs >= 0).all()
    if not valid or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"{name}: probabilities are invalid or do not sum to 1")
