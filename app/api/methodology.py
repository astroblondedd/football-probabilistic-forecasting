"""Facts for the Methodology tab that change as the project does."""

from __future__ import annotations

import csv
from functools import lru_cache
from typing import Any

from src.config import REPORTS_DIR
from src.models.live_engine import live_inplay_probabilities
from src.pending import DEVIG, DIXON_COLES, RPS, SPLITS, implemented_components, is_implemented


@lru_cache
def methodology() -> dict[str, Any]:
    """Which components are finished, and the last back-test table."""
    ready = implemented_components()
    live = is_implemented(lambda: live_inplay_probabilities(1.4, 1.1, 0.0, 0, 0, 0, 0, None))
    components = {
        "dixon_coles": ready[DIXON_COLES], "walk_forward_splits": ready[SPLITS], "rps": ready[RPS],
        "devig": ready[DEVIG], "in_play": live,
    }  # fmt: skip
    return {"components": components, "backtest": _backtest()}


def _backtest() -> list[dict[str, Any]]:
    path = REPORTS_DIR / "comparison.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return [
            {"model": row["Model"], "log_loss": _number(row["Log-Loss"]), "rps": _number(row["RPS"]),
             "brier": _number(row["Brier"])}
            for row in csv.DictReader(file)
        ]  # fmt: skip


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:  # "TODO" while a component is pending
        return None
