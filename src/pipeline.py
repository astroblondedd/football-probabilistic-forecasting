"""End-to-end pipeline: ingest, audit, features, walk-forward, report."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src import pending
from src.config import (
    FIGURES_DIR,
    FIRST_EVAL_SEASON,
    MIN_TRAIN_MATCHWEEKS,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEASONS,
)
from src.data.audit import run_audit
from src.data.canonical import build_canonical
from src.data.clubelo import load_elo_snapshots
from src.data.fetch import read_provenance
from src.data.football_data import load_results
from src.data.understat import load_xg
from src.eval.comparison import MARKET, Comparison, compare
from src.eval.fallback_splits import season_block_splits
from src.eval.market import devig_closing_odds
from src.eval.metrics import encode_outcomes, log_loss
from src.eval.plots import plot_by_season, plot_reliability
from src.eval.splits import Split, walk_forward_splits
from src.eval.walkforward import GBM, STACK, STACK_RAW, run_walk_forward
from src.features.build import build_features

LOGGER = logging.getLogger(__name__)
FALLBACK_NOTES = {
    pending.DIXON_COLES: "Dixon-Coles row pending; the stack uses LightGBM and Elo only",
    pending.SPLITS: "temporary season-block splitter in use (yearly refits)",
    pending.RPS: "RPS column pending; the season chart shows log-loss",
    pending.DEVIG: "closing-odds row pending",
}


def run_pipeline(refresh: bool = False) -> Comparison:
    """Run everything, print the reports and write all artefacts."""
    matches = prepare_matches(refresh)
    features = build_features(matches)
    ready = pending.implemented_components()
    _print_pending(ready)

    LOGGER.info("Running walk-forward evaluation...")
    forecasts = run_walk_forward(
        matches, features, choose_splits(matches, ready[pending.SPLITS]), ready[pending.DIXON_COLES]
    )
    if ready[pending.DEVIG]:
        odds = matches[["close_home", "close_draw", "close_away"]].to_numpy(np.float64)
        forecasts[MARKET] = devig_closing_odds(odds)
    comparison = compare(matches, forecasts, FIRST_EVAL_SEASON, ready[pending.RPS])
    write_reports(matches, forecasts, comparison)
    print_summary(matches, forecasts, comparison)
    return comparison


def prepare_matches(refresh: bool) -> pd.DataFrame:
    """Load and join the sources, print the audit, then save the canonical table."""
    results = load_results(SEASONS, refresh)
    xg = load_xg(SEASONS, refresh)
    snapshots = load_elo_snapshots(set(results["home_team"]), refresh)
    joined = build_canonical(results, xg, snapshots)
    report = run_audit(results, xg, joined, read_provenance())
    print(report.to_text())
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "mismatch_audit.md").write_text(report.to_markdown(), encoding="utf-8")
    report.raise_on_blockers()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joined.matches.to_parquet(PROCESSED_DIR / "matches.parquet", index=False)
    return joined.matches


def choose_splits(matches: pd.DataFrame, user_splits_ready: bool) -> Iterable[Split]:
    if user_splits_ready:
        return walk_forward_splits(matches["kickoff"], matches["matchweek"], MIN_TRAIN_MATCHWEEKS)
    return season_block_splits(matches["season"])


def write_reports(
    matches: pd.DataFrame, forecasts: dict[str, NDArray[np.float64]], comparison: Comparison
) -> None:
    """Save predictions, the comparison table and both figures."""
    identity = matches[["season", "kickoff", "home_team", "away_team", "result", "close_source"]]
    probabilities = {
        f"{name}_{side}": probs[:, code]
        for name, probs in forecasts.items()
        for code, side in enumerate(("home", "draw", "away"))
    }
    # Burn-in rows are kept: the live stack must train on the same rows as the evaluated one.
    has_base_forecasts = np.isfinite(forecasts[GBM]).all(axis=1)
    predictions = identity.assign(**probabilities)[has_base_forecasts]
    predictions.to_parquet(PROCESSED_DIR / "predictions.parquet", index=False)
    comparison.table().to_csv(REPORTS_DIR / "comparison.csv")

    rows = comparison.evaluated
    outcomes = encode_outcomes(matches["result"].to_numpy()[rows])
    evaluated = {name: probs[rows] for name, probs in forecasts.items()}
    plot_reliability(evaluated, outcomes, FIGURES_DIR / "calibration_reliability.png")
    metric, filename = ("RPS", "season_rps.png") if comparison.has_rps else ("Log-Loss", "season_log_loss.png")
    plot_by_season(comparison.by_season(metric), metric, FIGURES_DIR / filename)


def print_summary(
    matches: pd.DataFrame, forecasts: dict[str, NDArray[np.float64]], comparison: Comparison
) -> None:
    rows = comparison.evaluated
    outcomes = encode_outcomes(matches["result"].to_numpy()[rows])
    before, after = (log_loss(forecasts[name][rows], outcomes).mean() for name in (STACK_RAW, STACK))
    span = matches["kickoff"].iloc[rows]
    print(f"\nOUT-OF-SAMPLE COMPARISON   {len(rows):,} matches, {span.min():%b %Y} to {span.max():%b %Y}")
    print("=" * 78)
    print(comparison.table().to_string())
    print("=" * 78)
    print("Lower is better on every metric. All rows score the same matches.")
    print(f"Temperature scaling moved stack log-loss from {before:.4f} to {after:.4f}.")
    print(f"Figures: {FIGURES_DIR}\n")


def _print_pending(ready: dict[str, bool]) -> None:
    waiting = [name for name, done in ready.items() if not done]
    if waiting:
        print("\nPENDING TODO(USER) COMPONENTS")
        for name in waiting:
            print(f"  {name}: {FALLBACK_NOTES[name]}")
