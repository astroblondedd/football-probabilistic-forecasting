"""Publication-ready figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import PercentFormatter
from numpy.typing import NDArray

from src.eval.comparison import LABELS, MARKET
from src.eval.walkforward import DC, NAIVE, STACK

INK, MUTED, GRID, BASELINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Models carry colour; the two reference forecasters stay neutral.
STYLE = {
    NAIVE: {"color": "#9a9a9a", "marker": "D", "linestyle": ":"},
    DC: {"color": "#257de0", "marker": "o", "linestyle": "-"},
    STACK: {"color": "#f47230", "marker": "s", "linestyle": "-"},
    MARKET: {"color": INK, "marker": "^", "linestyle": "--"},
}
RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": BASELINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.dpi": 200,
}
N_BINS = 10
MIN_BIN_COUNT = 20


def reliability_bins(predicted: NDArray[np.float64], occurred: NDArray[np.bool_]) -> pd.DataFrame:
    """Mean forecast, observed frequency and 95% Wilson interval per 10-point bin."""
    bins = np.minimum((predicted * N_BINS).astype(int), N_BINS - 1)
    table = pd.DataFrame({"bin": bins, "p": predicted, "y": occurred.astype(float)})
    out = table.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    out = out[out["n"] >= MIN_BIN_COUNT]
    z = 1.96
    scale = 1 + z**2 / out["n"]
    centre = (out["y"] + z**2 / (2 * out["n"])) / scale
    half = z * np.sqrt(out["y"] * (1 - out["y"]) / out["n"] + z**2 / (4 * out["n"] ** 2)) / scale
    return out.assign(low=centre - half, high=centre + half)


def plot_reliability(
    forecasts: dict[str, NDArray[np.float64]], outcomes: NDArray[np.int64], path: Path
) -> None:
    """One panel per outcome, all forecasters overlaid."""
    shown = [name for name in LABELS if name in forecasts]
    with plt.rc_context(RC):
        figure, axes = plt.subplots(1, 3, figsize=(13, 5.4), sharex=True, sharey=True)
        for code, (axis, title) in enumerate(zip(axes, ("Home win", "Draw", "Away win"), strict=True)):
            axis.plot([0, 1], [0, 1], color=BASELINE, linewidth=1.2, zorder=1)
            for name in shown:
                _draw_curve(axis, reliability_bins(forecasts[name][:, code], outcomes == code), name)
            axis.set_title(title, loc="left", fontweight="semibold", fontsize=12)
            axis.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Forecast probability")
            axis.xaxis.set_major_formatter(PercentFormatter(1.0))
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axes[0].set_ylabel("Observed frequency")
        subtitle = (
            f"{len(outcomes):,} out-of-sample matches. Points are 10-point forecast bins with at "
            f"least {MIN_BIN_COUNT} matches; bars are 95% intervals. The diagonal is perfect calibration."
        )
        _finish(figure, "Calibration of 1X2 forecasts", subtitle, path)


def _draw_curve(axis: Axes, bins: pd.DataFrame, name: str) -> None:
    style = STYLE[name]
    error = np.clip([bins["y"] - bins["low"], bins["high"] - bins["y"]], 0, None)
    axis.errorbar(bins["p"], bins["y"], yerr=error, fmt="none", ecolor=style["color"], elinewidth=1, alpha=0.35)
    axis.plot(bins["p"], bins["y"], label=LABELS[name], linewidth=2, markersize=7,
              markeredgecolor="white", markeredgewidth=1, **style)  # fmt: skip


def plot_by_season(table: pd.DataFrame, metric: str, path: Path) -> None:
    """Mean score per season, one line per forecaster, labelled at the right edge."""
    with plt.rc_context(RC):
        figure, axis = plt.subplots(figsize=(10.5, 5.8))
        positions = np.arange(len(table))
        for name in table.columns:
            axis.plot(positions, table[name], label=LABELS[name], linewidth=2, markersize=8,
                      markeredgecolor="white", markeredgewidth=1.2, **STYLE[name])  # fmt: skip
        _label_ends(axis, table)
        axis.set_xticks(positions, table.index)
        axis.set_xlim(-0.25, len(table) - 0.45)
        axis.grid(axis="x", visible=False)
        axis.set_ylabel(f"Mean {metric} (lower is better)")
        subtitle = "Out-of-sample mean per match. The vertical axis does not start at zero."
        _finish(figure, f"{metric} by season", subtitle, path)


def _label_ends(axis: Axes, table: pd.DataFrame) -> None:
    """Print final-season values, nudged apart so they never overlap."""
    low, high = axis.get_ylim()
    gap = (high - low) * 0.045
    last = table.iloc[-1].sort_values()
    position = -np.inf
    for value in last:
        position = max(value, position + gap)
        axis.text(len(table) - 0.88, position, f"{value:.3f}", va="center", fontsize=10, color=INK)


def _finish(figure: plt.Figure, title: str, subtitle: str, path: Path) -> None:
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.tight_layout(rect=(0, 0.07, 1, 0.88))
    figure.suptitle(title, x=0.02, y=0.975, ha="left", fontsize=16, fontweight="bold")
    figure.text(0.02, 0.895, subtitle, ha="left", color=MUTED, fontsize=10.5)
    figure.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False,
                  labelcolor=MUTED, handlelength=2.6)  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor="white")
    plt.close(figure)
