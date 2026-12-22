"""Errors shared by the light web process and the heavy forecasting code."""

from __future__ import annotations


class ForecastUnavailable(RuntimeError):
    """The engine cannot price this fixture; the message is safe to show."""
