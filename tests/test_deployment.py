"""The lock schedule must reach every kickoff several times before it starts."""

from __future__ import annotations

import re
import subprocess
import sys

import pandas as pd
import pytest

from app.jobs import LOCK_WINDOW
from src.config import ROOT

WORKFLOW = (ROOT / ".github" / "workflows" / "matchday_cron.yml").read_text("utf-8")
# Boxing Day 2026 round, the other start times on the 2026-27 list, and a lunchtime match in
# British Summer Time (12:30 in London is 11:30 UTC).
KICKOFFS = [
    "2026-12-26 12:30", "2026-12-26 15:00", "2026-12-26 17:30", "2026-12-26 20:00",
    "2026-12-27 14:00", "2026-12-27 16:30", "2026-12-27 19:00", "2026-12-29 19:30",
    "2026-12-29 20:15", "2027-04-10 11:30",
]  # fmt: skip


def lock_runs(day: pd.Timestamp) -> list[pd.Timestamp]:
    """Start times on ``day`` of the schedule that the workflow maps to the lock job."""
    expression = re.search(r'"([^"]+)"\) job=lock', WORKFLOW).group(1)
    minutes, hours, *every_day = expression.split()
    assert every_day == ["*", "*", "*"]
    first, last = map(int, hours.split("-"))
    return [
        day + pd.Timedelta(hours=hour, minutes=int(minute))
        for hour in range(first, last + 1) for minute in minutes.split(",")
    ]  # fmt: skip


def test_every_schedule_is_mapped_to_a_job():
    scheduled = re.findall(r'- cron: "([^"]+)"', WORKFLOW)
    mapped = re.findall(r'"([^"]+)"\) job=\w+', WORKFLOW)
    assert len(scheduled) == 3 and sorted(scheduled) == sorted(mapped)


@pytest.mark.parametrize("kickoff", KICKOFFS)
def test_each_kickoff_gets_three_chances_to_be_locked(kickoff):
    start = pd.Timestamp(kickoff)
    eligible = [run for run in lock_runs(start.normalize()) if start - LOCK_WINDOW <= run < start]
    assert len(eligible) >= 3
    assert start - eligible[0] >= pd.Timedelta(minutes=30)


def test_web_app_starts_without_the_training_libraries():
    """The Vercel package leaves them out, so importing one would break the live site."""
    heavy = ("lightgbm", "sklearn", "matplotlib", "pyreadr")
    code = f"import sys; sys.modules.update(dict.fromkeys({heavy!r})); import app.api.main"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
