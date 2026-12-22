"""Structured mismatch audit, produced before any modelling starts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ELO_STALE_DAYS, MATCHES_PER_SEASON, season_label
from src.data.canonical import KEYS, JoinResult
from src.data.teams import unknown_teams

BLOCKER, WARNING, INFO, OK = "BLOCKER", "WARNING", "INFO", "OK"
MAX_EXAMPLES = 4


class DataIntegrityError(RuntimeError):
    """Raised when the sources cannot be reconciled."""


@dataclass(frozen=True)
class Check:
    name: str
    count: int
    severity: str
    detail: str


@dataclass(frozen=True)
class AuditReport:
    coverage: pd.DataFrame
    checks: list[Check]
    provenance: dict[str, dict[str, str]]

    def blockers(self) -> list[Check]:
        return [check for check in self.checks if check.severity == BLOCKER]

    def raise_on_blockers(self) -> None:
        if self.blockers():
            names = ", ".join(check.name for check in self.blockers())
            raise DataIntegrityError(f"Unreconciled data: {names}. See the audit report.")

    def to_text(self) -> str:
        width = max(len(check.name) for check in self.checks)
        lines = ["", "MISMATCH AUDIT", "=" * 78, "", "Sources"]
        for name, record in self.provenance.items():
            lines.append(f"  {name:<18}{record['used']}")
            lines.append(f"  {'':<18}({record['note']})")
        lines += ["", "Coverage by season", _indent(self.coverage.to_string(index=False)), ""]
        lines.append("Checks")
        for check in self.checks:
            lines.append(f"  {check.severity:<8}{check.name:<{width}}  {check.count:>5}  {check.detail}")
        return "\n".join([*lines, "=" * 78])

    def to_markdown(self) -> str:
        lines = ["# Mismatch audit", "", "## Sources", "", "| Source | Used | Note |", "|---|---|---|"]
        lines += [f"| {k} | {v['used']} | {v['note']} |" for k, v in self.provenance.items()]
        columns = list(self.coverage.columns)
        lines += ["", "## Coverage by season", "", f"| {' | '.join(columns)} |"]
        lines.append("|" + "---|" * len(columns))
        lines += [f"| {' | '.join(map(str, row))} |" for row in self.coverage.to_numpy()]
        lines += ["", "## Checks", "", "| Severity | Check | Count | Detail |", "|---|---|---:|---|"]
        lines += [f"| {c.severity} | {c.name} | {c.count} | {c.detail} |" for c in self.checks]
        return "\n".join(lines) + "\n"


def run_audit(
    results: pd.DataFrame,
    xg: pd.DataFrame,
    joined: JoinResult,
    provenance: dict[str, dict[str, str]],
    in_progress: bool = False,
) -> AuditReport:
    """Compare the raw sources with the joined table and list every discrepancy.

    ``in_progress`` relaxes the two checks that a running season cannot meet: it has fewer
    matches, and one source may publish a result a day or two before the other.
    """
    matches = joined.matches
    checks = [
        *_structure_checks(results, xg, joined, in_progress),
        *_agreement_checks(matches),
        *_completeness_checks(matches),
        _rescheduled_check(matches),
    ]
    return AuditReport(_coverage(results, xg, matches), checks, provenance)


def _structure_checks(
    results: pd.DataFrame, xg: pd.DataFrame, joined: JoinResult, in_progress: bool
) -> list[Check]:
    canonical = set(results["home_team"]) | set(results["away_team"])
    unknown = unknown_teams(pd.concat([xg["home_team"], xg["away_team"]]), canonical)
    season_sizes = results.groupby("season").size()
    incomplete = season_sizes[season_sizes != MATCHES_PER_SEASON]
    lost = len(results) - len(joined.matches)
    duplicated_results = results[results.duplicated(KEYS)]
    duplicated_xg = xg[xg.duplicated(KEYS)]
    return [
        _check("Incomplete seasons", len(incomplete), INFO if in_progress else BLOCKER, str(incomplete.to_dict())),
        _check("Unmapped xG team names", len(unknown), BLOCKER, ", ".join(unknown)),
        _check("Duplicate fixtures (results)", len(duplicated_results), BLOCKER, _examples(duplicated_results)),
        _check("Duplicate fixtures (xG)", len(duplicated_xg), BLOCKER, _examples(duplicated_xg)),
        _check("Results without xG", len(joined.results_without_xg), WARNING, _examples(joined.results_without_xg)),
        _check("xG rows without a result", len(joined.xg_without_results), WARNING if in_progress else BLOCKER, _examples(joined.xg_without_results)),
        _check("Rows gained or lost in join", abs(lost), BLOCKER, f"{len(results)} in, {len(joined.matches)} out"),
    ]  # fmt: skip


def _agreement_checks(matches: pd.DataFrame) -> list[Check]:
    has_xg = matches["xg_home_goals"].notna()
    score_differs = has_xg & (
        (matches["home_goals"] != matches["xg_home_goals"])
        | (matches["away_goals"] != matches["xg_away_goals"])
    )
    gap = matches["kickoff"].dt.tz_localize(None).dt.normalize() - matches["xg_kickoff"].dt.normalize()
    date_differs = gap.abs() > pd.Timedelta(days=1)
    outcome = np.sign(matches["home_goals"] - matches["away_goals"]).map({1: "H", 0: "D", -1: "A"})
    result_wrong = outcome != matches["result"]
    return [
        _check("Result code contradicts score", result_wrong.sum(), BLOCKER, _examples(matches[result_wrong])),
        _check("Scores differ between sources", score_differs.sum(), WARNING, _examples(matches[score_differs])),
        _check("Dates differ by > 1 day", date_differs.sum(), WARNING, _examples(matches[date_differs])),
    ]


def _completeness_checks(matches: pd.DataFrame) -> list[Check]:
    no_pinnacle = matches["close_source"] == "bet365"
    no_odds = matches["close_source"] == "missing"
    no_elo = matches[["elo_home", "elo_away"]].isna().any(axis=1)
    stale = matches[["elo_age_home", "elo_age_away"]].max(axis=1) > ELO_STALE_DAYS
    other_xg = matches["xg_source"] == "fpl_core_rescaled"
    return [
        _check("No Pinnacle close, Bet365 used", no_pinnacle.sum(), WARNING, _span(matches[no_pinnacle])),
        _check("No closing odds at all", no_odds.sum(), WARNING, _examples(matches[no_odds])),
        _check("Missing Club Elo", no_elo.sum(), BLOCKER, _examples(matches[no_elo])),
        _check(f"Elo snapshot older than {ELO_STALE_DAYS}d", stale.sum(), WARNING, _span(matches[stale])),
        _check("xG from a different provider", other_xg.sum(), WARNING, _span(matches[other_xg])),
    ]


def _rescheduled_check(matches: pd.DataFrame) -> Check:
    """Flag fixtures whose teams had played different numbers of games (by 2+)."""
    sides = pd.concat(
        [
            matches[["season", "kickoff", f"{side}_team"]].set_axis(["season", "kickoff", "team"], axis=1)
            for side in ("home", "away")
        ],
        keys=["home", "away"],
    ).sort_values("kickoff")
    played = sides.groupby(["season", "team"]).cumcount()
    uneven = (played.loc["home"] - played.loc["away"]).abs() >= 2
    uneven = uneven.reindex(matches.index)
    return _check("Suspected postponed/rescheduled", uneven.sum(), INFO, _examples(matches[uneven]))


def _coverage(results: pd.DataFrame, xg: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    grouped = matches.groupby("season")
    table = pd.DataFrame(
        {
            "Results": results.groupby("season").size(),
            "xG rows": xg.groupby("season").size(),
            "Joined": grouped.size(),
            "Pinnacle": grouped["close_source"].agg(lambda s: (s == "pinnacle").sum()),
            "Bet365": grouped["bet365_home"].count(),
            "Elo": grouped["elo_home"].count(),
            "Oldest Elo (d)": grouped["elo_age_home"].max().astype("Int64"),
        }
    ).reset_index(names="Season")
    table["Season"] = table["Season"].map(season_label)
    return table


def _check(name: str, count: int, severity: str, detail: str) -> Check:
    count = int(count)
    return Check(name, count, severity if count else OK, detail if count else "")


def _examples(rows: pd.DataFrame) -> str:
    shown = [
        f"{season_label(int(row.season))} {row.home_team} v {row.away_team}"
        for row in rows.head(MAX_EXAMPLES).itertuples()
    ]
    extra = len(rows) - len(shown)
    return "; ".join(shown) + (f"; +{extra} more" if extra > 0 else "")


def _span(rows: pd.DataFrame) -> str:
    if rows.empty:
        return ""
    return f"{rows['kickoff'].min():%d %b %Y} to {rows['kickoff'].max():%d %b %Y}"


def _indent(text: str) -> str:
    return "\n".join("  " + line for line in text.splitlines())
