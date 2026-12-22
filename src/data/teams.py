"""Team-name reconciliation. Football-Data.co.uk names are canonical."""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

UNDERSTAT_TO_CANONICAL = {
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves",
}
CLUBELO_TO_CANONICAL = {"Forest": "Nott'm Forest", "Nottm Forest": "Nott'm Forest"}
FPL_TO_CANONICAL = {
    "Coventry City": "Coventry",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
}

# Every Premier League club since 2019-20 with the other names providers use for it.
# Case, accents, punctuation and "FC"/"AFC" are ignored when matching.
CLUB_ALIASES: dict[str, tuple[str, ...]] = {
    "Arsenal": (),
    "Aston Villa": (),
    "Bournemouth": (),
    "Brentford": (),
    "Brighton": ("Brighton and Hove Albion", "Brighton Hove Albion"),
    "Burnley": (),
    "Chelsea": (),
    "Coventry": ("Coventry City",),
    "Crystal Palace": (),
    "Everton": (),
    "Fulham": (),
    "Hull": ("Hull City",),
    "Ipswich": ("Ipswich Town",),
    "Leeds": ("Leeds United", "Leeds Utd"),
    "Leicester": ("Leicester City",),
    "Liverpool": (),
    "Luton": ("Luton Town",),
    "Man City": ("Manchester City",),
    "Man United": ("Manchester United", "Man Utd", "Manchester Utd"),
    "Newcastle": ("Newcastle United", "Newcastle Utd"),
    "Norwich": ("Norwich City",),
    "Nott'm Forest": ("Nottingham Forest", "Nottm Forest", "Forest"),
    "Sheffield United": ("Sheffield Utd",),
    "Southampton": (),
    "Sunderland": (),
    "Tottenham": ("Tottenham Hotspur", "Spurs"),
    "Watford": (),
    "West Brom": ("West Bromwich Albion",),
    "West Ham": ("West Ham United", "West Ham Utd"),
    "Wolves": ("Wolverhampton Wanderers", "Wolverhampton"),
}


def _normalise(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    words = re.sub(r"[^a-z0-9 ]", "", plain.replace("&", " and ").replace("-", " ")).split()
    return " ".join(word for word in words if word not in ("fc", "afc"))


_LOOKUP = {
    _normalise(name): canonical for canonical, aliases in CLUB_ALIASES.items() for name in (canonical, *aliases)
}


def canonical_name(name: str) -> str:
    """Canonical club name. Unknown names pass through unchanged so callers can report them."""
    return _LOOKUP.get(_normalise(name), name.strip())


def to_canonical(names: pd.Series, mapping: dict[str, str]) -> pd.Series:
    """Apply a source mapping. Unmapped names pass through and surface in the audit."""
    return names.astype("string").str.strip().replace(mapping)


def unknown_teams(names: pd.Series, canonical: set[str]) -> list[str]:
    """Names that remain outside the canonical set after mapping."""
    return sorted(set(names.dropna()) - canonical)
