"""Cached downloads and a persistent record of where each source came from."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.config import RAW_DIR

LOGGER = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-pipeline)"}
TIMEOUT = (8, 60)  # connect, read


class SourceUnavailable(RuntimeError):
    """Raised when a remote source cannot supply usable data."""


def fetch_bytes(url: str, headers: dict[str, str] | None = None) -> bytes:
    """GET a URL, turning any network or HTTP failure into SourceUnavailable."""
    try:
        response = requests.get(url, headers=HEADERS | (headers or {}), timeout=TIMEOUT)
        response.raise_for_status()
    except requests.RequestException as error:
        raise SourceUnavailable(f"{url}: {type(error).__name__}") from error
    return response.content


def cached_download(url: str, destination: Path, refresh: bool = False) -> Path:
    """Download once; later calls reuse the file unless ``refresh`` is set."""
    if destination.exists() and not refresh:
        return destination
    LOGGER.info("Downloading %s", url)
    write_atomic(destination, fetch_bytes(url))
    return destination


def write_atomic(destination: Path, payload: bytes) -> None:
    """Write via a temporary file so an interrupted run never leaves half a cache."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)


def record_source(name: str, used: str, note: str, raw_dir: Path = RAW_DIR) -> None:
    """Persist which provider served a source, so fallbacks are never silent."""
    path = raw_dir / "provenance.json"
    records = read_provenance(raw_dir)
    records[name] = {
        "used": used,
        "note": note,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_atomic(path, json.dumps(records, indent=2).encode("utf-8"))


def read_provenance(raw_dir: Path = RAW_DIR) -> dict[str, dict[str, str]]:
    path = raw_dir / "provenance.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}
