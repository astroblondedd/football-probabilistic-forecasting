"""Cached payloads, kept in the database so a restart loses nothing.

With a remote database, reads are also held in memory for a few minutes. Otherwise the
poller would keep a serverless Postgres awake around the clock.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import text

from app.api.database import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, stored_at DOUBLE PRECISION NOT NULL);
CREATE TABLE IF NOT EXISTS requests (provider TEXT NOT NULL, at DOUBLE PRECISION NOT NULL, cost INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS requests_by_provider ON requests (provider, at);
CREATE TABLE IF NOT EXISTS blocks (
    provider TEXT PRIMARY KEY, until DOUBLE PRECISION NOT NULL, reason TEXT NOT NULL
)
"""
REMOTE_MEMORY_SECONDS = 300.0


@dataclass(frozen=True)
class CacheEntry:
    value: Any
    age: float


class Store:
    def __init__(self, database: Database | Path, now: Callable[[], float] = time.time) -> None:
        self.path = database if isinstance(database, Path) else None
        self.database = Database(database) if isinstance(database, Path) else database
        self.now = now
        self._memory_seconds = REMOTE_MEMORY_SECONDS if self.database.is_remote else 0.0
        self._memory: dict[str, tuple[float, tuple[str, float] | None]] = {}
        self.database.create(SCHEMA)

    def get(self, key: str) -> CacheEntry | None:
        row = self._read(key)
        return CacheEntry(json.loads(row[0]), self.now() - row[1]) if row else None

    def _read(self, key: str) -> tuple[str, float] | None:
        read_at, row = self._memory.get(key, (float("-inf"), None))
        if self.now() - read_at < self._memory_seconds:
            return row
        with self.database.transaction() as connection:
            found = connection.execute(text("SELECT value, stored_at FROM cache WHERE key = :key"), {"key": key}).first()
        row = (found[0], found[1]) if found else None
        self._remember(key, row)
        return row

    def put(self, key: str, value: Any) -> None:
        row = json.dumps(value), self.now()
        with self.database.transaction() as connection:
            connection.execute(
                text(
                    "INSERT INTO cache VALUES (:key, :value, :at) "
                    "ON CONFLICT (key) DO UPDATE SET value = excluded.value, stored_at = excluded.stored_at"
                ),
                {"key": key, "value": row[0], "at": row[1]},
            )
        self._remember(key, row)

    def _remember(self, key: str, row: tuple[str, float] | None) -> None:
        if self._memory_seconds:
            self._memory[key] = (self.now(), row)
