"""One small database layer for SQLite (local) and Postgres (``DATABASE_URL``).

SQL is shared by both: named parameters, ``ON CONFLICT`` upserts and DOUBLE PRECISION
timestamps (Postgres REAL is too coarse for epoch seconds).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Connection, NullPool, create_engine, inspect, make_url, text

LOCK_ID = 20262027  # arbitrary, identifies this app's Postgres advisory lock


class Database:
    def __init__(self, target: str | Path) -> None:
        """``target`` is a Postgres URL or the path of an SQLite file."""
        if isinstance(target, Path):
            target.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(f"sqlite:///{target}", poolclass=NullPool, connect_args={"timeout": 10})
        else:
            url = make_url(target)
            if not url.drivername.startswith("postgres"):
                raise ValueError("DATABASE_URL must be a Postgres URL")
            # Neon's pooler does not support prepared statements; idle connections are dropped.
            self._engine = create_engine(
                url.set(drivername="postgresql+psycopg"),
                pool_size=3, max_overflow=2, pool_pre_ping=True, pool_recycle=240,
                connect_args={"prepare_threshold": None, "connect_timeout": 15}, hide_parameters=True,
            )  # fmt: skip

    @property
    def dialect(self) -> str:
        return self._engine.dialect.name

    @property
    def is_remote(self) -> bool:
        return self.dialect == "postgresql"

    def create(self, schema: str) -> None:
        with self.transaction(exclusive=True) as connection:
            for statement in filter(str.strip, schema.split(";")):
                connection.execute(text(statement))

    def add_column(self, table: str, definition: str) -> None:
        """Upgrade a table created by an earlier version. Does nothing if the column exists."""
        with self.transaction(exclusive=True) as connection:
            existing = {column["name"] for column in inspect(connection).get_columns(table)}
            if definition.split()[0] not in existing:
                connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {definition}"))

    @contextmanager
    def transaction(self, exclusive: bool = False) -> Iterator[Connection]:
        """Commit on success, roll back on error. ``exclusive`` admits one writer at a time."""
        with self._engine.connect() as connection:
            if exclusive and self.is_remote:
                connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": LOCK_ID})
            elif exclusive:
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            yield connection
            connection.commit()

    def is_healthy(self) -> bool:
        try:
            with self.transaction() as connection:
                return connection.execute(text("SELECT 1")).scalar() == 1
        except Exception:  # any driver error means "not ready"; details stay out of the response
            return False

    def close(self) -> None:
        self._engine.dispose()
