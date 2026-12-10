"""
pii_protect.storage.sqlite
============================
SQLiteStorage — a SQLite-backed storage backend.

Manages its own schema (created on ``connect()`` if it doesn't already
exist). Uses the standard library's ``sqlite3``, so it needs no extra
dependency. Blocking calls run in a worker thread via
``asyncio.to_thread`` to keep the event loop free.

Unlike FileSystemStorage, it is safe for several processes on the same
host to share one database file: SQLite does its own file locking. Don't
put the file on a network filesystem; use RedisStorage or PostgresStorage
to share a vault across hosts.

Author: Musaib Altaf
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from pii_protect.storage.base import StorageBackend
from pii_protect.types import TokenRecord

T = TypeVar("T")

# Stays under SQLite's bound-parameter limit (999 on builds before 3.32).
_CHUNK_SIZE = 900

_CREATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS token_map (
    token_value        TEXT PRIMARY KEY,
    entity_type        TEXT NOT NULL,
    ciphertext         BLOB NOT NULL,
    encryption_iv      BLOB NOT NULL,
    encryption_tag     BLOB NOT NULL,
    original_length    INTEGER NOT NULL,
    value_hash         TEXT NOT NULL,
    scope              TEXT,
    access_count       INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL,
    last_accessed_at   TEXT
);

CREATE INDEX IF NOT EXISTS ix_token_map_value_hash
    ON token_map (value_hash, scope);

CREATE INDEX IF NOT EXISTS ix_token_map_scope
    ON token_map (scope);

CREATE TABLE IF NOT EXISTS access_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    token_value     TEXT NOT NULL REFERENCES token_map(token_value) ON DELETE CASCADE,
    operation       TEXT NOT NULL,
    actor           TEXT NOT NULL,
    scope           TEXT,
    accessed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS ix_access_log_token_value
    ON access_log (token_value);
"""


class SQLiteStorage(StorageBackend):
    """
    SQLite storage backend for the PII vault.

    Parameters
    ----------
    path : str | Path
        Path to the database file. Created (with parent directories) on
        ``connect()`` if it doesn't already exist. ``":memory:"`` gives a
        throwaway in-memory database.
    timeout : float
        Seconds to wait for another writer's lock before raising
        ``sqlite3.OperationalError``.
    """

    def __init__(self, path: "str | Path", timeout: float = 5.0) -> None:
        self._path = str(path)
        self._timeout = timeout
        self._conn: Optional[sqlite3.Connection] = None
        # One connection shared by worker threads, so access is serialised.
        self._lock = threading.Lock()

    async def connect(self) -> None:
        await asyncio.to_thread(self._connect_sync)

    async def close(self) -> None:
        await asyncio.to_thread(self._close_sync)

    async def put(self, record: TokenRecord) -> None:
        await self._run(
            lambda conn: conn.execute(
                """
                INSERT INTO token_map
                    (token_value, entity_type, ciphertext, encryption_iv,
                     encryption_tag, original_length, value_hash, scope,
                     access_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (token_value) DO NOTHING
                """,
                (
                    record.token_value,
                    record.entity_type,
                    record.ciphertext,
                    record.iv,
                    record.tag,
                    record.original_length,
                    record.value_hash,
                    record.scope,
                    record.access_count,
                    record.created_at.isoformat(),
                ),
            )
        )

    async def get(self, token_value: str) -> Optional[TokenRecord]:
        row = await self._run(
            lambda conn: conn.execute(
                "SELECT * FROM token_map WHERE token_value = ?", (token_value,)
            ).fetchone()
        )
        return self._row_to_record(row) if row else None

    async def get_many(self, token_values: list[str]) -> dict[str, TokenRecord]:
        if not token_values:
            return {}

        def query(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            rows: list[sqlite3.Row] = []
            for i in range(0, len(token_values), _CHUNK_SIZE):
                chunk = token_values[i : i + _CHUNK_SIZE]
                placeholders = ",".join("?" * len(chunk))
                rows.extend(
                    conn.execute(
                        f"SELECT * FROM token_map WHERE token_value IN ({placeholders})",
                        chunk,
                    ).fetchall()
                )
            return rows

        rows = await self._run(query)
        return {row["token_value"]: self._row_to_record(row) for row in rows}

    async def find_by_value_hash(
        self, value_hash: str, scope: Optional[str]
    ) -> Optional[str]:
        # "IS" rather than "=" so that a NULL scope matches NULL.
        row = await self._run(
            lambda conn: conn.execute(
                "SELECT token_value FROM token_map "
                "WHERE value_hash = ? AND scope IS ? LIMIT 1",
                (value_hash, scope),
            ).fetchone()
        )
        return row["token_value"] if row else None

    async def touch(self, token_value: str) -> None:
        await self._run(
            lambda conn: conn.execute(
                """
                UPDATE token_map
                SET access_count = access_count + 1,
                    last_accessed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE token_value = ?
                """,
                (token_value,),
            )
        )

    async def delete_by_scope(self, scope: Optional[str]) -> int:
        return await self._run(
            lambda conn: conn.execute(
                "DELETE FROM token_map WHERE scope IS ?", (scope,)
            ).rowcount
        )

    async def all_records(self):
        # Paged by primary key, so no cursor or lock is held while the
        # caller (key rotation) writes between records.
        last_token = ""
        while True:
            rows = await self._run(
                lambda conn: conn.execute(
                    "SELECT * FROM token_map WHERE token_value > ? "
                    "ORDER BY token_value LIMIT ?",
                    (last_token, _CHUNK_SIZE),
                ).fetchall()
            )
            if not rows:
                return
            for row in rows:
                yield self._row_to_record(row)
            last_token = rows[-1]["token_value"]

    async def replace_ciphertext(
        self, token_value: str, ciphertext: bytes, iv: bytes, tag: bytes
    ) -> None:
        await self._run(
            lambda conn: conn.execute(
                """
                UPDATE token_map
                SET ciphertext = ?, encryption_iv = ?, encryption_tag = ?
                WHERE token_value = ?
                """,
                (ciphertext, iv, tag, token_value),
            )
        )

    async def log_access(
        self,
        token_value: str,
        operation: str,
        actor: str,
        scope: Optional[str] = None,
    ) -> None:
        await self._run(
            lambda conn: conn.execute(
                "INSERT INTO access_log (token_value, operation, actor, scope) "
                "VALUES (?, ?, ?, ?)",
                (token_value, operation, actor, scope),
            )
        )

    # ── Internal ──────────────────────────────────────────────────────────

    def _connect_sync(self) -> None:
        with self._lock:
            if self._conn is not None:
                return
            if self._path != ":memory:":
                Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                self._path, timeout=self._timeout, check_same_thread=False
            )
            try:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA foreign_keys = ON")
                conn.executescript(_CREATE_SCHEMA_SQL)
            except Exception:
                conn.close()
                raise
            self._conn = conn

    def _close_sync(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def _run(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        """Run ``operation`` in a worker thread, inside its own transaction."""

        def call() -> T:
            with self._lock:
                if self._conn is None:
                    raise RuntimeError("SQLiteStorage.connect() must be called before use.")
                with self._conn:  # commits on success, rolls back on error
                    return operation(self._conn)

        return await asyncio.to_thread(call)

    def _row_to_record(self, row: Any) -> TokenRecord:
        return TokenRecord(
            token_value=row["token_value"],
            entity_type=row["entity_type"],
            ciphertext=row["ciphertext"],
            iv=row["encryption_iv"],
            tag=row["encryption_tag"],
            original_length=row["original_length"],
            value_hash=row["value_hash"],
            scope=row["scope"],
            access_count=row["access_count"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
