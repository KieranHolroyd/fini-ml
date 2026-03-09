from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class CheckpointState:
    last_sequence: int = -1
    last_key: str | None = None
    objects_finalized: int = 0
    rows_written: int = 0
    bytes_processed: int = 0


class CheckpointStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._connection = sqlite3.connect(db_path)
        self._initialize()

    def _initialize(self) -> None:
        cursor = self._connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS checkpoint (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                last_sequence INTEGER NOT NULL,
                last_key TEXT,
                objects_finalized INTEGER NOT NULL,
                rows_written INTEGER NOT NULL,
                bytes_processed INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS failed_objects (
                key TEXT PRIMARY KEY,
                error TEXT NOT NULL,
                failed_at TEXT NOT NULL
            )
            """
        )
        self._connection.commit()

    def load(self) -> CheckpointState:
        row = self._connection.execute(
            "SELECT last_sequence, last_key, objects_finalized, rows_written, bytes_processed FROM checkpoint WHERE id = 1"
        ).fetchone()
        if row is None:
            return CheckpointState()

        return CheckpointState(
            last_sequence=int(row[0]),
            last_key=row[1],
            objects_finalized=int(row[2]),
            rows_written=int(row[3]),
            bytes_processed=int(row[4]),
        )

    def save(self, state: CheckpointState, *, commit: bool = True) -> None:
        self._connection.execute(
            """
            INSERT INTO checkpoint (id, last_sequence, last_key, objects_finalized, rows_written, bytes_processed, updated_at)
            VALUES (1, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                last_sequence = excluded.last_sequence,
                last_key = excluded.last_key,
                objects_finalized = excluded.objects_finalized,
                rows_written = excluded.rows_written,
                bytes_processed = excluded.bytes_processed,
                updated_at = excluded.updated_at
            """,
            (
                state.last_sequence,
                state.last_key,
                state.objects_finalized,
                state.rows_written,
                state.bytes_processed,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        if commit:
            self._connection.commit()

    def record_failure(self, key: str, error: str, *, commit: bool = True) -> None:
        self._connection.execute(
            """
            INSERT INTO failed_objects (key, error, failed_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                error = excluded.error,
                failed_at = excluded.failed_at
            """,
            (key, error, datetime.now(timezone.utc).isoformat()),
        )
            if commit:
                self._connection.commit()

            def commit(self) -> None:
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()
