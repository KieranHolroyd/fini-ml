from __future__ import annotations

import csv
import gzip
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from .transform import CSV_COLUMNS


SAFE_SEGMENT_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_segment(value: str) -> str:
    sanitized = SAFE_SEGMENT_PATTERN.sub("_", value).strip("._")
    return sanitized or "unknown"


@dataclass
class _PartitionState:
    lock: threading.Lock
    file_index: int = 0
    rows_in_current_file: int = 0
    handle: gzip.GzipFile | None = None
    writer: csv.DictWriter | None = None


class PartitionedCsvWriter:
    def __init__(self, output_dir: Path, max_rows_per_file: int = 250000, gzip_compresslevel: int = 1) -> None:
        self._output_dir = output_dir
        self._max_rows_per_file = max_rows_per_file
        self._gzip_compresslevel = gzip_compresslevel
        self._partitions: dict[str, _PartitionState] = {}
        self._partitions_lock = threading.Lock()

    def _partition_dir(self, server_id: str) -> Path:
        return self._output_dir / f"serverId={sanitize_segment(server_id)}"

    def _get_partition_state(self, server_id: str) -> _PartitionState:
        key = server_id
        with self._partitions_lock:
            state = self._partitions.get(key)
            if state is None:
                state = _PartitionState(lock=threading.Lock())
                self._partitions[key] = state
            return state

    def _snapshot_partition_states(self) -> list[_PartitionState]:
        with self._partitions_lock:
            return list(self._partitions.values())

    def _open_next_file(self, state: _PartitionState, partition_dir: Path) -> None:
        if state.handle is not None:
            state.handle.close()

        state.file_index += 1
        state.rows_in_current_file = 0
        partition_dir.mkdir(parents=True, exist_ok=True)
        file_path = partition_dir / f"part-{state.file_index:05d}.csv.gz"
        handle = gzip.open(file_path, mode="at", encoding="utf-8", newline="", compresslevel=self._gzip_compresslevel)
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        state.handle = handle
        state.writer = writer

    def write_rows(self, rows: list[dict[str, str]]) -> None:
        if not rows:
            return

        grouped: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            grouped.setdefault(row["server_id"], []).append(row)

        for server_id, partition_rows in grouped.items():
            state = self._get_partition_state(server_id)
            partition_dir = self._partition_dir(server_id)
            with state.lock:
                row_index = 0
                while row_index < len(partition_rows):
                    if state.handle is None or state.rows_in_current_file >= self._max_rows_per_file:
                        self._open_next_file(state, partition_dir)

                    assert state.writer is not None
                    remaining_in_file = self._max_rows_per_file - state.rows_in_current_file
                    batch = partition_rows[row_index : row_index + remaining_in_file]
                    state.writer.writerows({column: item.get(column, "") for column in CSV_COLUMNS} for item in batch)
                    state.rows_in_current_file += len(batch)
                    row_index += len(batch)

    def flush(self) -> None:
        for state in self._snapshot_partition_states():
            with state.lock:
                if state.handle is not None:
                    state.handle.flush()

    def close(self) -> None:
        for state in self._snapshot_partition_states():
            with state.lock:
                if state.handle is not None:
                    state.handle.close()
                    state.handle = None
                    state.writer = None
