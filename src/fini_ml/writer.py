from __future__ import annotations

import csv
import gzip
import hashlib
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
    shard_index: int
    file_index: int = 0
    rows_in_current_file: int = 0
    handle: gzip.GzipFile | None = None
    writer: csv.DictWriter | None = None


def stable_shard_index(source_key: str, shard_count: int) -> int:
    if shard_count <= 1:
        return 0
    digest = hashlib.blake2b(source_key.encode("utf-8"), digest_size=2).digest()
    return int.from_bytes(digest, byteorder="big") % shard_count


class PartitionedCsvWriter:
    def __init__(
        self,
        output_dir: Path,
        write_shards: int = 1,
        max_rows_per_file: int = 250000,
        gzip_compresslevel: int = 1,
    ) -> None:
        self._output_dir = output_dir
        self._write_shards = max(1, write_shards)
        self._max_rows_per_file = max_rows_per_file
        self._gzip_compresslevel = gzip_compresslevel
        self._partitions: dict[tuple[str, int], _PartitionState] = {}
        self._partitions_lock = threading.Lock()

    def _partition_dir(self, server_id: str) -> Path:
        return self._output_dir / f"serverId={sanitize_segment(server_id)}"

    def _part_file_name(self, state: _PartitionState) -> str:
        if self._write_shards == 1:
            return f"part-{state.file_index:05d}.csv.gz"
        return f"part-{state.shard_index:02d}-{state.file_index:05d}.csv.gz"

    def _get_partition_state(self, server_id: str, shard_index: int) -> _PartitionState:
        key = (server_id, shard_index)
        with self._partitions_lock:
            state = self._partitions.get(key)
            if state is None:
                state = _PartitionState(lock=threading.Lock(), shard_index=shard_index)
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
        file_path = partition_dir / self._part_file_name(state)
        handle = gzip.open(file_path, mode="at", encoding="utf-8", newline="", compresslevel=self._gzip_compresslevel)
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        state.handle = handle
        state.writer = writer

    def write_rows(self, rows: list[dict[str, str]]) -> None:
        if not rows:
            return

        grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
        for row in rows:
            shard_index = stable_shard_index(row.get("source_key", ""), self._write_shards)
            grouped.setdefault((row["server_id"], shard_index), []).append(row)

        for (server_id, shard_index), partition_rows in grouped.items():
            state = self._get_partition_state(server_id, shard_index)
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
