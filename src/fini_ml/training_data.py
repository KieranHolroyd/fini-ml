from __future__ import annotations

import gzip
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path


LOGGER = logging.getLogger(__name__)


DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES = 12 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class TrainingDataConfig:
    input_dir: Path
    output_path: Path
    manifest_path: Path
    max_uncompressed_bytes: int = DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES
    random_seed: int = 42
    overwrite: bool = False


@dataclass(frozen=True)
class PartitionFile:
    path: Path
    compressed_size: int


@dataclass(frozen=True)
class SelectedPartition:
    path: str
    compressed_size: int
    rows_written: int
    uncompressed_bytes_written: int
    partial: bool


@dataclass(frozen=True)
class TrainingBuildStats:
    partitions_discovered: int = 0
    partitions_selected: int = 0
    rows_written: int = 0
    uncompressed_bytes_written: int = 0
    output_path: str = ""
    manifest_path: str = ""


def discover_partition_files(input_dir: Path) -> list[PartitionFile]:
    if not input_dir.exists():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"input path is not a directory: {input_dir}")

    partitions = [
        PartitionFile(path=path, compressed_size=path.stat().st_size)
        for path in sorted(input_dir.rglob("part-*.csv.gz"))
        if path.is_file()
    ]
    return partitions


class TrainingDatasetBuilder:
    def __init__(self, config: TrainingDataConfig) -> None:
        self._config = config

    def run(self) -> TrainingBuildStats:
        partitions = discover_partition_files(self._config.input_dir)
        if not partitions:
            raise ValueError(f"no partition files found under {self._config.input_dir}")

        self._prepare_outputs()

        shuffled_partitions = list(partitions)
        random.Random(self._config.random_seed).shuffle(shuffled_partitions)

        expected_header: str | None = None
        selected: list[SelectedPartition] = []
        rows_written = 0
        uncompressed_bytes_written = 0

        with gzip.open(self._config.output_path, mode="wt", encoding="utf-8", newline="") as output_handle:
            for partition in shuffled_partitions:
                partition_rows_written = 0
                partition_uncompressed_bytes = 0
                partition_partial = False

                with gzip.open(partition.path, mode="rt", encoding="utf-8", newline="") as input_handle:
                    header = input_handle.readline()
                    if not header:
                        continue

                    if expected_header is None:
                        expected_header = header
                        output_handle.write(header)
                    elif header != expected_header:
                        raise ValueError(f"header mismatch in partition: {partition.path}")

                    for line in input_handle:
                        line_bytes = len(line.encode("utf-8"))
                        if uncompressed_bytes_written + line_bytes > self._config.max_uncompressed_bytes:
                            partition_partial = partition_rows_written > 0
                            break

                        output_handle.write(line)
                        rows_written += 1
                        partition_rows_written += 1
                        uncompressed_bytes_written += line_bytes
                        partition_uncompressed_bytes += line_bytes

                if partition_rows_written > 0:
                    selected.append(
                        SelectedPartition(
                            path=str(partition.path),
                            compressed_size=partition.compressed_size,
                            rows_written=partition_rows_written,
                            uncompressed_bytes_written=partition_uncompressed_bytes,
                            partial=partition_partial,
                        )
                    )

                if uncompressed_bytes_written >= self._config.max_uncompressed_bytes:
                    break

        stats = TrainingBuildStats(
            partitions_discovered=len(partitions),
            partitions_selected=len(selected),
            rows_written=rows_written,
            uncompressed_bytes_written=uncompressed_bytes_written,
            output_path=str(self._config.output_path),
            manifest_path=str(self._config.manifest_path),
        )
        self._write_manifest(selected, stats)
        LOGGER.info(
            "built training set partitions_discovered=%s partitions_selected=%s rows=%s uncompressed_bytes=%s output=%s",
            stats.partitions_discovered,
            stats.partitions_selected,
            stats.rows_written,
            stats.uncompressed_bytes_written,
            self._config.output_path,
        )
        return stats

    def _prepare_outputs(self) -> None:
        self._config.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._config.manifest_path.parent.mkdir(parents=True, exist_ok=True)

        for path in (self._config.output_path, self._config.manifest_path):
            if path.exists() and not self._config.overwrite:
                raise FileExistsError(f"output already exists: {path}")

    def _write_manifest(self, selected: list[SelectedPartition], stats: TrainingBuildStats) -> None:
        payload = {
            "input_dir": str(self._config.input_dir),
            "output_path": str(self._config.output_path),
            "manifest_path": str(self._config.manifest_path),
            "random_seed": self._config.random_seed,
            "max_uncompressed_bytes": self._config.max_uncompressed_bytes,
            "stats": asdict(stats),
            "selected_partitions": [asdict(item) for item in selected],
        }
        self._config.manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")