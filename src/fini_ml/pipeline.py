from __future__ import annotations

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from .checkpoint import CheckpointState, CheckpointStore
from .config import ExportConfig
from .models import ExportResult, ExportStats, ObjectInfo
from .r2_client import R2Client
from .transform import build_rows
from .writer import PartitionedCsvWriter


LOGGER = logging.getLogger(__name__)


class ExportPipeline:
    def __init__(
        self,
        config: ExportConfig,
        client: R2Client | None = None,
        checkpoint_store: CheckpointStore | None = None,
        writer: PartitionedCsvWriter | None = None,
    ) -> None:
        self._config = config
        self._client = client or R2Client(config)
        self._checkpoint_store = checkpoint_store or CheckpointStore(config.checkpoint_db)
        self._writer = writer or PartitionedCsvWriter(
            config.output_dir,
            write_shards=config.write_shards,
            max_rows_per_file=config.max_rows_per_file,
            gzip_compresslevel=config.gzip_compresslevel,
        )

    def run(self) -> ExportStats:
        self._config.output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self._checkpoint_store.load() if self._config.resume else CheckpointState()
        deadline = self._deadline()
        stats = ExportStats(
            objects_finalized=checkpoint.objects_finalized,
            rows_written=checkpoint.rows_written,
            bytes_processed=checkpoint.bytes_processed,
        )

        completed: dict[int, ExportResult] = {}
        future_map: dict[Future[ExportResult], tuple[int, ObjectInfo]] = {}
        next_sequence = checkpoint.last_sequence + 1
        next_commit_sequence = checkpoint.last_sequence + 1
        last_committed_key = checkpoint.last_key
        stopped_by_runtime_limit = False
        last_checkpoint_time = time.monotonic()
        self._last_checkpoint_time = last_checkpoint_time

        LOGGER.info("starting export bucket=%s prefix=%s resume_from=%s", self._config.bucket, self._config.prefix, checkpoint.last_key)

        try:
            with ThreadPoolExecutor(max_workers=self._config.max_workers) as executor:
                for object_info in self._client.iter_objects(
                    prefix=self._config.prefix,
                    start_after=checkpoint.last_key if self._config.resume else None,
                ):
                    if deadline is not None and time.monotonic() >= deadline:
                        stopped_by_runtime_limit = True
                        LOGGER.info("max runtime reached after finalized=%s listed=%s", stats.objects_finalized, stats.objects_listed)
                        break

                    stats.objects_listed += 1
                    future = executor.submit(self._process_object, object_info)
                    future_map[future] = (next_sequence, object_info)
                    next_sequence += 1

                    if len(future_map) >= self._config.max_inflight:
                        next_commit_sequence, last_committed_key = self._drain_futures(
                            future_map=future_map,
                            completed=completed,
                            next_commit_sequence=next_commit_sequence,
                            last_committed_key=last_committed_key,
                            stats=stats,
                            last_checkpoint_time=last_checkpoint_time,
                        )
                        last_checkpoint_time = self._last_checkpoint_time

                while future_map:
                    next_commit_sequence, last_committed_key = self._drain_futures(
                        future_map=future_map,
                        completed=completed,
                        next_commit_sequence=next_commit_sequence,
                        last_committed_key=last_committed_key,
                        stats=stats,
                        last_checkpoint_time=last_checkpoint_time,
                    )
                    last_checkpoint_time = self._last_checkpoint_time

            if stats.objects_finalized > 0:
                self._persist_checkpoint(next_commit_sequence - 1, last_committed_key, stats)
        finally:
            self._writer.flush()
            self._writer.close()
            self._checkpoint_store.commit()
            self._checkpoint_store.close()

        LOGGER.info(
            "completed export listed=%s finalized=%s successful=%s failed=%s rows=%s bytes=%s stopped_by_runtime_limit=%s",
            stats.objects_listed,
            stats.objects_finalized,
            stats.successful_objects,
            stats.failed_objects,
            stats.rows_written,
            stats.bytes_processed,
            stopped_by_runtime_limit,
        )
        return stats

    def _deadline(self) -> float | None:
        if self._config.max_runtime_seconds is None:
            return None
        return time.monotonic() + self._config.max_runtime_seconds

    def _drain_futures(
        self,
        future_map: dict[Future[ExportResult], tuple[int, ObjectInfo]],
        completed: dict[int, ExportResult],
        next_commit_sequence: int,
        last_committed_key: str | None,
        stats: ExportStats,
        last_checkpoint_time: float,
    ) -> tuple[int, str | None]:
        done, _ = wait(list(future_map.keys()), return_when=FIRST_COMPLETED)
        for future in done:
            sequence, object_info = future_map.pop(future)
            try:
                result = future.result()
            except Exception as error:
                LOGGER.exception("failed processing key=%s", object_info.key)
                result = ExportResult(
                    key=object_info.key,
                    size=object_info.size,
                    rows_written=0,
                    failed=True,
                    error=str(error),
                )
            completed[sequence] = result

        while next_commit_sequence in completed:
            result = completed.pop(next_commit_sequence)
            if result.failed:
                stats.failed_objects += 1
                self._checkpoint_store.record_failure(result.key, result.error or "unknown error", commit=False)
            else:
                stats.successful_objects += 1
                stats.rows_written += result.rows_written
                stats.bytes_processed += result.size

            stats.objects_finalized += 1
            last_committed_key = result.key
            if self._should_persist_checkpoint(stats.objects_finalized, last_checkpoint_time):
                self._persist_checkpoint(next_commit_sequence, last_committed_key, stats)
                last_checkpoint_time = self._last_checkpoint_time
            next_commit_sequence += 1

            if stats.objects_finalized % 1000 == 0:
                LOGGER.info(
                    "progress finalized=%s successful=%s failed=%s rows=%s bytes=%s",
                    stats.objects_finalized,
                    stats.successful_objects,
                    stats.failed_objects,
                    stats.rows_written,
                    stats.bytes_processed,
                )

        self._last_checkpoint_time = last_checkpoint_time
        return next_commit_sequence, last_committed_key

    def _should_persist_checkpoint(self, objects_finalized: int, last_checkpoint_time: float) -> bool:
        if objects_finalized <= 0:
            return False
        if objects_finalized % self._config.checkpoint_every_objects == 0:
            return True
        return (time.monotonic() - last_checkpoint_time) >= self._config.checkpoint_every_seconds

    def _persist_checkpoint(self, last_sequence: int, last_key: str | None, stats: ExportStats) -> None:
        self._writer.flush()
        self._checkpoint_store.save(
            CheckpointState(
                last_sequence=last_sequence,
                last_key=last_key,
                objects_finalized=stats.objects_finalized,
                rows_written=stats.rows_written,
                bytes_processed=stats.bytes_processed,
            ),
            commit=False,
        )
        self._checkpoint_store.commit()
        self._last_checkpoint_time = time.monotonic()

    def _process_object(self, object_info: ObjectInfo) -> ExportResult:
        document = json.loads(self._client.download_text(object_info.key))
        rows = build_rows(document, source_key=object_info.key)
        self._writer.write_rows(rows)
        return ExportResult(key=object_info.key, size=object_info.size, rows_written=len(rows))
