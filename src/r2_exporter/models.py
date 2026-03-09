from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int


@dataclass(frozen=True)
class ExportResult:
    key: str
    size: int
    rows_written: int
    failed: bool = False
    error: str | None = None


@dataclass
class ExportStats:
    objects_listed: int = 0
    objects_finalized: int = 0
    successful_objects: int = 0
    failed_objects: int = 0
    rows_written: int = 0
    bytes_processed: int = 0
