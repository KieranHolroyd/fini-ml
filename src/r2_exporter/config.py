from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    bucket: str
    endpoint_url: str
    output_dir: Path
    checkpoint_db: Path
    prefix: str = ""
    access_key_id: str | None = None
    secret_access_key: str | None = None
    region_name: str = "auto"
    max_workers: int = 16
    max_inflight: int = 64
    write_shards: int = 1
    max_rows_per_file: int = 250000
    gzip_compresslevel: int = 1
    connect_timeout_seconds: int = 10
    read_timeout_seconds: int = 60
    retry_attempts: int = 5
    checkpoint_every_objects: int = 500
    checkpoint_every_seconds: int = 5
    max_runtime_seconds: int | None = None
    resume: bool = True
    log_level: str = "INFO"


@dataclass(frozen=True)
class TrainingBuildConfig:
    input_dir: Path
    output_path: Path
    manifest_path: Path
    max_uncompressed_bytes: int
    random_seed: int = 42
    overwrite: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    mixed_input_path: Path
    output_dir: Path
    suspicious_input_path: Path | None = None
    window_seconds: int = 300
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    target_precision: float = 0.95
    anomaly_fraction: float = 0.01
    random_seed: int = 42
    overwrite: bool = False
