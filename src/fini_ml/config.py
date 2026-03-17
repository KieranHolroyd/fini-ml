from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExportConfig:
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
class BuildDatasetConfig:
    input_dir: Path
    output_path: Path
    manifest_path: Path
    max_uncompressed_bytes: int
    random_seed: int = 42
    overwrite: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    events_input_path: Path | None
    output_dir: Path
    events_input_dir: Path | None = None
    labeled_input_path: Path | None = None
    labeled_input_dir: Path | None = None
    window_seconds: int = 300
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    min_validation_positives: int = 100
    min_test_positives: int = 100
    target_precision: float = 0.95
    target_recall_floor: float = 0.1
    anomaly_fraction: float = 0.01
    sample_max_uncompressed_bytes: int | None = None
    max_unlabeled_ratio: int | None = None
    max_unlabeled_rows: int | None = None
    model: str = "catboost"
    holdout_mode: str = "group_time"
    no_name_features: bool = True
    no_standard_meta_features: bool = True
    no_identity_features: bool = False
    strip_eventai_debug_features: bool = True
    cat_feature_dropout: float = 0.3
    random_seed: int = 42
    overwrite: bool = False
