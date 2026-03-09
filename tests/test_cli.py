from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

from r2_exporter.cli import _build_config, _build_train_config, _build_training_config, _load_env_file


def test_build_config_reads_required_values_from_env_file(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "R2_BUCKET=test-bucket",
                "R2_ENDPOINT_URL=https://example.r2.cloudflarestorage.com",
                f"R2_OUTPUT_DIR={tmp_path / 'output'}",
                f"R2_CHECKPOINT_DB={tmp_path / 'checkpoint.sqlite'}",
                "R2_PREFIX=logs/",
                "R2_MAX_WORKERS=3",
                "R2_WRITE_SHARDS=4",
                "R2_GZIP_COMPRESSLEVEL=1",
                "R2_CHECKPOINT_EVERY_OBJECTS=250",
                "R2_CHECKPOINT_EVERY_SECONDS=7",
                "R2_MAX_RUNTIME_SECONDS=10",
                "R2_LOG_LEVEL=DEBUG",
            ]
        ),
        encoding="utf-8",
    )

    for key in [
        "R2_BUCKET",
        "R2_ENDPOINT_URL",
        "R2_OUTPUT_DIR",
        "R2_CHECKPOINT_DB",
        "R2_PREFIX",
        "R2_MAX_WORKERS",
        "R2_WRITE_SHARDS",
        "R2_GZIP_COMPRESSLEVEL",
        "R2_CHECKPOINT_EVERY_OBJECTS",
        "R2_CHECKPOINT_EVERY_SECONDS",
        "R2_MAX_RUNTIME_SECONDS",
        "R2_LOG_LEVEL",
    ]:
        monkeypatch.delenv(key, raising=False)

    _load_env_file(env_file)

    args = Namespace(
        bucket=None,
        endpoint_url=None,
        output_dir=None,
        checkpoint_db=None,
        prefix=None,
        access_key_id=None,
        secret_access_key=None,
        region_name=None,
        max_workers=None,
        max_inflight=None,
        write_shards=None,
        max_rows_per_file=None,
        connect_timeout_seconds=None,
        read_timeout_seconds=None,
        retry_attempts=None,
        gzip_compresslevel=None,
        checkpoint_every_objects=None,
        checkpoint_every_seconds=None,
        max_runtime_seconds=None,
        no_resume=False,
        log_level=None,
    )

    config = _build_config(args)

    assert config.bucket == "test-bucket"
    assert config.endpoint_url == "https://example.r2.cloudflarestorage.com"
    assert config.output_dir == tmp_path / "output"
    assert config.checkpoint_db == tmp_path / "checkpoint.sqlite"
    assert config.prefix == "logs/"
    assert config.max_workers == 3
    assert config.write_shards == 4
    assert config.gzip_compresslevel == 1
    assert config.checkpoint_every_objects == 250
    assert config.checkpoint_every_seconds == 7
    assert config.max_runtime_seconds == 10
    assert config.log_level == "DEBUG"


def test_build_config_prefers_cli_over_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("R2_BUCKET", "env-bucket")
    monkeypatch.setenv("R2_ENDPOINT_URL", "https://env.example")
    monkeypatch.setenv("R2_OUTPUT_DIR", str(tmp_path / "env-output"))
    monkeypatch.setenv("R2_CHECKPOINT_DB", str(tmp_path / "env.sqlite"))
    monkeypatch.setenv("R2_MAX_WORKERS", "2")

    args = Namespace(
        bucket="cli-bucket",
        endpoint_url="https://cli.example",
        output_dir=tmp_path / "cli-output",
        checkpoint_db=tmp_path / "cli.sqlite",
        prefix=None,
        access_key_id=None,
        secret_access_key=None,
        region_name=None,
        max_workers=9,
        max_inflight=None,
        write_shards=None,
        max_rows_per_file=None,
        connect_timeout_seconds=None,
        read_timeout_seconds=None,
        retry_attempts=None,
        gzip_compresslevel=None,
        checkpoint_every_objects=None,
        checkpoint_every_seconds=None,
        max_runtime_seconds=None,
        no_resume=False,
        log_level=None,
    )

    config = _build_config(args)

    assert config.bucket == "cli-bucket"
    assert config.endpoint_url == "https://cli.example"
    assert config.output_dir == tmp_path / "cli-output"
    assert config.checkpoint_db == tmp_path / "cli.sqlite"
    assert config.max_workers == 9


def test_build_training_config_reads_defaults_from_env(monkeypatch, tmp_path: Path) -> None:
    for key in [
        "R2_TRAINING_INPUT_DIR",
        "R2_TRAINING_OUTPUT_PATH",
        "R2_TRAINING_MANIFEST_PATH",
        "R2_TRAINING_MAX_UNCOMPRESSED_GB",
        "R2_TRAINING_RANDOM_SEED",
        "R2_TRAINING_OVERWRITE",
    ]:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("R2_TRAINING_INPUT_DIR", str(tmp_path / "export"))
    monkeypatch.setenv("R2_TRAINING_OUTPUT_PATH", str(tmp_path / "training.csv.gz"))
    monkeypatch.setenv("R2_TRAINING_MAX_UNCOMPRESSED_GB", "1.5")
    monkeypatch.setenv("R2_TRAINING_RANDOM_SEED", "7")
    monkeypatch.setenv("R2_TRAINING_OVERWRITE", "true")

    args = Namespace(
        input_dir=None,
        output_path=None,
        manifest_path=None,
        max_uncompressed_gb=None,
        random_seed=None,
        overwrite=False,
        log_level=None,
    )

    config = _build_training_config(args)

    assert config.input_dir == tmp_path / "export"
    assert config.output_path == tmp_path / "training.csv.gz"
    assert config.manifest_path == tmp_path / "training.csv.gz.manifest.json"
    assert config.max_uncompressed_bytes == int(1.5 * 1024 * 1024 * 1024)
    assert config.random_seed == 7
    assert config.overwrite is True


def test_build_train_config_reads_defaults_from_env(monkeypatch, tmp_path: Path) -> None:
    for key in [
        "R2_TRAIN_MIXED_INPUT_PATH",
        "R2_TRAIN_OUTPUT_DIR",
        "R2_TRAIN_WINDOW_SECONDS",
        "R2_TRAIN_VALIDATION_FRACTION",
        "R2_TRAIN_TEST_FRACTION",
        "R2_TRAIN_TARGET_PRECISION",
        "R2_TRAIN_ANOMALY_FRACTION",
        "R2_TRAIN_RANDOM_SEED",
        "R2_TRAIN_OVERWRITE",
    ]:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("R2_TRAIN_MIXED_INPUT_PATH", str(tmp_path / "mixed.csv.gz"))
    monkeypatch.setenv("R2_TRAIN_OUTPUT_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("R2_TRAIN_WINDOW_SECONDS", "600")
    monkeypatch.setenv("R2_TRAIN_VALIDATION_FRACTION", "0.2")
    monkeypatch.setenv("R2_TRAIN_TEST_FRACTION", "0.1")
    monkeypatch.setenv("R2_TRAIN_TARGET_PRECISION", "0.98")
    monkeypatch.setenv("R2_TRAIN_ANOMALY_FRACTION", "0.02")
    monkeypatch.setenv("R2_TRAIN_RANDOM_SEED", "11")
    monkeypatch.setenv("R2_TRAIN_OVERWRITE", "true")

    args = Namespace(
        mixed_input_path=None,
        suspicious_input_path=None,
        output_dir=None,
        window_seconds=None,
        validation_fraction=None,
        test_fraction=None,
        target_precision=None,
        anomaly_fraction=None,
        random_seed=None,
        overwrite=False,
        log_level=None,
    )

    config = _build_train_config(args)

    assert config.mixed_input_path == tmp_path / "mixed.csv.gz"
    assert config.suspicious_input_path is None
    assert config.output_dir == tmp_path / "runs"
    assert config.window_seconds == 600
    assert config.validation_fraction == 0.2
    assert config.test_fraction == 0.1
    assert config.target_precision == 0.98
    assert config.anomaly_fraction == 0.02
    assert config.random_seed == 11
    assert config.overwrite is True