from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from .config import AppConfig, TrainingBuildConfig, TrainingConfig
from .pipeline import ExportPipeline
from .trainer import TrainingPipeline
from .training_data import DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES, TrainingDataConfig, TrainingDatasetBuilder


def _strip_wrapping_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _load_env_file(env_file: Path) -> None:
    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue

        os.environ.setdefault(key, _strip_wrapping_quotes(value.strip()))


def _env_or_arg(args: argparse.Namespace, arg_name: str, env_name: str) -> str | None:
    value = getattr(args, arg_name, None)
    if value is None:
        return os.getenv(env_name)
    return str(value)


def _required_value(args: argparse.Namespace, arg_name: str, env_name: str, label: str) -> str:
    value = _env_or_arg(args, arg_name, env_name)
    if value in (None, ""):
        raise ValueError(f"missing required setting: {label}")
    return value


def _optional_int(args: argparse.Namespace, arg_name: str, env_name: str, default: int | None = None) -> int | None:
    value = getattr(args, arg_name, None)
    if value is not None:
        return int(value)

    env_value = os.getenv(env_name)
    if env_value in (None, ""):
        return default
    return int(env_value)


def _optional_float(args: argparse.Namespace, arg_name: str, env_name: str, default: float | None = None) -> float | None:
    value = getattr(args, arg_name, None)
    if value is not None:
        return float(value)

    env_value = os.getenv(env_name)
    if env_value in (None, ""):
        return default
    return float(env_value)


def _optional_path(args: argparse.Namespace, arg_name: str, env_name: str) -> Path | None:
    value = getattr(args, arg_name, None)
    if value is not None:
        return Path(value)

    env_value = os.getenv(env_name)
    if env_value in (None, ""):
        return None
    return Path(env_value)


def _required_path(args: argparse.Namespace, arg_name: str, env_name: str, label: str) -> Path:
    path_value = _optional_path(args, arg_name, env_name)
    if path_value is None:
        raise ValueError(f"missing required setting: {label}")
    return path_value


def _resolve_resume(args: argparse.Namespace) -> bool:
    if args.no_resume:
        return False

    env_value = os.getenv("R2_RESUME")
    if env_value is None:
        return True
    return env_value.strip().lower() not in {"0", "false", "no", "off"}


def _resolve_log_level(args: argparse.Namespace) -> str:
    value = _env_or_arg(args, "log_level", "R2_LOG_LEVEL")
    return value or "INFO"


def _optional_bool(args: argparse.Namespace, arg_name: str, env_name: str, default: bool = False) -> bool:
    value = getattr(args, arg_name, None)
    if value:
        return True

    env_value = os.getenv(env_name)
    if env_value is None:
        return default
    return env_value.strip().lower() in {"1", "true", "yes", "on"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export JSON objects from Cloudflare R2 into partitioned gzip CSV files.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Run an export job")
    export_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    export_parser.add_argument("--bucket")
    export_parser.add_argument("--endpoint-url")
    export_parser.add_argument("--output-dir", type=Path)
    export_parser.add_argument("--checkpoint-db", type=Path)
    export_parser.add_argument("--prefix")
    export_parser.add_argument("--access-key-id")
    export_parser.add_argument("--secret-access-key")
    export_parser.add_argument("--region-name")
    export_parser.add_argument("--max-workers", type=int)
    export_parser.add_argument("--max-inflight", type=int)
    export_parser.add_argument("--write-shards", type=int)
    export_parser.add_argument("--max-rows-per-file", type=int)
    export_parser.add_argument("--gzip-compresslevel", type=int)
    export_parser.add_argument("--connect-timeout-seconds", type=int)
    export_parser.add_argument("--read-timeout-seconds", type=int)
    export_parser.add_argument("--retry-attempts", type=int)
    export_parser.add_argument("--checkpoint-every-objects", type=int)
    export_parser.add_argument("--checkpoint-every-seconds", type=int)
    export_parser.add_argument("--max-runtime-seconds", type=int)
    export_parser.add_argument("--no-resume", action="store_true")
    export_parser.add_argument("--log-level")

    training_parser = subparsers.add_parser("build-training-set", help="Coalesce sampled gzip CSV partitions into a training dataset")
    training_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    training_parser.add_argument("--input-dir", type=Path)
    training_parser.add_argument("--output-path", type=Path)
    training_parser.add_argument("--manifest-path", type=Path)
    training_parser.add_argument("--max-uncompressed-gb", type=float)
    training_parser.add_argument("--random-seed", type=int)
    training_parser.add_argument("--overwrite", action="store_true")
    training_parser.add_argument("--log-level")

    train_parser = subparsers.add_parser("train", help="Train a baseline suspicious-event model from coalesced CSV inputs")
    train_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    train_parser.add_argument("--mixed-input-path", type=Path)
    train_parser.add_argument("--suspicious-input-path", type=Path)
    train_parser.add_argument("--output-dir", type=Path)
    train_parser.add_argument("--window-seconds", type=int)
    train_parser.add_argument("--validation-fraction", type=float)
    train_parser.add_argument("--test-fraction", type=float)
    train_parser.add_argument("--target-precision", type=float)
    train_parser.add_argument("--anomaly-fraction", type=float)
    train_parser.add_argument("--random-seed", type=int)
    train_parser.add_argument("--overwrite", action="store_true")
    train_parser.add_argument("--log-level")

    return parser


def _build_config(args: argparse.Namespace) -> AppConfig:
    bucket = _required_value(args, "bucket", "R2_BUCKET", "bucket or R2_BUCKET")
    endpoint_url = _required_value(args, "endpoint_url", "R2_ENDPOINT_URL", "endpoint URL or R2_ENDPOINT_URL")
    output_dir = _required_path(args, "output_dir", "R2_OUTPUT_DIR", "output directory or R2_OUTPUT_DIR")
    checkpoint_db = _required_path(args, "checkpoint_db", "R2_CHECKPOINT_DB", "checkpoint database or R2_CHECKPOINT_DB")

    return AppConfig(
        bucket=bucket,
        endpoint_url=endpoint_url,
        output_dir=output_dir,
        checkpoint_db=checkpoint_db,
        prefix=_env_or_arg(args, "prefix", "R2_PREFIX") or "",
        access_key_id=_env_or_arg(args, "access_key_id", "R2_ACCESS_KEY_ID"),
        secret_access_key=_env_or_arg(args, "secret_access_key", "R2_SECRET_ACCESS_KEY"),
        region_name=_env_or_arg(args, "region_name", "AWS_REGION") or "auto",
        max_workers=_optional_int(args, "max_workers", "R2_MAX_WORKERS", 16) or 16,
        max_inflight=_optional_int(args, "max_inflight", "R2_MAX_INFLIGHT", 64) or 64,
        write_shards=max(1, _optional_int(args, "write_shards", "R2_WRITE_SHARDS", 1) or 1),
        max_rows_per_file=_optional_int(args, "max_rows_per_file", "R2_MAX_ROWS_PER_FILE", 250000) or 250000,
        gzip_compresslevel=_optional_int(args, "gzip_compresslevel", "R2_GZIP_COMPRESSLEVEL", 1) or 1,
        connect_timeout_seconds=_optional_int(args, "connect_timeout_seconds", "R2_CONNECT_TIMEOUT_SECONDS", 10) or 10,
        read_timeout_seconds=_optional_int(args, "read_timeout_seconds", "R2_READ_TIMEOUT_SECONDS", 60) or 60,
        retry_attempts=_optional_int(args, "retry_attempts", "R2_RETRY_ATTEMPTS", 5) or 5,
        checkpoint_every_objects=_optional_int(args, "checkpoint_every_objects", "R2_CHECKPOINT_EVERY_OBJECTS", 500) or 500,
        checkpoint_every_seconds=_optional_int(args, "checkpoint_every_seconds", "R2_CHECKPOINT_EVERY_SECONDS", 5) or 5,
        max_runtime_seconds=_optional_int(args, "max_runtime_seconds", "R2_MAX_RUNTIME_SECONDS"),
        resume=_resolve_resume(args),
        log_level=_resolve_log_level(args),
    )


def _build_training_config(args: argparse.Namespace) -> TrainingBuildConfig:
    input_dir = _required_path(args, "input_dir", "R2_TRAINING_INPUT_DIR", "training input directory or R2_TRAINING_INPUT_DIR")
    output_path = _required_path(args, "output_path", "R2_TRAINING_OUTPUT_PATH", "training output path or R2_TRAINING_OUTPUT_PATH")
    manifest_path = _optional_path(args, "manifest_path", "R2_TRAINING_MANIFEST_PATH")
    if manifest_path is None:
        manifest_path = output_path.with_name(f"{output_path.name}.manifest.json")

    max_uncompressed_gb = _optional_float(args, "max_uncompressed_gb", "R2_TRAINING_MAX_UNCOMPRESSED_GB")
    max_uncompressed_bytes = DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES
    if max_uncompressed_gb is not None:
        max_uncompressed_bytes = int(max_uncompressed_gb * 1024 * 1024 * 1024)

    return TrainingBuildConfig(
        input_dir=input_dir,
        output_path=output_path,
        manifest_path=manifest_path,
        max_uncompressed_bytes=max_uncompressed_bytes,
        random_seed=_optional_int(args, "random_seed", "R2_TRAINING_RANDOM_SEED", 42) or 42,
        overwrite=_optional_bool(args, "overwrite", "R2_TRAINING_OVERWRITE", default=False),
    )


def _build_train_config(args: argparse.Namespace) -> TrainingConfig:
    mixed_input_path = _required_path(
        args,
        "mixed_input_path",
        "R2_TRAIN_MIXED_INPUT_PATH",
        "mixed training input path or R2_TRAIN_MIXED_INPUT_PATH",
    )
    suspicious_input_path = _optional_path(args, "suspicious_input_path", "R2_TRAIN_SUSPICIOUS_INPUT_PATH")
    output_dir = _required_path(args, "output_dir", "R2_TRAIN_OUTPUT_DIR", "training output directory or R2_TRAIN_OUTPUT_DIR")

    return TrainingConfig(
        mixed_input_path=mixed_input_path,
        output_dir=output_dir,
        suspicious_input_path=suspicious_input_path,
        window_seconds=_optional_int(args, "window_seconds", "R2_TRAIN_WINDOW_SECONDS", 300) or 300,
        validation_fraction=_optional_float(args, "validation_fraction", "R2_TRAIN_VALIDATION_FRACTION", 0.15) or 0.15,
        test_fraction=_optional_float(args, "test_fraction", "R2_TRAIN_TEST_FRACTION", 0.15) or 0.15,
        target_precision=_optional_float(args, "target_precision", "R2_TRAIN_TARGET_PRECISION", 0.95) or 0.95,
        anomaly_fraction=_optional_float(args, "anomaly_fraction", "R2_TRAIN_ANOMALY_FRACTION", 0.01) or 0.01,
        random_seed=_optional_int(args, "random_seed", "R2_TRAIN_RANDOM_SEED", 42) or 42,
        overwrite=_optional_bool(args, "overwrite", "R2_TRAIN_OVERWRITE", default=False),
    )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    _load_env_file(args.env_file)

    log_level = _resolve_log_level(args)

    logging.basicConfig(
        level=getattr(logging, str(log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.command == "export":
        try:
            config = _build_config(args)
        except ValueError as error:
            parser.error(str(error))
        pipeline = ExportPipeline(config)
        pipeline.run()
        return

    if args.command == "build-training-set":
        try:
            config = _build_training_config(args)
        except ValueError as error:
            parser.error(str(error))
        builder = TrainingDatasetBuilder(
            TrainingDataConfig(
                input_dir=config.input_dir,
                output_path=config.output_path,
                manifest_path=config.manifest_path,
                max_uncompressed_bytes=config.max_uncompressed_bytes,
                random_seed=config.random_seed,
                overwrite=config.overwrite,
            )
        )
        builder.run()
        return

    if args.command == "train":
        try:
            config = _build_train_config(args)
        except ValueError as error:
            parser.error(str(error))
        TrainingPipeline(config).run()
        return


if __name__ == "__main__":
    main()
