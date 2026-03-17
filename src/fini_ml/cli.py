from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

from .config import ExportConfig, BuildDatasetConfig, TrainingConfig
from .eventai import EventAIConversionConfig, EventAIConverter
from .labeled_payloads import LabeledPayloadConversionConfig, LabeledPayloadConverter
from .pipeline import ExportPipeline
from .scorer import RowScorer
from .trainer import TrainingPipeline
from .training_data import DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES, TrainingDataConfig, TrainingDatasetBuilder


DEFAULT_TRAIN_EVENTS_INPUT_DIR = Path("/mnt/data2/fini-data/export")
DEFAULT_TRAIN_LABELED_INPUT_PATH = Path("data/suspicious-events/events.csv")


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


def _default_train_events_input_dir() -> Path | None:
    if DEFAULT_TRAIN_EVENTS_INPUT_DIR.exists():
        return DEFAULT_TRAIN_EVENTS_INPUT_DIR
    return None


def _default_train_labeled_input_path() -> Path | None:
    if DEFAULT_TRAIN_LABELED_INPUT_PATH.exists():
        return DEFAULT_TRAIN_LABELED_INPUT_PATH
    return None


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


def _optional_tristate_bool(args: argparse.Namespace, arg_name: str, env_name: str, default: bool) -> bool:
    value = getattr(args, arg_name, None)
    if value is not None:
        return bool(value)

    env_value = os.getenv(env_name)
    if env_value is None:
        return default
    return env_value.strip().lower() in {"1", "true", "yes", "on"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ML pipeline for suspicious event detection: export from R2, build datasets, train models, and score events.")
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

    training_parser = subparsers.add_parser("build-dataset", help="Coalesce sampled gzip CSV partitions into a training dataset")
    training_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    training_parser.add_argument("--input-dir", type=Path)
    training_parser.add_argument("--output-path", type=Path)
    training_parser.add_argument("--manifest-path", type=Path)
    training_parser.add_argument("--max-uncompressed-gb", type=float)
    training_parser.add_argument("--random-seed", type=int)
    training_parser.add_argument("--overwrite", action="store_true")
    training_parser.add_argument("--log-level")

    eventai_parser = subparsers.add_parser(
        "import-detections",
        help="Convert EventAI CSV detections into suspicious training examples",
    )
    eventai_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    eventai_parser.add_argument("--input-path", type=Path, default=Path("data/eventai.csv"))
    eventai_parser.add_argument("--output-path", type=Path, default=Path("data/suspicious-events/events.csv"))
    eventai_parser.add_argument("--overwrite", action="store_true")
    eventai_parser.add_argument("--log-level")

    payload_parser = subparsers.add_parser(
        "import-labeled-payloads",
        help="Convert grouped JSON payloads into labeled training examples with real meta fields",
    )
    payload_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    payload_parser.add_argument("--input-path", type=Path)
    payload_parser.add_argument("--input-dir", type=Path)
    payload_parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("data/suspicious-events/events.from-payloads.csv"),
    )
    payload_parser.add_argument("--overwrite", action="store_true")
    payload_parser.add_argument("--log-level")

    train_parser = subparsers.add_parser("train", help="Train a baseline suspicious-event model from coalesced CSV inputs")
    train_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    train_parser.add_argument("--events-input-path", type=Path)
    train_parser.add_argument("--events-input-dir", type=Path)
    train_parser.add_argument("--labeled-input-path", type=Path)
    train_parser.add_argument("--labeled-input-dir", type=Path)
    train_parser.add_argument("--output-dir", type=Path)
    train_parser.add_argument("--window-seconds", type=int)
    train_parser.add_argument("--validation-fraction", type=float)
    train_parser.add_argument("--test-fraction", type=float)
    train_parser.add_argument("--min-validation-positives", type=int)
    train_parser.add_argument("--min-test-positives", type=int)
    train_parser.add_argument("--target-precision", type=float)
    train_parser.add_argument("--anomaly-fraction", type=float)
    train_parser.add_argument("--sample-max-uncompressed-gb", type=float)
    train_parser.add_argument("--max-unlabeled-ratio", type=int)
    train_parser.add_argument("--max-unlabeled-rows", type=int, help="Cap on total unlabeled (events) rows ingested; stops early to speed up training")
    train_parser.add_argument("--model", default=None, help="Model backend: catboost, xgboost, random_forest, hist_gradient_boosting, logistic_regression (default: catboost)")
    train_parser.add_argument(
        "--holdout-mode",
        choices=["group_time", "event_family_time"],
        default=None,
        help="How to form validation/test holdouts: group_time keeps server/license groups apart; event_family_time holds out entire event families.",
    )
    train_parser.add_argument(
        "--no-name-features",
        dest="no_name_features",
        action="store_true",
        default=None,
        help="Disable event/record name risk features. This is the default because those features can act like memorised label lookups.",
    )
    train_parser.add_argument(
        "--allow-name-features",
        dest="no_name_features",
        action="store_false",
        default=None,
        help="Opt back into event/record name risk features for comparison experiments only.",
    )
    train_parser.add_argument(
        "--no-standard-meta-features",
        dest="no_standard_meta_features",
        action="store_true",
        default=None,
        help="Disable standard meta-derived features like login/admin/coords/state/weapons/time. This is the default because EventAI-labeled positives often lack these fields.",
    )
    train_parser.add_argument(
        "--allow-standard-meta-features",
        dest="no_standard_meta_features",
        action="store_false",
        default=None,
        help="Opt back into standard meta-derived features for comparison experiments only.",
    )
    train_parser.add_argument("--no-identity-features", action="store_true", help="Ablation: strip server_id, license, source from rows before featurization to confirm they are not in the feature vector")
    train_parser.add_argument(
        "--strip-eventai-debug-features",
        dest="strip_eventai_debug_features",
        action="store_true",
        default=None,
        help="Strip EventAI-only debug payload/meta fields from labeled rows. This is the default-safe mode because those fields can proxy the label source.",
    )
    train_parser.add_argument(
        "--keep-eventai-debug-features",
        dest="strip_eventai_debug_features",
        action="store_false",
        default=None,
        help="Keep EventAI-only debug payload/meta fields in labeled rows for comparison experiments only.",
    )
    train_parser.add_argument("--cat-feature-dropout", type=float)
    train_parser.add_argument("--target-recall-floor", type=float)
    train_parser.add_argument("--random-seed", type=int)
    train_parser.add_argument("--overwrite", action="store_true")
    train_parser.add_argument("--log-level")

    score_parser = subparsers.add_parser("score", help="Score event rows from a CSV file using a trained model")
    score_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    score_parser.add_argument("--model-path", type=Path, required=True, help="Path to model.pkl artifact")
    score_parser.add_argument("--input-path", type=Path, default=None, help="Input CSV path (default: stdin)")
    score_parser.add_argument("--output-path", type=Path, default=None, help="Output CSV path (default: stdout)")
    score_parser.add_argument("--threshold", type=float, default=None, help="Override model threshold")
    score_parser.add_argument("--batch-size", type=int, default=1000)
    score_parser.add_argument("--log-level")

    score_event_parser = subparsers.add_parser("score-event", help="Score grouped JSON event payloads using a trained model")
    score_event_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    score_event_parser.add_argument("--model-path", type=Path, required=True, help="Path to model.pkl artifact")
    score_event_parser.add_argument("--input-path", type=Path, default=None, help="Input JSON path (default: stdin)")
    score_event_parser.add_argument("--output-path", type=Path, default=None, help="Output JSON path (default: stdout)")
    score_event_parser.add_argument("--threshold", type=float, default=None, help="Override model threshold")
    score_event_parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    score_event_parser.add_argument("--log-level")

    serve_parser = subparsers.add_parser("serve", help="Start an HTTP scoring server that accepts JSON event payloads")
    serve_parser.add_argument("--env-file", type=Path, default=Path(".env"))
    serve_parser.add_argument("--model-path", type=Path, required=True, help="Path to model.pkl artifact")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=8731, help="Bind port (default: 8731)")
    serve_parser.add_argument("--threshold", type=float, default=None, help="Override model threshold")
    serve_parser.add_argument("--log-requests", action="store_true", help="Log individual HTTP requests at DEBUG level")
    serve_parser.add_argument("--log-level")

    return parser


def _build_export_config(args: argparse.Namespace) -> ExportConfig:
    bucket = _required_value(args, "bucket", "R2_BUCKET", "bucket or R2_BUCKET")
    endpoint_url = _required_value(args, "endpoint_url", "R2_ENDPOINT_URL", "endpoint URL or R2_ENDPOINT_URL")
    output_dir = _required_path(args, "output_dir", "R2_OUTPUT_DIR", "output directory or R2_OUTPUT_DIR")
    checkpoint_db = _required_path(args, "checkpoint_db", "R2_CHECKPOINT_DB", "checkpoint database or R2_CHECKPOINT_DB")

    return ExportConfig(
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


def _build_dataset_config(args: argparse.Namespace) -> BuildDatasetConfig:
    input_dir = _required_path(args, "input_dir", "R2_TRAINING_INPUT_DIR", "training input directory or R2_TRAINING_INPUT_DIR")
    output_path = _required_path(args, "output_path", "R2_TRAINING_OUTPUT_PATH", "training output path or R2_TRAINING_OUTPUT_PATH")
    manifest_path = _optional_path(args, "manifest_path", "R2_TRAINING_MANIFEST_PATH")
    if manifest_path is None:
        manifest_path = output_path.with_name(f"{output_path.name}.manifest.json")

    max_uncompressed_gb = _optional_float(args, "max_uncompressed_gb", "R2_TRAINING_MAX_UNCOMPRESSED_GB")
    max_uncompressed_bytes = DEFAULT_TRAINING_MAX_UNCOMPRESSED_BYTES
    if max_uncompressed_gb is not None:
        max_uncompressed_bytes = int(max_uncompressed_gb * 1024 * 1024 * 1024)

    return BuildDatasetConfig(
        input_dir=input_dir,
        output_path=output_path,
        manifest_path=manifest_path,
        max_uncompressed_bytes=max_uncompressed_bytes,
        random_seed=_optional_int(args, "random_seed", "R2_TRAINING_RANDOM_SEED", 42) or 42,
        overwrite=_optional_bool(args, "overwrite", "R2_TRAINING_OVERWRITE", default=False),
    )


def _build_training_config(args: argparse.Namespace) -> TrainingConfig:
    events_input_path = _optional_path(args, "events_input_path", "R2_TRAIN_EVENTS_PATH")
    events_input_dir = _optional_path(args, "events_input_dir", "R2_TRAIN_EVENTS_DIR")
    labeled_input_path = _optional_path(args, "labeled_input_path", "R2_TRAIN_LABELED_PATH")
    labeled_input_dir = _optional_path(args, "labeled_input_dir", "R2_TRAIN_LABELED_DIR")
    output_dir = _required_path(args, "output_dir", "R2_TRAIN_OUTPUT_DIR", "training output directory or R2_TRAIN_OUTPUT_DIR")

    if events_input_path is None and events_input_dir is None:
        events_input_dir = _default_train_events_input_dir()
    if labeled_input_path is None and labeled_input_dir is None:
        labeled_input_path = _default_train_labeled_input_path()

    if events_input_path is None and events_input_dir is None:
        raise ValueError(
            "missing required setting: events input path/dir or R2_TRAIN_EVENTS_PATH/R2_TRAIN_EVENTS_DIR"
        )
    if events_input_path is not None and events_input_dir is not None:
        raise ValueError("provide only one of --events-input-path or --events-input-dir")
    if labeled_input_path is not None and labeled_input_dir is not None:
        raise ValueError("provide only one of --labeled-input-path or --labeled-input-dir")

    sample_max_uncompressed_gb = _optional_float(
        args,
        "sample_max_uncompressed_gb",
        "R2_TRAIN_SAMPLE_MAX_UNCOMPRESSED_GB",
    )
    sample_max_uncompressed_bytes = None
    if sample_max_uncompressed_gb is not None:
        sample_max_uncompressed_bytes = int(sample_max_uncompressed_gb * 1024 * 1024 * 1024)

    holdout_mode = _env_or_arg(args, "holdout_mode", "R2_TRAIN_HOLDOUT_MODE") or "group_time"

    return TrainingConfig(
        events_input_path=events_input_path,
        output_dir=output_dir,
        events_input_dir=events_input_dir,
        labeled_input_path=labeled_input_path,
        labeled_input_dir=labeled_input_dir,
        window_seconds=_optional_int(args, "window_seconds", "R2_TRAIN_WINDOW_SECONDS", 300) or 300,
        validation_fraction=_optional_float(args, "validation_fraction", "R2_TRAIN_VALIDATION_FRACTION", 0.15) or 0.15,
        test_fraction=_optional_float(args, "test_fraction", "R2_TRAIN_TEST_FRACTION", 0.15) or 0.15,
        min_validation_positives=_optional_int(
            args,
            "min_validation_positives",
            "R2_TRAIN_MIN_VALIDATION_POSITIVES",
            100,
        ) or 100,
        min_test_positives=_optional_int(
            args,
            "min_test_positives",
            "R2_TRAIN_MIN_TEST_POSITIVES",
            100,
        ) or 100,
        target_precision=_optional_float(args, "target_precision", "R2_TRAIN_TARGET_PRECISION", 0.95) or 0.95,
        target_recall_floor=_optional_float(args, "target_recall_floor", "R2_TRAIN_TARGET_RECALL_FLOOR", 0.1) or 0.1,
        anomaly_fraction=_optional_float(args, "anomaly_fraction", "R2_TRAIN_ANOMALY_FRACTION", 0.01) or 0.01,
        sample_max_uncompressed_bytes=sample_max_uncompressed_bytes,
        max_unlabeled_ratio=_optional_int(args, "max_unlabeled_ratio", "R2_TRAIN_MAX_UNLABELED_RATIO"),
        max_unlabeled_rows=_optional_int(args, "max_unlabeled_rows", "R2_TRAIN_MAX_UNLABELED_ROWS"),
        model=_env_or_arg(args, "model", "R2_TRAIN_MODEL") or "catboost",
        holdout_mode=holdout_mode,
        no_name_features=_optional_tristate_bool(args, "no_name_features", "R2_TRAIN_NO_NAME_FEATURES", default=True),
        no_standard_meta_features=_optional_tristate_bool(
            args,
            "no_standard_meta_features",
            "R2_TRAIN_NO_STANDARD_META_FEATURES",
            default=True,
        ),
        no_identity_features=_optional_bool(args, "no_identity_features", "R2_TRAIN_NO_IDENTITY_FEATURES", default=False),
        strip_eventai_debug_features=_optional_tristate_bool(
            args,
            "strip_eventai_debug_features",
            "R2_TRAIN_STRIP_EVENTAI_DEBUG_FEATURES",
            default=True,
        ),
        cat_feature_dropout=_optional_float(args, "cat_feature_dropout", "R2_TRAIN_CAT_FEATURE_DROPOUT", 0.3) or 0.3,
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
            config = _build_export_config(args)
        except ValueError as error:
            parser.error(str(error))
        pipeline = ExportPipeline(config)
        pipeline.run()
        return

    if args.command == "build-dataset":
        try:
            config = _build_dataset_config(args)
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

    if args.command == "import-detections":
        EventAIConverter(
            EventAIConversionConfig(
                input_path=args.input_path,
                output_path=args.output_path,
                overwrite=args.overwrite,
            )
        ).run()
        return

    if args.command == "import-labeled-payloads":
        LabeledPayloadConverter(
            LabeledPayloadConversionConfig(
                input_path=args.input_path,
                input_dir=args.input_dir,
                output_path=args.output_path,
                overwrite=args.overwrite,
            )
        ).run()
        return

    if args.command == "train":
        try:
            config = _build_training_config(args)
        except ValueError as error:
            parser.error(str(error))
        TrainingPipeline(config).run()
        return

    if args.command == "score":
        import csv
        import sys

        scorer = RowScorer.from_artifact_path(args.model_path)
        threshold_override: float | None = args.threshold
        batch_size: int = args.batch_size or 1000

        input_handle = open(args.input_path, "r", encoding="utf-8", newline="") if args.input_path else sys.stdin  # noqa: WPS515
        output_handle = open(args.output_path, "w", encoding="utf-8", newline="") if args.output_path else sys.stdout  # noqa: WPS515
        try:
            reader = csv.DictReader(input_handle)
            first_row = next(iter(reader), None)
            if first_row is None:
                return
            fieldnames = list(reader.fieldnames or first_row.keys()) + ["suspicious_score", "is_suspicious"]
            writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
            writer.writeheader()

            batch: list[dict[str, str]] = [first_row]
            for row in reader:
                batch.append(row)
                if len(batch) >= batch_size:
                    results = scorer.score_batch(batch, threshold_override=threshold_override)
                    for original_row, result in zip(batch, results):
                        original_row["suspicious_score"] = f"{result.score:.6f}"
                        original_row["is_suspicious"] = "1" if result.is_suspicious else "0"
                        writer.writerow(original_row)
                    batch = []
            if batch:
                results = scorer.score_batch(batch, threshold_override=threshold_override)
                for original_row, result in zip(batch, results):
                    original_row["suspicious_score"] = f"{result.score:.6f}"
                    original_row["is_suspicious"] = "1" if result.is_suspicious else "0"
                    writer.writerow(original_row)
        finally:
            if args.input_path:
                input_handle.close()
            if args.output_path:
                output_handle.close()
        return

    if args.command == "score-event":
        import sys

        scorer = RowScorer.from_artifact_path(args.model_path)
        input_handle = open(args.input_path, "r", encoding="utf-8") if args.input_path else sys.stdin  # noqa: WPS515
        output_handle = open(args.output_path, "w", encoding="utf-8") if args.output_path else sys.stdout  # noqa: WPS515
        try:
            payload = json.load(input_handle)
            scored_payload = scorer.score_event_payload(payload, threshold_override=args.threshold)
            json.dump(scored_payload, output_handle, indent=2 if args.pretty else None)
            output_handle.write("\n")
        finally:
            if args.input_path:
                input_handle.close()
            if args.output_path:
                output_handle.close()
        return

    if args.command == "serve":
        from .server import serve  # noqa: PLC0415
        serve(
            model_path=args.model_path,
            host=args.host,
            port=args.port,
            threshold=args.threshold,
            log_requests=args.log_requests,
        )
        return


if __name__ == "__main__":
    main()
