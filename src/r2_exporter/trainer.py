from __future__ import annotations

import csv
import gzip
import json
import logging
import math
import pickle
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import TrainingConfig


LOGGER = logging.getLogger(__name__)
FEATURE_SCHEMA_VERSION = "v1"


@dataclass(frozen=True)
class WindowExample:
    window_id: str
    group_id: str
    server_id: str
    license: str
    bucket_index: int
    start_timestamp: int
    end_timestamp: int
    label: int
    source_membership: tuple[str, ...]
    features: dict[str, float]


class _WindowAccumulator:
    def __init__(self, server_id: str, license_value: str, bucket_index: int) -> None:
        self.server_id = server_id
        self.license = license_value
        self.bucket_index = bucket_index
        self._row_signatures: set[tuple[str, ...]] = set()
        self._source_membership: set[str] = set()
        self._events: list[tuple[int, int, str, tuple[float, float, float] | None]] = []
        self._sequence = 0
        self._event_counts: Counter[str] = Counter()
        self._record_counts: Counter[str] = Counter()
        self._payload_token_counts: Counter[str] = Counter()
        self._raw_row_count = 0
        self._deduped_row_count = 0
        self._duplicate_row_count = 0
        self._payload_value_count_total = 0
        self._payload_char_count_total = 0
        self._logged_in_true_count = 0
        self._logged_in_present_count = 0
        self._admin_true_count = 0
        self._admin_present_count = 0
        self._time_since_values: list[float] = []
        self._state_key_count_total = 0
        self._weapons_count_total = 0
        self._shots_count_total = 0
        self._extra_key_count_total = 0
        self._source_values: set[str] = set()
        self._valid_coord_count = 0

    def mark_source(self, source_name: str) -> None:
        self._source_membership.add(source_name)

    def add_row(self, row: dict[str, str]) -> None:
        self._raw_row_count += 1
        signature = _row_signature(row)
        if signature in self._row_signatures:
            self._duplicate_row_count += 1
            return

        self._row_signatures.add(signature)
        self._deduped_row_count += 1

        timestamp = _parse_int(row.get("timestamp"))
        if timestamp is None:
            timestamp = 0

        event_name = row.get("event_name", "")
        record_name = row.get("record_name", "")
        self._event_counts[event_name] += 1
        self._record_counts[record_name] += 1

        source_value = row.get("source", "")
        if source_value:
            self._source_values.add(source_value)

        payload_tokens, payload_value_count, payload_char_count = _payload_tokens(row.get("payload_json", ""))
        self._payload_value_count_total += payload_value_count
        self._payload_char_count_total += payload_char_count
        for token in payload_tokens:
            self._payload_token_counts[token] += 1

        logged_in = _parse_bool(row.get("meta_logged_in"))
        if logged_in is not None:
            self._logged_in_present_count += 1
            if logged_in:
                self._logged_in_true_count += 1

        is_admin = _parse_bool(row.get("meta_is_admin"))
        if is_admin is not None:
            self._admin_present_count += 1
            if is_admin:
                self._admin_true_count += 1

        time_since_initialised = _parse_float(row.get("meta_time_since_initialised"))
        if time_since_initialised is not None:
            self._time_since_values.append(time_since_initialised)

        self._state_key_count_total += _json_key_count(row.get("meta_state_json", "{}"))
        self._weapons_count_total += _json_list_count(row.get("meta_weapons_json", "[]"))
        self._shots_count_total += _json_list_count(row.get("meta_shots_json", "[]"))
        self._extra_key_count_total += _json_key_count(row.get("meta_extra_json", "{}"))

        coords = _parse_coords(row)
        if coords is not None:
            self._valid_coord_count += 1

        self._events.append((timestamp, self._sequence, event_name, coords))
        self._sequence += 1

    def to_example(self, label: int) -> WindowExample:
        sorted_events = sorted(self._events, key=lambda value: (value[0], value[1]))
        timestamps = [value[0] for value in sorted_events]
        start_timestamp = timestamps[0] if timestamps else 0
        end_timestamp = timestamps[-1] if timestamps else 0
        gaps = [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]

        total_path_length = 0.0
        net_displacement = 0.0
        valid_points = [value[3] for value in sorted_events if value[3] is not None]
        if len(valid_points) >= 2:
            net_displacement = _distance(valid_points[0], valid_points[-1])
            total_path_length = sum(_distance(first, second) for first, second in zip(valid_points, valid_points[1:]))

        feature_map: dict[str, float] = {
            "raw_row_count": float(self._raw_row_count),
            "deduped_row_count": float(self._deduped_row_count),
            "duplicate_row_count": float(self._duplicate_row_count),
            "distinct_event_name_count": float(len(self._event_counts)),
            "distinct_record_name_count": float(len(self._record_counts)),
            "distinct_source_count": float(len(self._source_values)),
            "window_duration_ms": float(end_timestamp - start_timestamp),
            "mean_inter_event_gap_ms": _mean(gaps),
            "max_inter_event_gap_ms": float(max(gaps)) if gaps else 0.0,
            "min_inter_event_gap_ms": float(min(gaps)) if gaps else 0.0,
            "logged_in_true_fraction": _safe_fraction(self._logged_in_true_count, self._logged_in_present_count),
            "admin_true_fraction": _safe_fraction(self._admin_true_count, self._admin_present_count),
            "avg_time_since_initialised": _mean(self._time_since_values),
            "max_time_since_initialised": float(max(self._time_since_values)) if self._time_since_values else 0.0,
            "payload_value_count_total": float(self._payload_value_count_total),
            "payload_char_count_total": float(self._payload_char_count_total),
            "state_key_count_total": float(self._state_key_count_total),
            "weapons_count_total": float(self._weapons_count_total),
            "shots_count_total": float(self._shots_count_total),
            "extra_key_count_total": float(self._extra_key_count_total),
            "valid_coord_count": float(self._valid_coord_count),
            "net_displacement": net_displacement,
            "total_path_length": total_path_length,
            "top_event_ratio": _safe_fraction(max(self._event_counts.values()) if self._event_counts else 0, self._deduped_row_count),
        }

        for event_name, count in self._event_counts.items():
            feature_map[f"event_name={event_name}"] = float(count)

        for record_name, count in self._record_counts.items():
            feature_map[f"record_name={record_name}"] = float(count)

        for token, count in self._payload_token_counts.items():
            feature_map[f"payload_token={token}"] = float(count)

        for first, second in zip(sorted_events, sorted_events[1:]):
            feature_map[f"event_bigram={first[2]}->{second[2]}"] = feature_map.get(
                f"event_bigram={first[2]}->{second[2]}",
                0.0,
            ) + 1.0

        return WindowExample(
            window_id=f"{self.server_id}|{self.license}|{self.bucket_index}",
            group_id=f"{self.server_id}|{self.license}",
            server_id=self.server_id,
            license=self.license,
            bucket_index=self.bucket_index,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            label=label,
            source_membership=tuple(sorted(self._source_membership)),
            features=feature_map,
        )


class TrainingPipeline:
    def __init__(self, config: TrainingConfig) -> None:
        self._config = config

    def run(self) -> dict[str, Any]:
        self._validate_config()
        run_dir = self._prepare_run_dir()
        examples, data_manifest = build_training_examples(
            mixed_input_path=self._config.mixed_input_path,
            suspicious_input_path=self._config.suspicious_input_path,
            window_seconds=self._config.window_seconds,
        )
        if not examples:
            raise ValueError("no windowed training examples were built from the provided inputs")

        split_assignments = assign_group_splits(
            examples,
            validation_fraction=self._config.validation_fraction,
            test_fraction=self._config.test_fraction,
            random_seed=self._config.random_seed,
        )
        split_examples = {
            "train": [example for example in examples if split_assignments[example.group_id] == "train"],
            "validation": [example for example in examples if split_assignments[example.group_id] == "validation"],
            "test": [example for example in examples if split_assignments[example.group_id] == "test"],
        }

        sklearn = _import_training_dependencies()
        hasher = sklearn["FeatureHasher"](n_features=2**20, input_type="dict", alternate_sign=False)

        mode = "supervised" if any(example.label == 1 for example in examples) else "mixed_only_anomaly"
        if mode == "supervised":
            _ensure_split_has_both_classes("train", split_examples["train"])
            _ensure_split_has_both_classes("validation", split_examples["validation"])
            _ensure_split_has_both_classes("test", split_examples["test"])
            model, metrics = self._run_supervised_training(split_examples, hasher, sklearn)
        else:
            model, metrics = self._run_mixed_only_training(split_examples, hasher, sklearn)

        config_payload = _json_safe(
            {
                "mixed_input_path": self._config.mixed_input_path,
                "suspicious_input_path": self._config.suspicious_input_path,
                "output_dir": self._config.output_dir,
                "window_seconds": self._config.window_seconds,
                "anomaly_fraction": self._config.anomaly_fraction,
                "validation_fraction": self._config.validation_fraction,
                "test_fraction": self._config.test_fraction,
                "target_precision": self._config.target_precision,
                "random_seed": self._config.random_seed,
                "overwrite": self._config.overwrite,
            }
        )
        manifest_payload = _json_safe(
            {
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "data": data_manifest,
                "mode": mode,
                "split_counts": {
                    split_name: {
                        "windows": len(items),
                        "positives": sum(item.label for item in items),
                        "negatives": len(items) - sum(item.label for item in items),
                        "groups": len({item.group_id for item in items}),
                    }
                    for split_name, items in split_examples.items()
                },
            }
        )
        artifact = {
            "model": model,
            "feature_hasher": hasher,
            "threshold": threshold,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "target_precision": self._config.target_precision,
                "anomaly_fraction": self._config.anomaly_fraction,
                "window_seconds": self._config.window_seconds,
                "sklearn_version": sklearn["sklearn_version"],
            },
        }

        (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2, sort_keys=True), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8")
        with (run_dir / "model.pkl").open("wb") as handle:
            pickle.dump(artifact, handle)

        LOGGER.info("training complete run_dir=%s train_windows=%s validation_windows=%s test_windows=%s", run_dir, len(split_examples["train"]), len(split_examples["validation"]), len(split_examples["test"]))
        return {
            "run_dir": str(run_dir),
            "mode": mode,
            "metrics": metrics,
            "manifest": manifest_payload,
        }

    def _run_supervised_training(
        self,
        split_examples: dict[str, list[WindowExample]],
        hasher: Any,
        sklearn: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        model = sklearn["LogisticRegression"](
            max_iter=1000,
            solver="saga",
            class_weight="balanced",
            random_state=self._config.random_seed,
        )

        x_train = hasher.transform([example.features for example in split_examples["train"]])
        y_train = [example.label for example in split_examples["train"]]
        model.fit(x_train, y_train)

        validation_scores = list(model.predict_proba(hasher.transform([example.features for example in split_examples["validation"]]))[:, 1])
        threshold, threshold_target_met = select_threshold_for_precision(
            y_true=[example.label for example in split_examples["validation"]],
            scores=validation_scores,
            target_precision=self._config.target_precision,
        )

        metrics = {
            "mode": "supervised",
            "train": compute_binary_metrics(
                y_true=[example.label for example in split_examples["train"]],
                scores=list(model.predict_proba(x_train)[:, 1]),
                threshold=threshold,
                average_precision_score=sklearn["average_precision_score"],
                roc_auc_score=sklearn["roc_auc_score"],
            ),
            "validation": compute_binary_metrics(
                y_true=[example.label for example in split_examples["validation"]],
                scores=validation_scores,
                threshold=threshold,
                average_precision_score=sklearn["average_precision_score"],
                roc_auc_score=sklearn["roc_auc_score"],
            ),
            "test": compute_binary_metrics(
                y_true=[example.label for example in split_examples["test"]],
                scores=list(model.predict_proba(hasher.transform([example.features for example in split_examples["test"]]))[:, 1]),
                threshold=threshold,
                average_precision_score=sklearn["average_precision_score"],
                roc_auc_score=sklearn["roc_auc_score"],
            ),
            "selected_threshold": threshold,
            "target_precision": self._config.target_precision,
            "target_precision_met": threshold_target_met,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
        }
        return model, metrics

    def _run_mixed_only_training(
        self,
        split_examples: dict[str, list[WindowExample]],
        hasher: Any,
        sklearn: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        model = sklearn["IsolationForest"](
            n_estimators=200,
            contamination=self._config.anomaly_fraction,
            random_state=self._config.random_seed,
        )

        x_train = hasher.transform([example.features for example in split_examples["train"]])
        model.fit(x_train)

        train_scores = anomaly_scores(model, x_train)
        validation_scores = anomaly_scores(model, hasher.transform([example.features for example in split_examples["validation"]]))
        test_scores = anomaly_scores(model, hasher.transform([example.features for example in split_examples["test"]]))
        threshold = percentile(train_scores, 1.0 - self._config.anomaly_fraction)

        metrics = {
            "mode": "mixed_only_anomaly",
            "anomaly_fraction": self._config.anomaly_fraction,
            "selected_threshold": threshold,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "train": anomaly_summary(train_scores, threshold),
            "validation": anomaly_summary(validation_scores, threshold),
            "test": anomaly_summary(test_scores, threshold),
        }
        return model, metrics

    def _validate_config(self) -> None:
        if self._config.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not 0 < self._config.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if not 0 < self._config.test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1")
        if self._config.validation_fraction + self._config.test_fraction >= 1:
            raise ValueError("validation_fraction plus test_fraction must be less than 1")
        if not 0 < self._config.target_precision <= 1:
            raise ValueError("target_precision must be between 0 and 1")
        if not 0 < self._config.anomaly_fraction < 0.5:
            raise ValueError("anomaly_fraction must be between 0 and 0.5")

    def _prepare_run_dir(self) -> Path:
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = self._config.output_dir / run_name
        if run_dir.exists() and not self._config.overwrite:
            raise FileExistsError(f"training run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=self._config.overwrite)
        return run_dir


def build_training_examples(
    mixed_input_path: Path,
    suspicious_input_path: Path | None,
    window_seconds: int,
) -> tuple[list[WindowExample], dict[str, Any]]:
    window_millis = window_seconds * 1000
    windows: dict[tuple[str, str, int], _WindowAccumulator] = {}
    stats: dict[str, dict[str, int]] = {
        "mixed": {"rows_read": 0, "rows_skipped": 0},
        "suspicious": {"rows_read": 0, "rows_skipped": 0},
    }

    def ingest(path: Path, source_name: str) -> None:
        with _open_csv_reader(path) as reader:
            for row in reader:
                stats[source_name]["rows_read"] += 1
                server_id = row.get("server_id", "")
                license_value = row.get("license", "")
                timestamp = _parse_int(row.get("timestamp"))
                if not server_id or not license_value or timestamp is None:
                    stats[source_name]["rows_skipped"] += 1
                    continue

                bucket_index = timestamp // window_millis
                key = (server_id, license_value, bucket_index)
                accumulator = windows.get(key)
                if accumulator is None:
                    accumulator = _WindowAccumulator(server_id=server_id, license_value=license_value, bucket_index=bucket_index)
                    windows[key] = accumulator
                accumulator.mark_source(source_name)
                accumulator.add_row(row)

    ingest(mixed_input_path, "mixed")
    if suspicious_input_path is not None:
        ingest(suspicious_input_path, "suspicious")

    examples = [
        accumulator.to_example(label=1 if "suspicious" in accumulator._source_membership else 0)
        for accumulator in windows.values()
    ]
    examples.sort(key=lambda item: (item.bucket_index, item.server_id, item.license))

    overlap_count = sum(1 for item in examples if set(item.source_membership) == {"mixed", "suspicious"})
    manifest = {
        "mixed_input_path": str(mixed_input_path),
        "suspicious_input_path": str(suspicious_input_path) if suspicious_input_path is not None else None,
        "window_seconds": window_seconds,
        "rows": stats,
        "windows_total": len(examples),
        "positive_windows": sum(item.label for item in examples),
        "negative_windows": len(examples) - sum(item.label for item in examples),
        "overlapping_windows": overlap_count,
    }
    return examples, manifest


def assign_group_splits(
    examples: list[WindowExample],
    validation_fraction: float,
    test_fraction: float,
    random_seed: int,
) -> dict[str, str]:
    groups = sorted({example.group_id for example in examples})
    if not groups:
        return {}

    import random

    shuffled_groups = list(groups)
    random.Random(random_seed).shuffle(shuffled_groups)

    group_count = len(shuffled_groups)
    test_count = int(round(group_count * test_fraction))
    validation_count = int(round(group_count * validation_fraction))

    if group_count >= 3:
        test_count = max(1, test_count)
        validation_count = max(1, validation_count)
        while test_count + validation_count >= group_count:
            if validation_count >= test_count and validation_count > 1:
                validation_count -= 1
            elif test_count > 1:
                test_count -= 1
            else:
                break

    assignments: dict[str, str] = {}
    for index, group_id in enumerate(shuffled_groups):
        if index < test_count:
            assignments[group_id] = "test"
        elif index < test_count + validation_count:
            assignments[group_id] = "validation"
        else:
            assignments[group_id] = "train"
    return assignments


def select_threshold_for_precision(y_true: list[int], scores: list[float], target_precision: float) -> tuple[float, bool]:
    candidates = sorted(set(scores), reverse=True)
    best_threshold: float | None = None
    best_recall = -1.0
    for threshold in candidates:
        tp, fp, _, fn = _confusion_counts(y_true, scores, threshold)
        precision = _safe_fraction(tp, tp + fp)
        recall = _safe_fraction(tp, tp + fn)
        if precision >= target_precision and recall > best_recall:
            best_threshold = threshold
            best_recall = recall

    if best_threshold is None:
        return 1.0, False
    return float(best_threshold), True


def compute_binary_metrics(
    y_true: list[int],
    scores: list[float],
    threshold: float,
    average_precision_score: Any,
    roc_auc_score: Any,
) -> dict[str, Any]:
    tp, fp, tn, fn = _confusion_counts(y_true, scores, threshold)
    precision = _safe_fraction(tp, tp + fp)
    recall = _safe_fraction(tp, tp + fn)
    metrics = {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": _safe_fraction(2 * precision * recall, precision + recall) if precision + recall else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "positive_rate": _safe_fraction(sum(y_true), len(y_true)),
    }
    try:
        metrics["average_precision"] = float(average_precision_score(y_true, scores))
    except Exception:
        metrics["average_precision"] = None
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
    except Exception:
        metrics["roc_auc"] = None
    return metrics


def _ensure_split_has_both_classes(split_name: str, examples: list[WindowExample]) -> None:
    labels = {example.label for example in examples}
    if len(labels) < 2:
        raise ValueError(
            f"{split_name} split does not contain both classes after grouped splitting; "
            f"windows={len(examples)} labels={sorted(labels)}"
        )


def _import_training_dependencies() -> dict[str, Any]:
    try:
        import sklearn
        from sklearn.feature_extraction import FeatureHasher
        from sklearn.ensemble import IsolationForest
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as error:
        raise RuntimeError(
            "The `train` command requires the optional `train` dependency set.\n"
            "Install it in this repo's virtualenv, then rerun the command:\n\n"
            ".venv/bin/python -m pip install -e '.[train]'"
        ) from error

    return {
        "sklearn_version": sklearn.__version__,
        "FeatureHasher": FeatureHasher,
        "IsolationForest": IsolationForest,
        "LogisticRegression": LogisticRegression,
        "average_precision_score": average_precision_score,
        "roc_auc_score": roc_auc_score,
    }


def _open_csv_reader(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"training input does not exist: {path}")
    if path.suffix == ".gz":
        handle = gzip.open(path, mode="rt", encoding="utf-8", newline="")
    else:
        handle = path.open(mode="r", encoding="utf-8", newline="")
    return _CsvReaderContext(handle)


class _CsvReaderContext:
    def __init__(self, handle: Any) -> None:
        self._handle = handle
        self._reader = csv.DictReader(handle)

    def __enter__(self) -> csv.DictReader:
        return self._reader

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._handle.close()


def _row_signature(row: dict[str, str]) -> tuple[str, ...]:
    return (
        row.get("server_id", ""),
        row.get("event_name", ""),
        row.get("record_name", ""),
        row.get("source", ""),
        row.get("license", ""),
        row.get("timestamp", ""),
        row.get("payload_json", ""),
        row.get("meta_logged_in", ""),
        row.get("meta_is_admin", ""),
        row.get("meta_time_since_initialised", ""),
        row.get("meta_coords_x", ""),
        row.get("meta_coords_y", ""),
        row.get("meta_coords_z", ""),
        row.get("meta_state_json", ""),
        row.get("meta_weapons_json", ""),
        row.get("meta_shots_json", ""),
        row.get("meta_extra_json", ""),
    )


def _payload_tokens(payload_json: str) -> tuple[list[str], int, int]:
    value = _load_json(payload_json, [])
    if not isinstance(value, list):
        return [], 0, len(payload_json)

    tokens: list[str] = []
    for item in value:
        if isinstance(item, str):
            tokens.append(item)
            parts = [part for part in item.split(":") if part]
            if parts:
                tokens.append(f"prefix:{parts[0]}")
            if len(parts) >= 2:
                tokens.append(f"action:{parts[0]}:{parts[1]}")
            for part in parts:
                if part.isdigit():
                    tokens.append("numeric_tail")
                else:
                    tokens.append(f"part:{part}")
        elif item is not None:
            tokens.append(f"type:{type(item).__name__}")
    return tokens, len(value), len(payload_json)


def _parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    return None


def _parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def _parse_coords(row: dict[str, str]) -> tuple[float, float, float] | None:
    x_value = _parse_float(row.get("meta_coords_x"))
    y_value = _parse_float(row.get("meta_coords_y"))
    z_value = _parse_float(row.get("meta_coords_z"))
    if x_value is None or y_value is None or z_value is None:
        return None
    return (x_value, y_value, z_value)


def _json_key_count(raw_value: str) -> int:
    value = _load_json(raw_value, {})
    if isinstance(value, dict):
        return len(value)
    return 0


def _json_list_count(raw_value: str) -> int:
    value = _load_json(raw_value, [])
    if isinstance(value, list):
        return len(value)
    return 0


def _load_json(raw_value: str, default: Any) -> Any:
    try:
        return json.loads(raw_value)
    except Exception:
        return default


def _safe_fraction(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _mean(values: list[float] | list[int]) -> float:
    if not values:
        return 0.0
    return float(sum(values)) / float(len(values))


def _distance(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    return math.sqrt(
        (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2 + (first[2] - second[2]) ** 2
    )


def _confusion_counts(y_true: list[int], scores: list[float], threshold: float) -> tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for label, score in zip(y_true, scores):
        predicted_positive = score >= threshold
        if predicted_positive and label == 1:
            tp += 1
        elif predicted_positive and label == 0:
            fp += 1
        elif not predicted_positive and label == 0:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def anomaly_scores(model: Any, features: Any) -> list[float]:
    return [-float(value) for value in model.score_samples(features)]


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if quantile <= 0:
        return float(ordered[0])
    if quantile >= 1:
        return float(ordered[-1])
    index = min(len(ordered) - 1, max(0, int(math.ceil(quantile * len(ordered))) - 1))
    return float(ordered[index])


def anomaly_summary(scores: list[float], threshold: float) -> dict[str, Any]:
    if not scores:
        return {
            "windows": 0,
            "mean_score": 0.0,
            "min_score": 0.0,
            "max_score": 0.0,
            "threshold": threshold,
            "flagged_windows": 0,
            "flagged_fraction": 0.0,
        }

    flagged = sum(1 for score in scores if score >= threshold)
    return {
        "windows": len(scores),
        "mean_score": _mean(scores),
        "min_score": float(min(scores)),
        "max_score": float(max(scores)),
        "threshold": threshold,
        "flagged_windows": flagged,
        "flagged_fraction": _safe_fraction(flagged, len(scores)),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value