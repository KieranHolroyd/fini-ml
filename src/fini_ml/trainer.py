from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import os
import pickle
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import TrainingConfig
from .feature_schema import FEATURE_SCHEMA_VERSION, RowFeaturizer
from .training_data import discover_partition_files


LOGGER = logging.getLogger(__name__)

_INGEST_WORKERS: int = min((os.cpu_count() or 4), 16)
_WORKER_CHUNK_ROWS: int = 100_000  # rows per mini-batch in workers — limits Python float lifetime
_IDENTITY_FIELDS: frozenset[str] = frozenset({"server_id", "license", "source"})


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


@dataclass(frozen=True)
class EventExample:
    source_key: str
    group_id: str
    label: int
    features: tuple[Any, ...]


@dataclass
class EventDataset:
    """Memory-efficient columnar event dataset for supervised CatBoost training.

    Replaces ``list[EventExample]``.  Using numpy float32 for numeric features
    and object arrays of Python strings for categoricals reduces peak memory by
    ~10× compared to storing 12 M Python ``EventExample`` objects.

    All arrays have the same first dimension N (number of events).
    """

    num_features: np.ndarray  # float32  (N, N_NUM_FEATURES) — all-numeric feature matrix
    labels: np.ndarray        # int8     (N,) — 0 = negative, 1 = positive (suspicious)
    group_ids: np.ndarray     # object   (N,) — "serverId|license", used for train/val/test split
    timestamps: np.ndarray    # int64    (N,) — event timestamps used for time-aware grouped splitting
    event_families: np.ndarray  # object (N,) — event-family keys used for stricter holdouts

    def __len__(self) -> int:
        return int(self.labels.shape[0])


class TrainingPipeline:
    def __init__(self, config: TrainingConfig) -> None:
        self._config = config

    def run(self) -> dict[str, Any]:
        self._validate_config()
        run_dir = self._prepare_run_dir()
        has_supervised = (
            self._config.labeled_input_path is not None
            or self._config.labeled_input_dir is not None
        )
        sklearn = _import_training_dependencies(
            model=self._config.model if has_supervised else "none"
        )

        if has_supervised:
            dataset, data_manifest, featurizer = build_event_examples(
                events_input_path=self._config.events_input_path,
                events_input_dir=self._config.events_input_dir,
                labeled_input_path=self._config.labeled_input_path,
                labeled_input_dir=self._config.labeled_input_dir,
                sample_max_uncompressed_bytes=self._config.sample_max_uncompressed_bytes,
                max_unlabeled_ratio=self._config.max_unlabeled_ratio,
                random_seed=self._config.random_seed,
                no_name_features=self._config.no_name_features,
                no_standard_meta_features=self._config.no_standard_meta_features,
                no_identity_features=self._config.no_identity_features,
                strip_eventai_debug_features=self._config.strip_eventai_debug_features,
                max_unlabeled_rows=self._config.max_unlabeled_rows,
            )
            if len(dataset) == 0:
                raise ValueError("no training event examples were built from the provided inputs")
            train_mask, val_mask, test_mask = assign_event_split_mask(
                dataset,
                validation_fraction=self._config.validation_fraction,
                test_fraction=self._config.test_fraction,
                random_seed=self._config.random_seed,
                holdout_mode=self._config.holdout_mode,
                min_validation_positives=self._config.min_validation_positives,
                min_test_positives=self._config.min_test_positives,
            )
            split_masks = {"train": train_mask, "validation": val_mask, "test": test_mask}
            mode = "supervised"
            _ensure_labels_have_both_classes("train", dataset.labels[train_mask])
            _ensure_labels_have_both_classes("validation", dataset.labels[val_mask])
            _ensure_labels_have_both_classes("test", dataset.labels[test_mask])
            model, metrics = self._run_supervised_training(
                dataset, train_mask, val_mask, test_mask, featurizer, sklearn
            )
            artifact_featurizer_key = "row_featurizer"
            artifact_featurizer_value = featurizer
            schema_version = FEATURE_SCHEMA_VERSION
            split_count_key = "events"
        else:
            examples, data_manifest = build_training_examples(
                events_input_path=self._config.events_input_path,
                events_input_dir=self._config.events_input_dir,
                labeled_input_path=None,
                labeled_input_dir=None,
                window_seconds=self._config.window_seconds,
                sample_max_uncompressed_bytes=self._config.sample_max_uncompressed_bytes,
                random_seed=self._config.random_seed,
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
                "train": [e for e in examples if split_assignments[e.group_id] == "train"],
                "validation": [e for e in examples if split_assignments[e.group_id] == "validation"],
                "test": [e for e in examples if split_assignments[e.group_id] == "test"],
            }
            mode = "mixed_only_anomaly"
            hasher = sklearn["FeatureHasher"](n_features=2**20, input_type="dict", alternate_sign=False)
            model, metrics = self._run_mixed_only_training(split_examples, hasher, sklearn)
            artifact_featurizer_key = "feature_hasher"
            artifact_featurizer_value = hasher
            schema_version = "v1"
            split_count_key = "windows"
            # For manifest: build split_masks shape-alike from split_examples
            split_masks = None

        config_payload = _json_safe(
            {
                "events_input_path": self._config.events_input_path,
                "events_input_dir": self._config.events_input_dir,
                "labeled_input_path": self._config.labeled_input_path,
                "labeled_input_dir": self._config.labeled_input_dir,
                "output_dir": self._config.output_dir,
                "window_seconds": self._config.window_seconds,
                "anomaly_fraction": self._config.anomaly_fraction,
                "validation_fraction": self._config.validation_fraction,
                "test_fraction": self._config.test_fraction,
                "min_validation_positives": self._config.min_validation_positives,
                "min_test_positives": self._config.min_test_positives,
                "target_precision": self._config.target_precision,
                "target_recall_floor": self._config.target_recall_floor,
                "sample_max_uncompressed_bytes": self._config.sample_max_uncompressed_bytes,
                "max_unlabeled_ratio": self._config.max_unlabeled_ratio,
                "model": self._config.model,
                "holdout_mode": self._config.holdout_mode,
                "no_name_features": self._config.no_name_features,
                "no_standard_meta_features": self._config.no_standard_meta_features,
                "no_identity_features": self._config.no_identity_features,
                "strip_eventai_debug_features": self._config.strip_eventai_debug_features,
                "random_seed": self._config.random_seed,
                "overwrite": self._config.overwrite,
            }
        )
        manifest_payload = _json_safe(
            {
                "feature_schema_version": schema_version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "data": data_manifest,
                "mode": mode,
                "split_counts": (
                    {
                        name: {
                            split_count_key: int(mask.sum()),
                            "positives": int(dataset.labels[mask].sum()),
                            "negatives": int((dataset.labels[mask] == 0).sum()),
                            "groups": len(set(str(g) for g in dataset.group_ids[mask])),
                        }
                        for name, mask in split_masks.items()
                    }
                    if split_masks is not None
                    else {
                        split_name: {
                            split_count_key: len(items),
                            "positives": sum(item.label for item in items),
                            "negatives": len(items) - sum(item.label for item in items),
                            "groups": len({item.group_id for item in items}),
                        }
                        for split_name, items in split_examples.items()
                    }
                ),
            }
        )
        selected_threshold = metrics.get("selected_threshold", 0.0)
        artifact = {
            "model": model,
            "model_backend": metrics.get("model_backend", "catboost"),
            artifact_featurizer_key: artifact_featurizer_value,
            "threshold": selected_threshold,
            "feature_schema_version": schema_version,
            "metadata": {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "mode": mode,
                "model_family": metrics.get("model_family", "isolation_forest"),
                "training_device": metrics.get("training_device", "cpu"),
                "target_precision": self._config.target_precision,
                "anomaly_fraction": self._config.anomaly_fraction,
                "window_seconds": self._config.window_seconds,
                "sample_max_uncompressed_bytes": self._config.sample_max_uncompressed_bytes,
                "sklearn_version": sklearn["sklearn_version"],
                "catboost_version": sklearn.get("catboost_version"),
                "xgboost_version": sklearn.get("xgboost_version"),
            },
        }

        (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2, sort_keys=True), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps(_json_safe(metrics), indent=2, sort_keys=True), encoding="utf-8")
        (run_dir / "manifest.json").write_text(json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8")
        with (run_dir / "model.pkl").open("wb") as handle:
            pickle.dump(artifact, handle)

        LOGGER.info(
            "training complete run_dir=%s mode=%s train=%s validation=%s test=%s",
            run_dir,
            mode,
            int(train_mask.sum()) if split_masks is not None else len(split_examples["train"]),
            int(val_mask.sum()) if split_masks is not None else len(split_examples["validation"]),
            int(test_mask.sum()) if split_masks is not None else len(split_examples["test"]),
        )
        return {
            "run_dir": str(run_dir),
            "mode": mode,
            "metrics": metrics,
            "manifest": manifest_payload,
        }

    def _run_supervised_training(
        self,
        dataset: EventDataset,
        train_mask: np.ndarray,
        val_mask: np.ndarray,
        test_mask: np.ndarray,
        featurizer: RowFeaturizer,
        sklearn: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        y_train = dataset.labels[train_mask].tolist()
        y_validation = dataset.labels[val_mask].tolist()
        y_test = dataset.labels[test_mask].tolist()

        pos_count = int(dataset.labels[train_mask].sum())
        neg_count = int(train_mask.sum()) - pos_count
        scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

        model_choice = self._config.model
        LOGGER.info(
            "fitting %s — scale_pos_weight=%.2f train_positives=%d train_negatives=%d",
            model_choice, scale_pos_weight, pos_count, neg_count,
        )

        if model_choice == "catboost":
            CatBoostPool = sklearn["CatBoostPool"]
            FeaturesData = sklearn["FeaturesData"]

            def make_pool(mask: np.ndarray) -> Any:
                """Build a CatBoost Pool from a boolean row mask.

                Uses ``FeaturesData`` to pass float32 numeric features directly
                without boxing them to Python float objects (≈ 8× memory saving
                vs a mixed numpy object array).  All features are numeric — name
                risk is encoded as 0/1 floats by ``RowFeaturizer``.
                """
                num = np.ascontiguousarray(dataset.num_features[mask])  # float32 (K, N_NUM)
                labels = dataset.labels[mask].tolist()
                return CatBoostPool(
                    data=FeaturesData(
                        num_feature_data=num,
                        num_feature_names=featurizer.NUM_FEATURE_NAMES,
                    ),
                    label=labels,
                )

            LOGGER.info(
                "building pools — train=%s validation=%s test=%s",
                f"{int(train_mask.sum()):,}",
                f"{int(val_mask.sum()):,}",
                f"{int(test_mask.sum()):,}",
            )
            pool_train = make_pool(train_mask)
            LOGGER.info("  train pool built")
            pool_validation = make_pool(val_mask)
            LOGGER.info("  validation pool built")
            pool_test = make_pool(test_mask)
            LOGGER.info("  test pool built")

            model, training_device = _fit_catboost_classifier(
                catboost_classifier=sklearn["CatBoostClassifier"],
                pool_train=pool_train,
                pool_validation=pool_validation,
                scale_pos_weight=scale_pos_weight,
                random_seed=self._config.random_seed,
            )
            LOGGER.info("CatBoost training complete, device=%s", training_device)
            LOGGER.info("scoring train/validation/test splits")
            train_scores = _predict_positive_scores(model, pool_train)
            validation_scores = _predict_positive_scores(model, pool_validation)
            test_scores = _predict_positive_scores(model, pool_test)
            model_family = "catboost_per_event_classifier"
            model_backend = "catboost"
        else:
            x_train = np.ascontiguousarray(dataset.num_features[train_mask])
            x_val = np.ascontiguousarray(dataset.num_features[val_mask])
            x_test = np.ascontiguousarray(dataset.num_features[test_mask])

            if model_choice == "random_forest":
                model, training_device = _fit_random_forest(
                    x_train, y_train, scale_pos_weight, self._config.random_seed
                )
                model_family = "random_forest_per_event_classifier"
            elif model_choice == "hist_gradient_boosting":
                model, training_device = _fit_hist_gradient_boosting(
                    x_train, y_train, scale_pos_weight, self._config.random_seed
                )
                model_family = "hist_gradient_boosting_per_event_classifier"
            elif model_choice == "logistic_regression":
                model, training_device = _fit_logistic_regression(
                    x_train, y_train, scale_pos_weight, self._config.random_seed
                )
                model_family = "logistic_regression_per_event_classifier"
            elif model_choice == "xgboost":
                model, training_device = _fit_xgboost(
                    x_train, y_train, x_val, y_validation, scale_pos_weight, self._config.random_seed
                )
                model_family = "xgboost_per_event_classifier"
            else:
                raise ValueError(
                    f"unknown model: {model_choice!r}. "
                    "Valid options: catboost, random_forest, hist_gradient_boosting, logistic_regression, xgboost"
                )

            LOGGER.info("%s training complete", model_choice)
            LOGGER.info("scoring train/validation/test splits")
            train_scores = _predict_positive_scores(model, x_train)
            validation_scores = _predict_positive_scores(model, x_val)
            test_scores = _predict_positive_scores(model, x_test)
            model_backend = "xgboost" if model_choice == "xgboost" else "sklearn"

        LOGGER.info("selecting decision threshold — validation_size=%d", len(y_validation))
        threshold, threshold_target_met = select_threshold_for_precision(
            y_true=y_validation,
            scores=validation_scores,
            target_precision=self._config.target_precision,
            target_recall_floor=self._config.target_recall_floor,
        )

        metrics = {
            "mode": "supervised",
            "model_family": model_family,
            "model_backend": model_backend,
            "training_device": training_device,
            "scale_pos_weight": scale_pos_weight,
            "train": compute_binary_metrics(
                y_true=y_train,
                scores=train_scores,
                threshold=threshold,
                average_precision_score=sklearn["average_precision_score"],
                roc_auc_score=sklearn["roc_auc_score"],
            ),
            "validation": compute_binary_metrics(
                y_true=y_validation,
                scores=validation_scores,
                threshold=threshold,
                average_precision_score=sklearn["average_precision_score"],
                roc_auc_score=sklearn["roc_auc_score"],
            ),
            "test": compute_binary_metrics(
                y_true=y_test,
                scores=test_scores,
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
        if self._config.events_input_path is None and self._config.events_input_dir is None:
            raise ValueError("either events_input_path or events_input_dir must be provided")
        if self._config.events_input_path is not None and self._config.events_input_dir is not None:
            raise ValueError("events_input_path and events_input_dir are mutually exclusive")
        if self._config.labeled_input_path is not None and self._config.labeled_input_dir is not None:
            raise ValueError("labeled_input_path and labeled_input_dir are mutually exclusive")
        if self._config.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not 0 < self._config.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if not 0 < self._config.test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1")
        if self._config.validation_fraction + self._config.test_fraction >= 1:
            raise ValueError("validation_fraction plus test_fraction must be less than 1")
        if self._config.min_validation_positives < 0:
            raise ValueError("min_validation_positives must be non-negative")
        if self._config.min_test_positives < 0:
            raise ValueError("min_test_positives must be non-negative")
        if not 0 < self._config.target_precision <= 1:
            raise ValueError("target_precision must be between 0 and 1")
        if not 0 <= self._config.target_recall_floor < 1:
            raise ValueError("target_recall_floor must be between 0 and 1")
        if not 0 < self._config.anomaly_fraction < 0.5:
            raise ValueError("anomaly_fraction must be between 0 and 0.5")
        if self._config.sample_max_uncompressed_bytes is not None and self._config.sample_max_uncompressed_bytes <= 0:
            raise ValueError("sample_max_uncompressed_bytes must be positive when provided")
        if self._config.max_unlabeled_ratio is not None and self._config.max_unlabeled_ratio <= 0:
            raise ValueError("max_unlabeled_ratio must be positive when provided")
        valid_models = {"catboost", "random_forest", "hist_gradient_boosting", "logistic_regression", "xgboost"}
        if self._config.model not in valid_models:
            raise ValueError(
                f"model must be one of {sorted(valid_models)}, got {self._config.model!r}"
            )
        valid_holdout_modes = {"group_time", "event_family_time"}
        if self._config.holdout_mode not in valid_holdout_modes:
            raise ValueError(
                f"holdout_mode must be one of {sorted(valid_holdout_modes)}, got {self._config.holdout_mode!r}"
            )

    def _prepare_run_dir(self) -> Path:
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = self._config.output_dir / run_name
        if run_dir.exists() and not self._config.overwrite:
            raise FileExistsError(f"training run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=self._config.overwrite)
        return run_dir


def build_training_examples(
    events_input_path: Path | None,
    events_input_dir: Path | None,
    labeled_input_path: Path | None,
    labeled_input_dir: Path | None,
    window_seconds: int,
    sample_max_uncompressed_bytes: int | None,
    random_seed: int,
) -> tuple[list[WindowExample], dict[str, Any]]:
    window_millis = window_seconds * 1000
    windows: dict[tuple[str, str, int], _WindowAccumulator] = {}
    stats: dict[str, dict[str, int | list[str] | None]] = {
        "events": {
            "rows_read": 0,
            "rows_skipped": 0,
            "partitions_discovered": 0,
            "partitions_selected": 0,
            "uncompressed_bytes_read": 0,
            "selected_partitions": [],
            "input_path": str(events_input_path) if events_input_path is not None else None,
            "input_dir": str(events_input_dir) if events_input_dir is not None else None,
        },
        "labeled": {
            "rows_read": 0,
            "rows_skipped": 0,
            "partitions_discovered": 0,
            "partitions_selected": 0,
            "uncompressed_bytes_read": 0,
            "selected_partitions": [],
            "input_path": str(labeled_input_path) if labeled_input_path is not None else None,
            "input_dir": str(labeled_input_dir) if labeled_input_dir is not None else None,
        },
    }

    def ingest(path: Path, source_name: str) -> None:
        with _open_csv_reader(path) as reader:
            for row in reader:
                stats[source_name]["rows_read"] += 1
                stats[source_name]["uncompressed_bytes_read"] += _estimated_row_bytes(row)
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

    def ingest_source(path: Path | None, input_dir: Path | None, source_name: str, seed_offset: int) -> None:
        if path is not None:
            ingest(path, source_name)
            return
        if input_dir is None:
            return

        partitions = discover_partition_files(input_dir)
        stats[source_name]["partitions_discovered"] = len(partitions)
        if not partitions:
            raise ValueError(f"no partition files found under {input_dir}")

        shuffled = list(partitions)
        random.Random(random_seed + seed_offset).shuffle(shuffled)

        sampled_bytes = 0
        selected_paths = stats[source_name]["selected_partitions"]
        for partition in shuffled:
            if sample_max_uncompressed_bytes is not None and sampled_bytes >= sample_max_uncompressed_bytes:
                break
            ingest(partition.path, source_name)
            selected_paths.append(str(partition.path))
            stats[source_name]["partitions_selected"] += 1
            sampled_bytes = int(stats[source_name]["uncompressed_bytes_read"])
        if stats[source_name]["partitions_selected"] == 0:
            raise ValueError(f"no partition data was sampled from {input_dir}; increase the sample budget")

    ingest_source(events_input_path, events_input_dir, "events", seed_offset=0)
    ingest_source(labeled_input_path, labeled_input_dir, "labeled", seed_offset=1)

    examples = [
        accumulator.to_example(label=1 if "labeled" in accumulator._source_membership else 0)
        for accumulator in windows.values()
    ]
    examples.sort(key=lambda item: (item.bucket_index, item.server_id, item.license))

    overlap_count = sum(1 for item in examples if set(item.source_membership) == {"events", "labeled"})
    manifest = {
        "events_input_path": str(events_input_path) if events_input_path is not None else None,
        "events_input_dir": str(events_input_dir) if events_input_dir is not None else None,
        "labeled_input_path": str(labeled_input_path) if labeled_input_path is not None else None,
        "labeled_input_dir": str(labeled_input_dir) if labeled_input_dir is not None else None,
        "window_seconds": window_seconds,
        "sample_max_uncompressed_bytes": sample_max_uncompressed_bytes,
        "random_seed": random_seed,
        "rows": stats,
        "windows_total": len(examples),
        "positive_windows": sum(item.label for item in examples),
        "negative_windows": len(examples) - sum(item.label for item in examples),
        "overlapping_windows": overlap_count,
    }
    return examples, manifest


def assign_group_splits(
    examples: list[Any],
    validation_fraction: float,
    test_fraction: float,
    random_seed: int,
) -> dict[str, str]:
    group_latest_timestamps: dict[str, int] = {}
    for example in examples:
        latest_timestamp = int(getattr(example, "end_timestamp", getattr(example, "start_timestamp", 0)))
        current_latest = group_latest_timestamps.get(example.group_id)
        if current_latest is None or latest_timestamp > current_latest:
            group_latest_timestamps[example.group_id] = latest_timestamp

    groups = _time_ordered_groups(
        group_latest_timestamps=group_latest_timestamps,
        random_seed=random_seed,
    )
    if not groups:
        return {}

    group_count = len(groups)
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
    for index, group_id in enumerate(groups):
        if index < group_count - (test_count + validation_count):
            assignments[group_id] = "train"
        elif index < group_count - test_count:
            assignments[group_id] = "validation"
        else:
            assignments[group_id] = "test"
    return assignments


def assign_event_split_mask(
    dataset: EventDataset,
    validation_fraction: float,
    test_fraction: float,
    random_seed: int,
    holdout_mode: str = "group_time",
    min_validation_positives: int = 0,
    min_test_positives: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(train_mask, val_mask, test_mask)`` boolean arrays for *dataset*.

    Groups (server_id|license pairs) are kept together so no group leaks across
    splits.  Logic mirrors ``assign_group_splits``.
    """
    if holdout_mode == "group_time":
        holdout_keys = dataset.group_ids
    elif holdout_mode == "event_family_time":
        holdout_keys = dataset.event_families
    else:
        raise ValueError(f"unsupported holdout_mode: {holdout_mode}")

    unique_groups = _time_ordered_groups(
        group_latest_timestamps=_latest_timestamps_by_key(holdout_keys, dataset.timestamps),
        random_seed=random_seed,
    )
    if not unique_groups:
        z = np.zeros(len(dataset), dtype=bool)
        return z, z.copy(), z.copy()

    group_count = len(unique_groups)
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

    positive_counts_by_group = _positive_counts_by_key(holdout_keys, dataset.labels)
    total_counts_by_group = _total_counts_by_key(holdout_keys)
    train_end_index, validation_end_index = _find_split_boundaries(
        unique_groups=unique_groups,
        positive_counts_by_group=positive_counts_by_group,
        total_counts_by_group=total_counts_by_group,
        validation_count=validation_count,
        test_count=test_count,
        min_validation_positives=min_validation_positives,
        min_test_positives=min_test_positives,
    )

    if validation_end_index <= train_end_index:
        raise ValueError(
            "split assignment could not keep non-empty validation/test blocks after applying positive constraints"
        )

    group_to_split: dict[str, int] = {}  # 0 = train, 1 = validation, 2 = test
    for idx, gid in enumerate(unique_groups):
        if idx < train_end_index:
            group_to_split[gid] = 0
        elif idx < validation_end_index:
            group_to_split[gid] = 1
        else:
            group_to_split[gid] = 2

    split_arr = np.array([group_to_split[str(g)] for g in holdout_keys], dtype=np.int8)
    return split_arr == 0, split_arr == 1, split_arr == 2


def build_event_examples(
    events_input_path: Path | None,
    events_input_dir: Path | None,
    labeled_input_path: Path | None,
    labeled_input_dir: Path | None,
    sample_max_uncompressed_bytes: int | None,
    max_unlabeled_ratio: int | None,
    random_seed: int,
    no_name_features: bool = True,
    no_standard_meta_features: bool = True,
    no_identity_features: bool = False,
    strip_eventai_debug_features: bool = True,
    max_unlabeled_rows: int | None = None,
) -> tuple[EventDataset, dict[str, Any], RowFeaturizer]:
    """Build a columnar ``EventDataset`` for the supervised CatBoost path.

    Suspicious events are ingested first (no budget cap), then mixed events up
    to *sample_max_uncompressed_bytes*.  Negatives are optionally undersampled
    to at most ``max_unlabeled_ratio * n_positives``.  When *max_unlabeled_rows*
    is set, partition selection is capped so that at most that many negative
    rows are read in total (each partition is limited to
    ``ceil(max_unlabeled_rows / n_selected)`` rows).

    Workers fill pre-allocated float32 buffers so Python float objects never
    accumulate — peak memory scales with the output array size, not the input.
    """
    n_num = len(RowFeaturizer.NUM_FEATURE_NAMES)

    # Per-source chunk lists: each entry is (num, event_names, record_names, group_ids, timestamps)
    _Chunk = tuple
    pos_chunks: list[_Chunk] = []
    neg_chunks: list[_Chunk] = []

    stats: dict[str, dict[str, Any]] = {
        "mixed": {
            "rows_read": 0,
            "rows_skipped": 0,
            "partitions_discovered": 0,
            "partitions_selected": 0,
            "uncompressed_bytes_read": 0,
            "selected_partitions": [],
            "input_path": str(events_input_path) if events_input_path is not None else None,
            "input_dir": str(events_input_dir) if events_input_dir is not None else None,
        },
        "suspicious": {
            "rows_read": 0,
            "rows_skipped": 0,
            "partitions_discovered": 0,
            "partitions_selected": 0,
            "uncompressed_bytes_read": 0,
            "selected_partitions": [],
            "input_path": str(labeled_input_path) if labeled_input_path is not None else None,
            "input_dir": str(labeled_input_dir) if labeled_input_dir is not None else None,
        },
    }

    def _collect_chunks(
        source_name: str,
        chunks_target: list,
        results: list,
    ) -> None:
        """Merge worker numpy results into chunks_target and update stats."""
        for num, event_names, record_names, group_ids, timestamps, rows_read, rows_skipped, bytes_read in results:
            stats[source_name]["rows_read"] += rows_read
            stats[source_name]["rows_skipped"] += rows_skipped
            stats[source_name]["uncompressed_bytes_read"] += bytes_read
            if num.shape[0] > 0:
                chunks_target.append((num, event_names, record_names, group_ids, timestamps))

    def ingest_csv(path: Path, source_name: str, label: int, chunks_target: list) -> None:
        LOGGER.info("ingesting %s from %s using %d workers", source_name, path, _INGEST_WORKERS)
        if path.suffix == ".gz":
            result = _ingest_csv_worker(
                str(path),
                label,
                strip_identity=no_identity_features,
                strip_eventai_debug_features=strip_eventai_debug_features,
                no_standard_meta_features=no_standard_meta_features,
            )
            _collect_chunks(source_name, chunks_target, [result])
        else:
            chunks = _csv_chunk_offsets(path, _INGEST_WORKERS)
            with path.open("r", encoding="utf-8") as fh:
                header = next(csv.reader([fh.readline()]))
            LOGGER.info("  %s: splitting into %d chunks", source_name, len(chunks))
            with ProcessPoolExecutor(max_workers=_INGEST_WORKERS) as pool:
                futures = [
                    pool.submit(
                        _ingest_csv_worker,
                        str(path),
                        label,
                        start,
                        end,
                        header,
                        no_identity_features,
                        strip_eventai_debug_features,
                        no_standard_meta_features,
                    )
                    for start, end in chunks
                ]
                completed = 0
                worker_results = []
                for fut in as_completed(futures):
                    result = fut.result()
                    worker_results.append(result)
                    completed += 1
                    LOGGER.info(
                        "  %s: %d/%d chunks done (%s rows kept so far)",
                        source_name, completed, len(chunks),
                        f"{sum(r[0].shape[0] for r in worker_results):,}",
                    )
            _collect_chunks(source_name, chunks_target, worker_results)
        LOGGER.info(
            "  %s done: %s rows read, %s kept, %s skipped",
            source_name,
            f"{stats[source_name]['rows_read']:,}",
            f"{sum(c[0].shape[0] for c in chunks_target):,}",
            f"{stats[source_name]['rows_skipped']:,}",
        )

    def ingest_source(
        path: Path | None,
        input_dir: Path | None,
        source_name: str,
        label: int,
        chunks_target: list,
        seed_offset: int,
        budget: int | None,
        max_rows: int | None = None,
    ) -> None:
        if path is not None:
            ingest_csv(path, source_name, label, chunks_target)
            return
        if input_dir is None:
            return

        partitions = discover_partition_files(input_dir)
        stats[source_name]["partitions_discovered"] = len(partitions)
        if not partitions:
            raise ValueError(f"no partition files found under {input_dir}")

        shuffled = list(partitions)
        random.Random(random_seed + seed_offset).shuffle(shuffled)

        selected: list[Path] = []
        sampled_bytes = 0
        for partition in shuffled:
            if budget is not None and sampled_bytes >= budget:
                break
            if max_rows is not None and len(selected) * _WORKER_CHUNK_ROWS >= max_rows:
                break
            selected.append(partition.path)
            stats[source_name]["selected_partitions"].append(str(partition.path))
            stats[source_name]["partitions_selected"] += 1
            sampled_bytes += partition.path.stat().st_size * (5 if partition.path.suffix == ".gz" else 1)
        if not selected:
            raise ValueError(f"no partition data was sampled from {input_dir}; increase the sample budget")

        # Distribute per-worker row cap so total kept ≈ max_rows
        rows_per_worker = math.ceil(max_rows / len(selected)) if max_rows is not None else None

        LOGGER.info(
            "ingesting %s from %d partition files using %d workers%s",
            source_name, len(selected), _INGEST_WORKERS,
            f" (cap {rows_per_worker:,} rows/partition)" if rows_per_worker is not None else "",
        )
        with ProcessPoolExecutor(max_workers=_INGEST_WORKERS) as pool:
            futures = {
                pool.submit(
                    _ingest_csv_worker,
                    str(p),
                    label,
                    strip_identity=no_identity_features,
                    strip_eventai_debug_features=strip_eventai_debug_features,
                    no_standard_meta_features=no_standard_meta_features,
                    max_rows=rows_per_worker,
                ): p
                for p in selected
            }
            completed = 0
            worker_results = []
            for fut in as_completed(futures):
                result = fut.result()
                worker_results.append(result)
                completed += 1
                LOGGER.info(
                    "  %s: %d/%d partitions done (%s rows kept so far)",
                    source_name, completed, len(selected),
                    f"{sum(r[0].shape[0] for r in worker_results):,}",
                )
        _collect_chunks(source_name, chunks_target, worker_results)
        LOGGER.info(
            "  %s done: %s rows read, %s kept, %s skipped",
            source_name,
            f"{stats[source_name]['rows_read']:,}",
            f"{sum(c[0].shape[0] for c in chunks_target):,}",
            f"{stats[source_name]['rows_skipped']:,}",
        )

    # Suspicious first (no budget cap — always small)
    ingest_source(labeled_input_path, labeled_input_dir, "suspicious", label=1,
                  chunks_target=pos_chunks, seed_offset=1, budget=None)
    # Mixed second (apply budget and optional row cap)
    ingest_source(events_input_path, events_input_dir, "mixed", label=0,
                  chunks_target=neg_chunks, seed_offset=0, budget=sample_max_uncompressed_bytes,
                  max_rows=max_unlabeled_rows)

    def _merge(chunks: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not chunks:
            e = np.empty(0, dtype=object)
            return np.empty((0, n_num - 2), dtype=np.float32), e, e.copy(), e.copy(), np.empty(0, dtype=np.int64)
        return (
            np.concatenate([c[0] for c in chunks], axis=0),
            np.concatenate([c[1] for c in chunks], axis=0),
            np.concatenate([c[2] for c in chunks], axis=0),
            np.concatenate([c[3] for c in chunks], axis=0),
            np.concatenate([c[4] for c in chunks], axis=0),
        )

    pos_num_behav, pos_event_names, pos_record_names, pos_gids, pos_timestamps = _merge(pos_chunks)
    neg_num_behav, neg_event_names, neg_record_names, neg_gids, neg_timestamps = _merge(neg_chunks)
    n_pos = pos_num_behav.shape[0]
    n_neg = neg_num_behav.shape[0]
    pos_event_families = np.array([_event_family_from_name(str(name)) for name in pos_event_names], dtype=object)
    neg_event_families = np.array([_event_family_from_name(str(name)) for name in neg_event_names], dtype=object)

    if max_unlabeled_ratio is not None and n_pos > 0 and n_neg > max_unlabeled_ratio * n_pos:
        max_neg = max_unlabeled_ratio * n_pos
        LOGGER.info(
            "undersampling negatives from %d to %d (max_unlabeled_ratio=%d, positives=%d)",
            n_neg, max_neg, max_unlabeled_ratio, n_pos,
        )
        idx = np.array(
            sorted(random.Random(random_seed).sample(range(n_neg), max_neg)), dtype=np.intp
        )
        neg_num_behav = neg_num_behav[idx]
        neg_event_names = neg_event_names[idx]
        neg_record_names = neg_record_names[idx]
        neg_gids = neg_gids[idx]
        neg_timestamps = neg_timestamps[idx]
        neg_event_families = neg_event_families[idx]
        n_neg = max_neg

    # Compute risk sets: names that appear exclusively among positives
    if no_name_features:
        exclusive_event_names: frozenset[str] = frozenset()
        exclusive_record_names: frozenset[str] = frozenset()
        LOGGER.info("risk sets — suppressed by no_name_features flag")
    else:
        exclusive_event_names = frozenset(pos_event_names) - frozenset(neg_event_names)
        exclusive_record_names = frozenset(pos_record_names) - frozenset(neg_record_names)
        LOGGER.info(
            "risk sets — exclusive_event_names=%d exclusive_record_names=%d",
            len(exclusive_event_names), len(exclusive_record_names),
        )
    featurizer = RowFeaturizer(
        suspicious_event_names=exclusive_event_names,
        suspicious_record_names=exclusive_record_names,
        no_standard_meta_features=no_standard_meta_features,
    )

    # Vectorised risk encoding: prepend 2 columns to behavioural features
    def _risk_col(names: np.ndarray, risk_set: frozenset) -> np.ndarray:
        out = np.zeros(len(names), dtype=np.float32)
        for i, n in enumerate(names):
            if n in risk_set:
                out[i] = 1.0
        return out

    pos_event_risk = _risk_col(pos_event_names, exclusive_event_names)
    pos_record_risk = _risk_col(pos_record_names, exclusive_record_names)
    neg_event_risk = _risk_col(neg_event_names, exclusive_event_names)
    neg_record_risk = _risk_col(neg_record_names, exclusive_record_names)

    pos_num = np.column_stack([pos_event_risk, pos_record_risk, pos_num_behav]).astype(np.float32) if n_pos > 0 else np.empty((0, n_num), dtype=np.float32)
    neg_num = np.column_stack([neg_event_risk, neg_record_risk, neg_num_behav]).astype(np.float32) if n_neg > 0 else np.empty((0, n_num), dtype=np.float32)

    if n_pos + n_neg == 0:
        dataset = EventDataset(
            num_features=np.empty((0, n_num), dtype=np.float32),
            labels=np.empty(0, dtype=np.int8),
            group_ids=np.empty(0, dtype=object),
            timestamps=np.empty(0, dtype=np.int64),
            event_families=np.empty(0, dtype=object),
        )
    else:
        all_num = np.concatenate([pos_num, neg_num], axis=0)
        all_gids = np.concatenate([pos_gids, neg_gids], axis=0)
        all_timestamps = np.concatenate([pos_timestamps, neg_timestamps], axis=0)
        all_event_families = np.concatenate([pos_event_families, neg_event_families], axis=0)
        all_labels = np.concatenate([
            np.ones(n_pos, dtype=np.int8),
            np.zeros(n_neg, dtype=np.int8),
        ], axis=0)
        perm = np.random.default_rng(random_seed).permutation(len(all_labels))
        dataset = EventDataset(
            num_features=all_num[perm],
            labels=all_labels[perm],
            group_ids=all_gids[perm],
            timestamps=all_timestamps[perm],
            event_families=all_event_families[perm],
        )

    negative_event_names = frozenset(str(name) for name in neg_event_names)
    positive_event_counts = Counter(str(name) for name in pos_event_names)
    positive_family_counts = Counter(str(name) for name in pos_event_families)
    negative_event_families = frozenset(str(name) for name in neg_event_families)
    shared_event_names = set(positive_event_counts) & negative_event_names
    positive_only_event_names = set(positive_event_counts) - negative_event_names
    shared_event_families = set(positive_family_counts) & negative_event_families
    positive_only_event_families = set(positive_family_counts) - negative_event_families

    manifest = {
        "events_input_path": str(events_input_path) if events_input_path is not None else None,
        "events_input_dir": str(events_input_dir) if events_input_dir is not None else None,
        "labeled_input_path": str(labeled_input_path) if labeled_input_path is not None else None,
        "labeled_input_dir": str(labeled_input_dir) if labeled_input_dir is not None else None,
        "sample_max_uncompressed_bytes": sample_max_uncompressed_bytes,
        "max_unlabeled_ratio": max_unlabeled_ratio,
        "random_seed": random_seed,
        "rows": stats,
        "total_events": len(dataset),
        "positive_events": int(n_pos),
        "negative_events": int(n_neg),
        "leakage_analysis": {
            "strip_eventai_debug_features": strip_eventai_debug_features,
            "shared_event_name_count": len(shared_event_names),
            "positive_only_event_name_count": len(positive_only_event_names),
            "shared_event_family_count": len(shared_event_families),
            "positive_only_event_family_count": len(positive_only_event_families),
            "no_standard_meta_features": no_standard_meta_features,
            "top_positive_only_event_names": [
                [name, int(positive_event_counts[name])]
                for name in sorted(positive_only_event_names, key=lambda item: positive_event_counts[item], reverse=True)[:10]
            ],
            "top_shared_event_names": [
                [name, int(positive_event_counts[name])]
                for name in sorted(shared_event_names, key=lambda item: positive_event_counts[item], reverse=True)[:10]
            ],
            "top_positive_only_event_families": [
                [name, int(positive_family_counts[name])]
                for name in sorted(positive_only_event_families, key=lambda item: positive_family_counts[item], reverse=True)[:10]
            ],
            "top_shared_event_families": [
                [name, int(positive_family_counts[name])]
                for name in sorted(shared_event_families, key=lambda item: positive_family_counts[item], reverse=True)[:10]
            ],
        },
    }
    return dataset, manifest, featurizer


def _ensure_labels_have_both_classes(split_name: str, labels: np.ndarray) -> None:
    unique = set(int(x) for x in labels)
    if len(unique) < 2:
        raise ValueError(
            f"{split_name} split does not contain both classes after grouped splitting; "
            f"events={len(labels)} labels={sorted(unique)}"
        )


def _positive_counts_by_key(keys: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    positive_counts: dict[str, int] = {}
    for key, label in zip(keys.tolist(), labels.tolist()):
        if int(label) != 1:
            continue
        string_key = str(key)
        positive_counts[string_key] = positive_counts.get(string_key, 0) + 1
    return positive_counts


def _total_counts_by_key(keys: np.ndarray) -> dict[str, int]:
    total_counts: dict[str, int] = {}
    for key in keys.tolist():
        string_key = str(key)
        total_counts[string_key] = total_counts.get(string_key, 0) + 1
    return total_counts


def _find_split_boundaries(
    unique_groups: list[str],
    positive_counts_by_group: dict[str, int],
    total_counts_by_group: dict[str, int],
    validation_count: int,
    test_count: int,
    min_validation_positives: int,
    min_test_positives: int,
) -> tuple[int, int]:
    group_count = len(unique_groups)
    train_end_index = group_count - (validation_count + test_count)
    if group_count < 3:
        return train_end_index, group_count - test_count

    minimum_train_end_index = 1
    validation_end_index = group_count - test_count
    current_validation_positives = sum(
        positive_counts_by_group.get(group_id, 0)
        for group_id in unique_groups[train_end_index:validation_end_index]
    )
    current_test_positives = sum(
        positive_counts_by_group.get(group_id, 0)
        for group_id in unique_groups[validation_end_index:]
    )

    while train_end_index > minimum_train_end_index and current_test_positives < min_test_positives:
        validation_end_index -= 1
        current_test_positives += positive_counts_by_group.get(unique_groups[validation_end_index], 0)
        current_validation_positives -= positive_counts_by_group.get(unique_groups[validation_end_index], 0)

    while train_end_index > minimum_train_end_index and current_validation_positives < min_validation_positives:
        train_end_index -= 1
        current_validation_positives += positive_counts_by_group.get(unique_groups[train_end_index], 0)

    if current_validation_positives < min_validation_positives:
        raise ValueError(
            "validation split does not meet min_validation_positives under the requested chronological holdout"
        )
    if current_test_positives < min_test_positives:
        raise ValueError(
            "test split does not meet min_test_positives under the requested chronological holdout"
        )

    if min_validation_positives > 0 or min_test_positives > 0:
        train_positive_count = sum(
            positive_counts_by_group.get(group_id, 0)
            for group_id in unique_groups[:train_end_index]
        )
        train_total_count = sum(
            total_counts_by_group.get(group_id, 0)
            for group_id in unique_groups[:train_end_index]
        )
        train_negative_count = train_total_count - train_positive_count

        while train_end_index < validation_end_index - 1 and (train_positive_count == 0 or train_negative_count == 0):
            next_group_id = unique_groups[train_end_index]
            next_group_positives = positive_counts_by_group.get(next_group_id, 0)
            if current_validation_positives - next_group_positives < min_validation_positives:
                break

            next_group_total = total_counts_by_group.get(next_group_id, 0)
            train_end_index += 1
            train_positive_count += next_group_positives
            train_total_count += next_group_total
            train_negative_count = train_total_count - train_positive_count
            current_validation_positives -= next_group_positives

        if train_positive_count == 0 or train_negative_count == 0:
            raise ValueError(
                "train split does not contain both classes under the requested chronological holdout"
            )

    return train_end_index, validation_end_index


def select_threshold_for_precision(y_true: list[int], scores: list[float], target_precision: float, target_recall_floor: float = 0.0) -> tuple[float, bool]:
    """O(N log N) single-pass threshold selection.

    Sorts once by score descending, then walks the sorted list accumulating
    tp/fp counts.  Evaluating at each unique score requires a single pass
    rather than calling _confusion_counts (an O(N) scan) for every candidate.
    """
    total_pos = sum(y_true)
    if total_pos == 0:
        return 1.0, False

    # Sort (score, label) descending by score
    paired = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    n = len(paired)

    best_threshold_prec: float | None = None
    best_recall_prec = -1.0
    best_threshold_fallback: float | None = None
    best_precision_fallback = -1.0

    tp = fp = 0
    i = 0
    while i < n:
        current_score = paired[i][0]
        # Consume all ties at this score level
        while i < n and paired[i][0] == current_score:
            if paired[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        fn = total_pos - tp
        precision = _safe_fraction(tp, tp + fp)
        recall = _safe_fraction(tp, total_pos)
        if precision >= target_precision and recall > best_recall_prec:
            best_threshold_prec = current_score
            best_recall_prec = recall
        if target_recall_floor > 0 and recall >= target_recall_floor and precision > best_precision_fallback:
            best_threshold_fallback = current_score
            best_precision_fallback = precision

    if best_threshold_prec is not None:
        return float(best_threshold_prec), True
    if target_recall_floor > 0 and best_threshold_fallback is not None:
        return float(best_threshold_fallback), False
    return 1.0, False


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
        "score_distribution": summarize_score_distribution(scores),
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


def _import_training_dependencies(model: str = "catboost") -> dict[str, Any]:
    try:
        import sklearn
        from sklearn.ensemble import IsolationForest
        from sklearn.feature_extraction import FeatureHasher
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError as error:
        raise RuntimeError(
            "The `train` command requires the optional `train` dependency set.\n"
            "Install it in this repo's virtualenv, then rerun the command:\n\n"
            ".venv/bin/python -m pip install -e '.[train]'"
        ) from error

    result: dict[str, Any] = {
        "catboost_version": None,
        "xgboost_version": None,
        "CatBoostClassifier": None,
        "CatBoostPool": None,
        "FeaturesData": None,
        "sklearn_version": sklearn.__version__,
        "FeatureHasher": FeatureHasher,
        "IsolationForest": IsolationForest,
        "average_precision_score": average_precision_score,
        "roc_auc_score": roc_auc_score,
    }

    if model == "xgboost":
        try:
            import xgboost
        except ImportError as error:
            raise RuntimeError(
                "The `train` command with model='xgboost' requires XGBoost.\n"
                "Install it in this repo's virtualenv, then rerun the command:\n\n"
                ".venv/bin/python -m pip install -e '.[train]'"
            ) from error
        result["xgboost_version"] = xgboost.__version__

    if model == "catboost":
        try:
            import catboost
            from catboost import CatBoostClassifier
            from catboost import Pool as CatBoostPool
        except ImportError as error:
            raise RuntimeError(
                "The `train` command with model='catboost' requires CatBoost.\n"
                "Install it in this repo's virtualenv, then rerun the command:\n\n"
                ".venv/bin/python -m pip install -e '.[train]'"
            ) from error
        result.update({
            "catboost_version": catboost.__version__,
            "CatBoostClassifier": CatBoostClassifier,
            "CatBoostPool": CatBoostPool,
            "FeaturesData": catboost.FeaturesData,
        })

    return result


def _fit_random_forest(
    x_train: np.ndarray,
    y_train: list[int],
    scale_pos_weight: float,
    random_seed: int,
) -> tuple[Any, str]:
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
    model = RandomForestClassifier(
        n_estimators=500,
        class_weight={0: 1.0, 1: scale_pos_weight},
        n_jobs=-1,
        random_state=random_seed,
    )
    model.fit(x_train, y_train)
    return model, "cpu"


def _fit_hist_gradient_boosting(
    x_train: np.ndarray,
    y_train: list[int],
    scale_pos_weight: float,
    random_seed: int,
) -> tuple[Any, str]:
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
    sample_weight = np.where(
        np.array(y_train, dtype=np.int8) == 1, scale_pos_weight, 1.0
    ).astype(np.float32)
    model = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=8,
        learning_rate=0.05,
        early_stopping=False,
        random_state=random_seed,
    )
    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model, "cpu"


def _fit_logistic_regression(
    x_train: np.ndarray,
    y_train: list[int],
    scale_pos_weight: float,
    random_seed: int,
) -> tuple[Any, str]:
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from sklearn.pipeline import Pipeline  # noqa: PLC0415
    from sklearn.preprocessing import StandardScaler  # noqa: PLC0415
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            class_weight={0: 1.0, 1: scale_pos_weight},
            max_iter=1000,
            solver="lbfgs",
            random_state=random_seed,
        )),
    ])
    pipeline.fit(x_train, y_train)
    return pipeline, "cpu"


def _fit_xgboost(
    x_train: np.ndarray,
    y_train: list[int],
    x_val: np.ndarray,
    y_val: list[int],
    scale_pos_weight: float,
    random_seed: int,
) -> tuple[Any, str]:
    import xgboost as xgb  # noqa: PLC0415

    shared_kwargs: dict[str, Any] = {
        "n_estimators": 2000,
        "max_depth": 8,
        "learning_rate": 0.03,
        "scale_pos_weight": scale_pos_weight,
        "eval_metric": "aucpr",
        "early_stopping_rounds": 100,
        "random_state": random_seed,
        "n_jobs": -1,
        "tree_method": "hist",
    }
    fit_kwargs: dict[str, Any] = {
        "eval_set": [(x_val, np.array(y_val, dtype=np.int8))],
        "verbose": 100,
    }

    try:
        gpu_model = xgb.XGBClassifier(**shared_kwargs, device="cuda")
        gpu_model.fit(x_train, np.array(y_train, dtype=np.int8), **fit_kwargs)
        return gpu_model, "gpu"
    except Exception as error:
        LOGGER.warning("XGBoost GPU training unavailable, retrying on CPU: %s", error)

    cpu_model = xgb.XGBClassifier(**shared_kwargs, device="cpu")
    cpu_model.fit(x_train, np.array(y_train, dtype=np.int8), **fit_kwargs)
    return cpu_model, "cpu"


def _fit_catboost_classifier(
    catboost_classifier: Any,
    pool_train: Any,
    pool_validation: Any,
    scale_pos_weight: float,
    random_seed: int,
) -> tuple[Any, str]:
    shared_kwargs = {
        "iterations": 2000,
        "depth": 8,
        "learning_rate": 0.03,
        "loss_function": "Logloss",
        "eval_metric": "PRAUC",
        "scale_pos_weight": scale_pos_weight,
        "early_stopping_rounds": 100,
        "random_seed": random_seed,
        "verbose": 100,
        "allow_writing_files": False,
    }
    fit_kwargs = {
        "eval_set": pool_validation,
        "use_best_model": True,
    }

    gpu_model = catboost_classifier(
        **shared_kwargs,
        task_type="GPU",
        devices="0",
        gpu_ram_part=0.95,
    )
    try:
        gpu_model.fit(pool_train, **fit_kwargs)
        return gpu_model, "gpu"
    except Exception as error:
        LOGGER.warning("CatBoost GPU training unavailable, retrying on CPU: %s", error)

    cpu_model = catboost_classifier(
        **shared_kwargs,
        task_type="CPU",
    )
    cpu_model.fit(pool_train, **fit_kwargs)
    return cpu_model, "cpu"


def _predict_positive_scores(model: Any, features: Any) -> list[float]:
    return [float(score) for score in model.predict_proba(features)[:, 1]]


def summarize_score_distribution(scores: list[float]) -> dict[str, Any]:
    if not scores:
        return {
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "scores_ge_0_90": 0,
            "scores_ge_0_99": 0,
            "scores_eq_1_0": 0,
        }

    score_array = np.asarray(scores, dtype=np.float64)
    return {
        "count": int(score_array.size),
        "min": float(score_array.min()),
        "max": float(score_array.max()),
        "mean": float(score_array.mean()),
        "p50": float(np.quantile(score_array, 0.50)),
        "p90": float(np.quantile(score_array, 0.90)),
        "p95": float(np.quantile(score_array, 0.95)),
        "p99": float(np.quantile(score_array, 0.99)),
        "scores_ge_0_90": int(np.count_nonzero(score_array >= 0.90)),
        "scores_ge_0_99": int(np.count_nonzero(score_array >= 0.99)),
        "scores_eq_1_0": int(np.count_nonzero(score_array >= 1.0 - 1e-12)),
    }


def _latest_timestamps_by_key(keys: np.ndarray, timestamps: np.ndarray) -> dict[str, int]:
    latest_by_group: dict[str, int] = {}
    for key, timestamp in zip(keys.tolist(), timestamps.tolist()):
        group_key = str(key)
        timestamp_value = int(timestamp)
        current_latest = latest_by_group.get(group_key)
        if current_latest is None or timestamp_value > current_latest:
            latest_by_group[group_key] = timestamp_value
    return latest_by_group


def _time_ordered_groups(group_latest_timestamps: dict[str, int], random_seed: int) -> list[str]:
    if not group_latest_timestamps:
        return []

    grouped_by_timestamp: dict[int, list[str]] = {}
    for group_id, latest_timestamp in group_latest_timestamps.items():
        grouped_by_timestamp.setdefault(int(latest_timestamp), []).append(group_id)

    ordered_groups: list[str] = []
    for latest_timestamp in sorted(grouped_by_timestamp):
        groups_at_timestamp = sorted(grouped_by_timestamp[latest_timestamp])
        random.Random(random_seed ^ latest_timestamp).shuffle(groups_at_timestamp)
        ordered_groups.extend(groups_at_timestamp)
    return ordered_groups


def _csv_chunk_offsets(path: Path, n_chunks: int) -> list[tuple[int, int]]:
    """Split an uncompressed file into *n_chunks* byte ranges each starting at a line boundary."""
    size = path.stat().st_size
    if n_chunks <= 1 or size == 0:
        return [(0, size)]
    chunk_size = size // n_chunks
    starts = [0]
    with path.open("rb") as fh:
        for i in range(1, n_chunks):
            fh.seek(i * chunk_size)
            fh.readline()  # advance to the next complete line boundary
            pos = fh.tell()
            if pos >= size:
                break
            if not starts or pos != starts[-1]:
                starts.append(pos)
    ends = starts[1:] + [size]
    return list(zip(starts, ends))


def _ingest_csv_worker(
    path_str: str,
    label: int,
    start_byte: int = 0,
    end_byte: int | None = None,
    fieldnames: list[str] | None = None,
    strip_identity: bool = False,
    strip_eventai_debug_features: bool = True,
    no_standard_meta_features: bool = False,
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Featurize one file (or byte-range slice) and return compact numpy arrays.

    Returns:
        ``(num_features_no_risk, event_names, record_names, group_ids, timestamps, rows_read, rows_skipped, bytes_read)``

    ``num_features_no_risk`` is float32 (N, N_BEHAV) — behavioural features only,
    WITHOUT the event_name_risk / record_name_risk columns (those are prepended by
    the caller after computing risk sets from the full corpus).
    ``event_names`` and ``record_names`` are object (N,) raw strings.
    ``group_ids`` is object (N,).
    ``timestamps`` is int64 (N,) raw event timestamps used for time-aware grouped splitting.
    """
    csv.field_size_limit(10 * 1024 * 1024)
    # Behavioural features = NUM_FEATURE_NAMES minus the first two risk columns
    _BEHAV_NAMES = RowFeaturizer.NUM_FEATURE_NAMES[2:]
    n_behav = len(_BEHAV_NAMES)
    path = Path(path_str)

    if path.suffix == ".gz":
        handle: Any = gzip.open(path, mode="rt", encoding="utf-8", newline="")
        reader_src: Any = handle
        given_fieldnames = fieldnames
    elif end_byte is not None:
        with path.open("rb") as fh:
            fh.seek(start_byte)
            raw = fh.read(end_byte - start_byte)
        reader_src = io.StringIO(raw.decode("utf-8", errors="replace"))
        handle = None
        given_fieldnames = None if start_byte == 0 else fieldnames
    else:
        handle = path.open(mode="r", encoding="utf-8", newline="")
        reader_src = handle
        given_fieldnames = fieldnames

    # Pre-allocated mini-batch buffers
    buf_num = np.empty((_WORKER_CHUNK_ROWS, n_behav), dtype=np.float32)
    buf_event_names = np.empty(_WORKER_CHUNK_ROWS, dtype=object)
    buf_record_names = np.empty(_WORKER_CHUNK_ROWS, dtype=object)
    buf_timestamps = np.empty(_WORKER_CHUNK_ROWS, dtype=np.int64)
    buf_gids: list[str] = []
    buf_count = 0

    num_chunks: list[np.ndarray] = []
    event_name_chunks: list[np.ndarray] = []
    record_name_chunks: list[np.ndarray] = []
    timestamp_chunks: list[np.ndarray] = []
    gid_chunks: list[list[str]] = []

    rows_read = rows_skipped = bytes_read = rows_kept = 0

    # Featurizer with empty risk sets — we only use it for the behavioural slice
    _featurizer = RowFeaturizer(no_standard_meta_features=no_standard_meta_features)

    try:
        reader = csv.DictReader(reader_src, fieldnames=given_fieldnames)
        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except (csv.Error, EOFError):
                rows_skipped += 1
                LOGGER.warning("skipping truncated/corrupt row in %s", path_str)
                break
            rows_read += 1
            server_id = row.get("server_id") or ""
            license_value = row.get("license") or ""
            timestamp = _parse_int(row.get("timestamp"))
            if not server_id or not license_value:
                rows_skipped += 1
                continue
            try:
                normalized_row = row
                if label == 1 and strip_eventai_debug_features:
                    normalized_row = _strip_eventai_debug_artifacts(row)
                feat_row = {k: v for k, v in normalized_row.items() if k not in _IDENTITY_FIELDS} if strip_identity else normalized_row
                features = _featurizer.featurize(feat_row)
            except Exception:
                rows_skipped += 1
                continue
            # features[0]=event_name_risk(0), features[1]=record_name_risk(0), features[2:]=behavioural
            buf_num[buf_count] = features[2:]
            buf_event_names[buf_count] = row.get("event_name") or ""
            buf_record_names[buf_count] = row.get("record_name") or ""
            buf_timestamps[buf_count] = 0 if timestamp is None else int(timestamp)
            buf_gids.append(f"{server_id}|{license_value}")
            buf_count += 1
            rows_kept += 1
            bytes_read += _estimated_row_bytes(row)

            if max_rows is not None and rows_kept >= max_rows:
                break

            if buf_count == _WORKER_CHUNK_ROWS:
                num_chunks.append(buf_num.copy())
                event_name_chunks.append(buf_event_names.copy())
                record_name_chunks.append(buf_record_names.copy())
                timestamp_chunks.append(buf_timestamps.copy())
                gid_chunks.append(buf_gids)
                buf_gids = []
                buf_count = 0
    finally:
        if handle is not None:
            handle.close()

    if buf_count > 0:
        num_chunks.append(buf_num[:buf_count].copy())
        event_name_chunks.append(buf_event_names[:buf_count].copy())
        record_name_chunks.append(buf_record_names[:buf_count].copy())
        timestamp_chunks.append(buf_timestamps[:buf_count].copy())
        gid_chunks.append(buf_gids)

    n_behav_final = len(RowFeaturizer.NUM_FEATURE_NAMES) - 2
    if not num_chunks:
        empty_obj = np.empty(0, dtype=object)
        return (
            np.empty((0, n_behav_final), dtype=np.float32),
            empty_obj, empty_obj.copy(), empty_obj.copy(),
            np.empty(0, dtype=np.int64),
            rows_read, rows_skipped, bytes_read,
        )

    return (
        np.concatenate(num_chunks, axis=0),
        np.concatenate(event_name_chunks, axis=0),
        np.concatenate(record_name_chunks, axis=0),
        np.array([gid for chunk in gid_chunks for gid in chunk], dtype=object),
        np.concatenate(timestamp_chunks, axis=0),
        rows_read,
        rows_skipped,
        bytes_read,
    )


def _event_family_from_name(event_name: str) -> str:
    parts = [part for part in (event_name or "").split(":") if part]
    if len(parts) >= 2:
        return f"{parts[0]}:{parts[1]}"
    return event_name or ""


def _strip_eventai_debug_artifacts(row: dict[str, str]) -> dict[str, str]:
    cleaned = dict(row)

    payload_items = _load_json(cleaned.get("payload_json", "[]"), [])
    if isinstance(payload_items, list):
        payload_items = [
            item
            for item in payload_items
            if not (
                isinstance(item, str)
                and (
                    item.startswith("resource:")
                    or item.startswith("bad_item:")
                    or item.startswith("config_path:")
                )
            )
        ]
        cleaned["payload_json"] = json.dumps(payload_items, separators=(",", ":"), sort_keys=False)

    extra_meta = _load_json(cleaned.get("meta_extra_json", "{}"), {})
    if isinstance(extra_meta, dict):
        for key in (
            "eventai_type",
            "message",
            "resource",
            "bad_items_found",
            "config_paths",
            "debug_fields",
            "player_name",
            "ip",
            "discord",
            "fileid",
            "playerid",
            "screenshot",
            "identifiers",
            "raw_data",
            "raw_debugdata",
        ):
            extra_meta.pop(key, None)
        cleaned["meta_extra_json"] = json.dumps(extra_meta, separators=(",", ":"), sort_keys=True)

    return cleaned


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
        csv.field_size_limit(10 * 1024 * 1024)  # 10 MB — some payload fields are large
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


def _estimated_row_bytes(row: dict[str, str]) -> int:
    return sum(len((key or "").encode("utf-8")) + len(str(value if value is not None else "").encode("utf-8")) + 1 for key, value in row.items())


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