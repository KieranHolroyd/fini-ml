"""Real-time per-event scorer using a trained supervised artifact."""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .feature_schema import FEATURE_SCHEMA_VERSION, RowFeaturizer

LOGGER = logging.getLogger(__name__)

_KNOWN_META_FIELDS = frozenset({
    "loggedIn",
    "isAdmin",
    "timeSinceInitialised",
    "coords",
    "state",
    "weapons",
    "shots",
})


class _ArtifactUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module in {"r2_exporter.trainer", "fini_ml.trainer"} and name == "RowFeaturizer":
            return RowFeaturizer
        return super().find_class(module, name)


@dataclass(frozen=True)
class ScoredEvent:
    score: float
    is_suspicious: bool
    event_name: str
    license: str
    server_id: str


class RowScorer:
    """Score individual CSV event rows using a trained supervised artifact.

    Usage::

        scorer = RowScorer.from_artifact_path(Path("runs/20260315T120000Z/model.pkl"))
        result = scorer.score(row_dict)
        print(result.score, result.is_suspicious)

    The artifact must have been produced by the supervised (per-event) training
    path — i.e. it must contain a ``row_featurizer`` key.  Anomaly-only
    (``mixed_only_anomaly``) artifacts are not supported by this class.
    """

    def __init__(
        self,
        model: Any,
        featurizer: RowFeaturizer,
        threshold: float,
        metadata: dict[str, Any],
        model_backend: str = "catboost",
    ) -> None:
        self._model = model
        self._featurizer = featurizer
        self._threshold = threshold
        self.metadata = metadata
        self._model_backend = model_backend
        self._CatBoostPool = self._import_catboost_pool() if model_backend == "catboost" else None

    @staticmethod
    def _import_catboost_pool() -> Any:
        try:
            from catboost import Pool  # noqa: PLC0415
            return Pool
        except ImportError as error:
            raise RuntimeError(
                "CatBoost is required for RowScorer inference.\n"
                "Install it: .venv/bin/python -m pip install 'catboost>=1.2,<2'"
            ) from error

    @classmethod
    def from_artifact_path(cls, path: Path) -> "RowScorer":
        if not path.exists():
            raise FileNotFoundError(f"model artifact not found: {path}")
        with path.open("rb") as handle:
            artifact = _ArtifactUnpickler(handle).load()  # noqa: S301

        schema_version = artifact.get("feature_schema_version")
        if schema_version != FEATURE_SCHEMA_VERSION:
            LOGGER.warning(
                "feature_schema_version mismatch: artifact=%s expected=%s; "
                "model may produce incorrect scores — retrain to update",
                schema_version,
                FEATURE_SCHEMA_VERSION,
            )

        featurizer = artifact.get("row_featurizer")
        if featurizer is None:
            raise ValueError(
                "artifact does not contain a row_featurizer; "
                "it may be an anomaly-only model or a legacy v1 artifact — "
                "only supervised per-event artifacts (v2+) are supported by RowScorer"
            )

        return cls(
            model=artifact["model"],
            featurizer=featurizer,
            threshold=float(artifact.get("threshold", 0.5)),
            metadata=artifact.get("metadata", {}),
            model_backend=artifact.get("model_backend", "catboost"),
        )

    def score(self, row: dict[str, str], threshold_override: float | None = None) -> ScoredEvent:
        """Score a single event row dict.

        Args:
            row: A dict mapping CSV column names to string values.
            threshold_override: If provided, use this threshold instead of the
                model's stored threshold.

        Returns:
            A :class:`ScoredEvent` with the raw probability score and a boolean
            ``is_suspicious`` flag.
        """
        threshold = threshold_override if threshold_override is not None else self._threshold
        features = [self._featurizer.featurize(row)]
        if self._model_backend == "catboost":
            data: Any = self._CatBoostPool(
                data=features,
                cat_features=self._featurizer.cat_feature_indices,
                feature_names=self._featurizer.feature_names,
            )
        else:
            data = np.array(features, dtype=np.float32)
        prob = float(self._model.predict_proba(data)[0, 1])
        return ScoredEvent(
            score=prob,
            is_suspicious=prob >= threshold,
            event_name=row.get("event_name", ""),
            license=row.get("license", ""),
            server_id=row.get("server_id", ""),
        )

    def score_batch(
        self,
        rows: list[dict[str, str]],
        threshold_override: float | None = None,
    ) -> list[ScoredEvent]:
        """Score a batch of rows efficiently using a single CatBoost Pool call."""
        if not rows:
            return []
        threshold = threshold_override if threshold_override is not None else self._threshold
        features = [self._featurizer.featurize(row) for row in rows]
        if self._model_backend == "catboost":
            data: Any = self._CatBoostPool(
                data=features,
                cat_features=self._featurizer.cat_feature_indices,
                feature_names=self._featurizer.feature_names,
            )
        else:
            data = np.array(features, dtype=np.float32)
        probs = self._model.predict_proba(data)[:, 1]
        return [
            ScoredEvent(
                score=float(prob),
                is_suspicious=float(prob) >= threshold,
                event_name=row.get("event_name", ""),
                license=row.get("license", ""),
                server_id=row.get("server_id", ""),
            )
            for row, prob in zip(rows, probs)
        ]

    def score_stream(
        self,
        rows: "Iterator[dict[str, str]]",
        batch_size: int = 1000,
        threshold_override: float | None = None,
    ) -> "Iterator[ScoredEvent]":
        """Score a stream of rows in batches for memory-efficient inference."""
        batch: list[dict[str, str]] = []
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                yield from self.score_batch(batch, threshold_override=threshold_override)
                batch = []
        if batch:
            yield from self.score_batch(batch, threshold_override=threshold_override)

    @staticmethod
    def normalize_event_payload(payload: dict[str, Any]) -> list[dict[str, str]]:
        """Flatten grouped event JSON into the CSV-like row shape expected by the model."""
        server_id = payload.get("serverId", "")
        grouped_events = payload.get("events")
        if not isinstance(grouped_events, dict):
            raise ValueError("payload.events must be an object mapping event names to event lists")

        rows: list[dict[str, str]] = []
        row_index = 0
        for grouped_name, entries in grouped_events.items():
            if not isinstance(entries, list):
                raise ValueError(f"payload.events[{grouped_name!r}] must be a list")
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"payload.events[{grouped_name!r}] entries must be objects")
                rows.append(_normalize_json_event(server_id, grouped_name, entry, row_index))
                row_index += 1
        return rows

    def score_event_payload(
        self,
        payload: dict[str, Any],
        threshold_override: float | None = None,
    ) -> dict[str, Any]:
        """Score nested JSON event payloads and return the same structure enriched with scores."""
        grouped_events = payload.get("events")
        if not isinstance(grouped_events, dict):
            raise ValueError("payload.events must be an object mapping event names to event lists")

        scored_payload = dict(payload)
        scored_events: dict[str, list[dict[str, Any]]] = {}
        normalized_rows: list[dict[str, str]] = []
        event_refs: list[tuple[str, dict[str, Any]]] = []

        row_index = 0
        for grouped_name, entries in grouped_events.items():
            if not isinstance(entries, list):
                raise ValueError(f"payload.events[{grouped_name!r}] must be a list")
            scored_group: list[dict[str, Any]] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError(f"payload.events[{grouped_name!r}] entries must be objects")
                normalized_rows.append(_normalize_json_event(payload.get("serverId", ""), grouped_name, entry, row_index))
                scored_entry = dict(entry)
                scored_group.append(scored_entry)
                event_refs.append((grouped_name, scored_entry))
                row_index += 1
            scored_events[grouped_name] = scored_group

        results = self.score_batch(normalized_rows, threshold_override=threshold_override)
        suspicious_count = 0
        max_score = 0.0
        for (_, scored_entry), result in zip(event_refs, results):
            scored_entry["score"] = result.score
            scored_entry["isSuspicious"] = result.is_suspicious
            if result.is_suspicious:
                suspicious_count += 1
            if result.score > max_score:
                max_score = result.score

        scored_payload["events"] = scored_events
        scored_payload["summary"] = {
            "totalEvents": len(results),
            "suspiciousEvents": suspicious_count,
            "maxScore": max_score,
            "threshold": threshold_override if threshold_override is not None else self._threshold,
            "modelBackend": self._model_backend,
        }
        return scored_payload


def _normalize_json_event(
    server_id: Any,
    grouped_name: str,
    entry: dict[str, Any],
    row_index: int,
) -> dict[str, str]:
    event_name = str(entry.get("name") or grouped_name)
    record_name = str(entry.get("recordName") or event_name)
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        meta = {}

    coords = meta.get("coords")
    coords_x, coords_y, coords_z = _normalize_coords(coords)

    payload_json = _json_string(entry.get("payload"), default=[])
    state_json = _json_string(meta.get("state"), default={})
    weapons_json = _json_string(meta.get("weapons"), default=[])
    shots_json = _json_string(meta.get("shots"), default=[])
    extra_meta = {key: value for key, value in meta.items() if key not in _KNOWN_META_FIELDS}
    extra_json = _json_string(extra_meta, default={})

    timestamp = entry.get("timestamp")
    source_key = entry.get("sourceKey") or f"{timestamp or 0}:{event_name}:{row_index}"

    return {
        "server_id": str(server_id if server_id is not None else ""),
        "event_name": event_name,
        "record_name": record_name,
        "source": str(entry.get("source") or ""),
        "license": str(entry.get("license") or ""),
        "timestamp": "" if timestamp is None else str(timestamp),
        "payload_json": payload_json,
        "meta_logged_in": _stringify_bool(meta.get("loggedIn")),
        "meta_is_admin": _stringify_bool(meta.get("isAdmin")),
        "meta_time_since_initialised": _stringify_scalar(meta.get("timeSinceInitialised")),
        "meta_coords_x": coords_x,
        "meta_coords_y": coords_y,
        "meta_coords_z": coords_z,
        "meta_state_json": state_json,
        "meta_weapons_json": weapons_json,
        "meta_shots_json": shots_json,
        "meta_extra_json": extra_json,
        "source_key": str(source_key),
    }


def _normalize_coords(value: Any) -> tuple[str, str, str]:
    if not isinstance(value, list):
        return "0", "0", "0"
    coords = [0.0, 0.0, 0.0]
    for index, item in enumerate(value[:3]):
        if item is None:
            continue
        coords[index] = float(item)
    return tuple(format(coord, "g") for coord in coords)


def _json_string(value: Any, default: Any) -> str:
    if value is None:
        value = default
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _stringify_bool(value: Any) -> str:
    if value is None:
        return ""
    return "true" if bool(value) else "false"


def _stringify_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return _stringify_bool(value)
    return str(value)
