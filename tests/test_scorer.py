"""Tests for RowScorer — real-time per-event inference."""
from __future__ import annotations

import pickle
import json
import numpy as np
import pytest
from pathlib import Path

from fini_ml.scorer import RowScorer, ScoredEvent
from fini_ml.trainer import FEATURE_SCHEMA_VERSION, RowFeaturizer


class _FakeModel:
    """A picklable fake CatBoost model that returns fixed probabilities."""

    def __init__(self, probs: list[list[float]]) -> None:
        self._probs = probs
        self._call_count = 0

    def predict_proba(self, _pool: object) -> np.ndarray:
        result = np.array(self._probs)
        return result


def _make_fake_artifact(threshold: float = 0.5, probs: list[list[float]] | None = None) -> dict:
    """Build a minimal fake artifact dict that RowScorer.from_artifact_path can load."""
    featurizer = RowFeaturizer()
    model = _FakeModel(probs or [[0.1, 0.9]])
    return {
        "model": model,
        "row_featurizer": featurizer,
        "threshold": threshold,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "metadata": {"mode": "supervised", "model_family": "catboost_per_event_classifier"},
    }


def _save_artifact(artifact: dict, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(artifact, handle)


def _make_event_row(**overrides: str) -> dict[str, str]:
    row = {
        "server_id": "371",
        "event_name": "drugs:server:GiveItem",
        "record_name": "drugs:server:GiveItem",
        "source": "1",
        "license": "license:abc123",
        "timestamp": "1773574607000",
        "payload_json": '["bad_item:sorted_money","resource:drugs"]',
        "meta_logged_in": "true",
        "meta_is_admin": "false",
        "meta_time_since_initialised": "12345.0",
        "meta_coords_x": "100.0",
        "meta_coords_y": "200.0",
        "meta_coords_z": "10.0",
        "meta_state_json": "{}",
        "meta_weapons_json": "[]",
        "meta_shots_json": "[]",
        "meta_extra_json": "{}",
        "source_key": "test:0:371:license:abc123",
    }
    row.update(overrides)
    return row


def test_row_scorer_from_artifact_path_loads_correctly(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    _save_artifact(_make_fake_artifact(threshold=0.7), artifact_path)

    scorer = RowScorer.from_artifact_path(artifact_path)

    assert scorer._threshold == pytest.approx(0.7)
    assert isinstance(scorer._featurizer, RowFeaturizer)
    assert scorer.metadata["mode"] == "supervised"


def test_row_scorer_raises_when_artifact_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RowScorer.from_artifact_path(tmp_path / "nonexistent.pkl")


def test_row_scorer_raises_for_non_supervised_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "anomaly.pkl"
    with artifact_path.open("wb") as handle:
        pickle.dump(
            {
                "model": _FakeModel([[0.1, 0.9]]),
                "feature_hasher": None,  # Anomaly-only artifact — no row_featurizer
                "threshold": 0.5,
                "feature_schema_version": "v1",
                "metadata": {"mode": "mixed_only_anomaly"},
            },
            handle,
        )
    with pytest.raises(ValueError, match="row_featurizer"):
        RowScorer.from_artifact_path(artifact_path)


def test_row_scorer_warns_on_version_mismatch(tmp_path: Path, caplog) -> None:
    artifact_path = tmp_path / "model.pkl"
    artifact = _make_fake_artifact()
    artifact["feature_schema_version"] = "v999"
    _save_artifact(artifact, artifact_path)

    import logging
    with caplog.at_level(logging.WARNING, logger="fini_ml.scorer"):
        RowScorer.from_artifact_path(artifact_path)

    assert any("version mismatch" in record.message for record in caplog.records)


def test_row_scorer_score_returns_scored_event(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    _save_artifact(_make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9]]), artifact_path)

    scorer = RowScorer.from_artifact_path(artifact_path)
    result = scorer.score(_make_event_row())

    assert isinstance(result, ScoredEvent)
    assert result.score == pytest.approx(0.9)
    assert result.is_suspicious is True  # 0.9 >= 0.5
    assert result.event_name == "drugs:server:GiveItem"
    assert result.license == "license:abc123"
    assert result.server_id == "371"


def test_row_scorer_threshold_override(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    _save_artifact(_make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9]]), artifact_path)

    scorer = RowScorer.from_artifact_path(artifact_path)
    row = _make_event_row()

    # Model returns 0.9; with threshold=0.99 should NOT be suspicious
    result = scorer.score(row, threshold_override=0.99)
    assert result.is_suspicious is False

    # With threshold=0.5 should be suspicious
    result = scorer.score(row, threshold_override=0.5)
    assert result.is_suspicious is True


def test_row_scorer_score_batch(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    _save_artifact(
        _make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9], [0.8, 0.2]]),
        artifact_path,
    )

    scorer = RowScorer.from_artifact_path(artifact_path)
    rows = [_make_event_row(event_name="suspicious:event"), _make_event_row(event_name="normal:event")]
    results = scorer.score_batch(rows)

    assert len(results) == 2
    assert results[0].is_suspicious is True
    assert results[1].is_suspicious is False


def test_row_scorer_score_stream(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    _save_artifact(
        _make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9], [0.8, 0.2], [0.1, 0.95]]),
        artifact_path,
    )

    scorer = RowScorer.from_artifact_path(artifact_path)
    rows = [_make_event_row() for _ in range(3)]
    results = list(scorer.score_stream(iter(rows), batch_size=3))

    assert len(results) == 3
    assert results[0].is_suspicious is True
    assert results[1].is_suspicious is False
    assert results[2].is_suspicious is True


def test_row_scorer_sklearn_backend_does_not_require_catboost_pool(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model_sklearn.pkl"
    artifact = _make_fake_artifact(threshold=0.5, probs=[[0.8, 0.2]])
    artifact["model_backend"] = "sklearn"
    _save_artifact(artifact, artifact_path)

    scorer = RowScorer.from_artifact_path(artifact_path)

    assert scorer._model_backend == "sklearn"
    assert scorer._CatBoostPool is None

    result = scorer.score(_make_event_row())
    assert isinstance(result, ScoredEvent)
    assert result.score == pytest.approx(0.2)
    assert result.is_suspicious is False


def test_row_scorer_sklearn_backend_score_batch(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model_sklearn.pkl"
    artifact = _make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9], [0.8, 0.2]])
    artifact["model_backend"] = "sklearn"
    _save_artifact(artifact, artifact_path)

    scorer = RowScorer.from_artifact_path(artifact_path)
    rows = [_make_event_row(event_name="sus:event"), _make_event_row(event_name="normal:event")]
    results = scorer.score_batch(rows)

    assert len(results) == 2
    assert results[0].is_suspicious is True
    assert results[1].is_suspicious is False


def test_normalize_event_payload_flattens_nested_json_shape() -> None:
    payload = {
        "serverId": 2227,
        "events": {
            "txsv:checkIfAdmin": [
                {
                    "name": "txsv:checkIfAdmin",
                    "source": "1",
                    "license": "license:test",
                    "payload": [],
                    "timestamp": 1772380295102,
                    "meta": {
                        "loggedIn": True,
                        "coords": [0, 0, 0.989013671875],
                        "state": {},
                        "isAdmin": False,
                        "timeSinceInitialised": 1772380295102,
                        "weapons": [],
                        "shots": [],
                    },
                }
            ]
        },
    }

    rows = RowScorer.normalize_event_payload(payload)

    assert len(rows) == 1
    assert rows[0]["server_id"] == "2227"
    assert rows[0]["event_name"] == "txsv:checkIfAdmin"
    assert rows[0]["record_name"] == "txsv:checkIfAdmin"
    assert rows[0]["payload_json"] == "[]"
    assert rows[0]["meta_logged_in"] == "true"
    assert rows[0]["meta_is_admin"] == "false"
    assert rows[0]["meta_coords_z"] == "0.989014"


def test_score_event_payload_preserves_nested_shape_and_adds_scores(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model_sklearn.pkl"
    artifact = _make_fake_artifact(threshold=0.5, probs=[[0.1, 0.9], [0.8, 0.2]])
    artifact["model_backend"] = "sklearn"
    _save_artifact(artifact, artifact_path)

    payload = {
        "serverId": 2227,
        "events": {
            "txsv:checkIfAdmin": [
                {
                    "name": "txsv:checkIfAdmin",
                    "source": "1",
                    "license": "license:test",
                    "payload": [],
                    "timestamp": 1772380295102,
                    "meta": {
                        "loggedIn": True,
                        "coords": [0, 0, 0.989013671875],
                        "state": {},
                        "isAdmin": False,
                        "timeSinceInitialised": 1772380295102,
                        "weapons": [],
                        "shots": [],
                    },
                }
            ],
            "ox_lib:validateCallback": [
                {
                    "name": "ox_lib:validateCallback",
                    "source": "1",
                    "license": "license:test",
                    "payload": ["ox_doorlock:getDoors"],
                    "timestamp": 1772380295981,
                    "meta": {
                        "loggedIn": True,
                        "coords": [0, 0, 0.989013671875],
                        "state": {},
                        "isAdmin": True,
                        "timeSinceInitialised": 1772380295981,
                        "weapons": [],
                        "shots": [],
                    },
                }
            ],
        },
    }

    scorer = RowScorer.from_artifact_path(artifact_path)
    scored = scorer.score_event_payload(payload)

    first = scored["events"]["txsv:checkIfAdmin"][0]
    second = scored["events"]["ox_lib:validateCallback"][0]

    assert first["score"] == pytest.approx(0.9)
    assert first["isSuspicious"] is True
    assert second["score"] == pytest.approx(0.2)
    assert second["isSuspicious"] is False
    assert scored["summary"] == {
        "totalEvents": 2,
        "suspiciousEvents": 1,
        "maxScore": 0.9,
        "threshold": 0.5,
        "modelBackend": "sklearn",
    }

