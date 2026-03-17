from __future__ import annotations

import json
import pickle
from argparse import Namespace
from pathlib import Path

from fini_ml import score_cli
from fini_ml.scorer import RowScorer
from fini_ml.trainer import FEATURE_SCHEMA_VERSION, RowFeaturizer


class _FakeModel:
    def __init__(self, probs: list[list[float]]) -> None:
        self._probs = probs
        self._call_index = 0

    def predict_proba(self, _data: object) -> object:
        import numpy as np

        if hasattr(_data, "shape"):
            batch_size = int(_data.shape[0])
        else:
            try:
                batch_size = len(_data)
            except TypeError:
                batch_size = 1
        start = self._call_index
        end = start + batch_size
        self._call_index = end
        return np.array(self._probs[start:end])


def test_score_json_cli_round_trip(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    with artifact_path.open("wb") as handle:
        pickle.dump(
            {
                "model": _FakeModel([[0.1, 0.9]]),
                "row_featurizer": RowFeaturizer(),
                "threshold": 0.5,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "metadata": {"mode": "supervised"},
                "model_backend": "sklearn",
            },
            handle,
        )

    payload = {
        "serverId": 1663,
        "events": {
            "txsv:checkIfAdmin": [
                {
                    "name": "txsv:checkIfAdmin",
                    "source": "1",
                    "license": "license:97702efa1b465b5e7f08a7d366b8e644b03138aa",
                    "payload": [],
                    "timestamp": 1772403293933,
                    "meta": {
                        "loggedIn": True,
                        "isAdmin": False,
                        "timeSinceInitialised": 1772403293933,
                        "coords": [-0.5934028625488281, 0.7252748012542725, -4.6219482421875],
                        "state": {"activeTasks": []},
                        "weapons": [],
                        "shots": [],
                    },
                }
            ]
        },
    }

    scorer = RowScorer.from_artifact_path(artifact_path)
    scored = scorer.score_event_payload(payload)

    encoded = json.dumps(scored)
    decoded = json.loads(encoded)

    assert decoded["summary"]["suspiciousEvents"] == 1
    assert decoded["events"]["txsv:checkIfAdmin"][0]["isSuspicious"] is True


def test_score_json_dir_scores_all_files_and_writes_summary(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.pkl"
    with artifact_path.open("wb") as handle:
        pickle.dump(
            {
                "model": _FakeModel([[0.1, 0.9], [0.8, 0.2]]),
                "row_featurizer": RowFeaturizer(),
                "threshold": 0.5,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "metadata": {"mode": "supervised"},
                "model_backend": "sklearn",
            },
            handle,
        )

    input_dir = tmp_path / "payloads"
    output_dir = tmp_path / "scored"
    input_dir.mkdir()
    first_payload = {
        "serverId": 1,
        "events": {
            "a:event": [
                {
                    "name": "a:event",
                    "source": "1",
                    "license": "license:1",
                    "payload": [],
                    "timestamp": 1772403293933,
                    "meta": {
                        "loggedIn": True,
                        "isAdmin": False,
                        "timeSinceInitialised": 1772403293933,
                        "coords": [0, 0, 0],
                        "state": {},
                        "weapons": [],
                        "shots": [],
                    },
                }
            ]
        },
    }
    second_payload = {
        "serverId": 2,
        "events": {
            "b:event": [
                {
                    "name": "b:event",
                    "source": "2",
                    "license": "license:2",
                    "payload": [],
                    "timestamp": 1772403293934,
                    "meta": {
                        "loggedIn": True,
                        "isAdmin": False,
                        "timeSinceInitialised": 1772403293934,
                        "coords": [0, 0, 0],
                        "state": {},
                        "weapons": [],
                        "shots": [],
                    },
                }
            ]
        },
    }
    (input_dir / "one.json").write_text(json.dumps(first_payload), encoding="utf-8")
    (input_dir / "two.json").write_text(json.dumps(second_payload), encoding="utf-8")

    args = Namespace(
        model_path=artifact_path,
        input_dir=input_dir,
        output_dir=output_dir,
        threshold=None,
        pretty=False,
        glob="*.json",
        summary_path=None,
        workers=1,
        overwrite=False,
    )

    exit_code = score_cli._run_score_json_dir(args)

    assert exit_code == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["filesProcessed"] == 2
    assert summary["totalEvents"] == 2
    assert summary["suspiciousEvents"] == 1
    first_scored = json.loads((output_dir / "one.json").read_text(encoding="utf-8"))
    second_scored = json.loads((output_dir / "two.json").read_text(encoding="utf-8"))
    assert first_scored["events"]["a:event"][0]["isSuspicious"] is True
    assert second_scored["events"]["b:event"][0]["isSuspicious"] is False