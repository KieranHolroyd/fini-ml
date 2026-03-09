import time
import json
from pathlib import Path

from r2_exporter.checkpoint import CheckpointStore
from r2_exporter.config import AppConfig
from r2_exporter.models import ObjectInfo
from r2_exporter.pipeline import ExportPipeline
from r2_exporter.writer import PartitionedCsvWriter


class FakeClient:
    def __init__(self, objects: dict[str, dict]) -> None:
        self._objects = objects

    def iter_objects(self, prefix: str = "", start_after: str | None = None):
        keys = sorted(key for key in self._objects if key.startswith(prefix))
        if start_after is not None:
            keys = [key for key in keys if key > start_after]
        for key in keys:
            yield ObjectInfo(key=key, size=len(json.dumps(self._objects[key])))

    def download_text(self, key: str) -> str:
        return json.dumps(self._objects[key])


class SlowFakeClient(FakeClient):
    def __init__(self, objects: dict[str, dict], delay_seconds: float) -> None:
        super().__init__(objects)
        self._delay_seconds = delay_seconds

    def download_text(self, key: str) -> str:
        time.sleep(self._delay_seconds)
        return super().download_text(key)


def test_pipeline_exports_rows_and_updates_checkpoint(tmp_path: Path) -> None:
    objects = {
        "logs/a.json": {
            "serverId": 2227,
            "events": {
                "txsv:checkIfAdmin": [
                    {
                        "name": "txsv:checkIfAdmin",
                        "source": "1",
                        "license": "license:abc",
                        "payload": [],
                        "timestamp": 1,
                        "meta": {"loggedIn": True, "isAdmin": False, "coords": [0, 0, 0]},
                    }
                ]
            },
        },
        "logs/b.json": {
            "serverId": 2227,
            "events": {
                "ox_lib:validateCallback": [
                    {
                        "name": "ox_lib:validateCallback",
                        "source": "2",
                        "license": "license:def",
                        "payload": ["one"],
                        "timestamp": 2,
                        "meta": {"loggedIn": True, "isAdmin": True, "coords": [1, 2, 3]},
                    }
                ]
            },
        },
    }

    config = AppConfig(
        bucket="bucket",
        endpoint_url="https://example.invalid",
        output_dir=tmp_path / "output",
        checkpoint_db=tmp_path / "checkpoint.sqlite",
        prefix="logs/",
        max_workers=2,
        max_inflight=2,
        checkpoint_every_objects=100,
    )

    pipeline = ExportPipeline(
        config=config,
        client=FakeClient(objects),
        checkpoint_store=CheckpointStore(config.checkpoint_db),
        writer=PartitionedCsvWriter(config.output_dir, max_rows_per_file=10),
    )

    stats = pipeline.run()

    assert stats.successful_objects == 2
    assert stats.failed_objects == 0
    assert stats.rows_written == 2

    checkpoint = CheckpointStore(config.checkpoint_db)
    state = checkpoint.load()
    checkpoint.close()

    assert state.objects_finalized == 2
    assert state.rows_written == 2


def test_pipeline_stops_scheduling_when_runtime_limit_is_reached(tmp_path: Path) -> None:
    objects = {
        f"logs/{index:04d}.json": {
            "serverId": 2227,
            "events": {
                "txsv:checkIfAdmin": [
                    {
                        "name": "txsv:checkIfAdmin",
                        "source": "1",
                        "license": "license:abc",
                        "payload": [],
                        "timestamp": index,
                        "meta": {"loggedIn": True, "isAdmin": False, "coords": [0, 0, 0]},
                    }
                ]
            },
        }
        for index in range(50)
    }

    config = AppConfig(
        bucket="bucket",
        endpoint_url="https://example.invalid",
        output_dir=tmp_path / "output",
        checkpoint_db=tmp_path / "checkpoint.sqlite",
        prefix="logs/",
        max_workers=1,
        max_inflight=1,
        checkpoint_every_objects=100,
        max_runtime_seconds=1,
    )

    pipeline = ExportPipeline(
        config=config,
        client=SlowFakeClient(objects, delay_seconds=0.2),
        checkpoint_store=CheckpointStore(config.checkpoint_db),
        writer=PartitionedCsvWriter(config.output_dir, max_rows_per_file=10),
    )

    stats = pipeline.run()

    assert stats.successful_objects < len(objects)
    assert stats.successful_objects >= 1
    assert stats.objects_finalized == stats.successful_objects
