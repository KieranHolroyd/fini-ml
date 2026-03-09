from pathlib import Path

from r2_exporter.checkpoint import CheckpointState, CheckpointStore


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoint.sqlite")
    store.save(
        CheckpointState(
            last_sequence=7,
            last_key="logs/file-0007.json",
            objects_finalized=8,
            rows_written=42,
            bytes_processed=4096,
        )
    )

    state = store.load()
    store.close()

    assert state.last_sequence == 7
    assert state.last_key == "logs/file-0007.json"
    assert state.objects_finalized == 8
    assert state.rows_written == 42
    assert state.bytes_processed == 4096
