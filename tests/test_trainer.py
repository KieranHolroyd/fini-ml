from __future__ import annotations

import csv
import gzip
from pathlib import Path

from r2_exporter.trainer import assign_group_splits, build_training_examples


CSV_HEADER = [
    "server_id",
    "event_name",
    "record_name",
    "source",
    "license",
    "timestamp",
    "payload_json",
    "meta_logged_in",
    "meta_is_admin",
    "meta_time_since_initialised",
    "meta_coords_x",
    "meta_coords_y",
    "meta_coords_z",
    "meta_state_json",
    "meta_weapons_json",
    "meta_shots_json",
    "meta_extra_json",
    "source_key",
]


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "server_id": "312",
        "event_name": "ox_lib:validateCallback",
        "record_name": "ox_lib:validateCallback",
        "source": "1",
        "license": "license:abc",
        "timestamp": "1772380295981",
        "payload_json": '["ox_doorlock:getDoors","ox_doorlock","ox_doorlock:getDoors:25928"]',
        "meta_logged_in": "true",
        "meta_is_admin": "true",
        "meta_time_since_initialised": "1772380295981",
        "meta_coords_x": "0",
        "meta_coords_y": "0",
        "meta_coords_z": "0.989013671875",
        "meta_state_json": "{}",
        "meta_weapons_json": "[]",
        "meta_shots_json": "[]",
        "meta_extra_json": "{}",
        "source_key": "sample.json",
    }
    row.update(overrides)
    return row


def test_build_training_examples_merges_sources_and_dedupes_rows(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv.gz"
    suspicious_path = tmp_path / "suspicious.csv.gz"

    mixed_rows = [
        _row(),
        _row(),
        _row(event_name="FiniAC:RequestInitialisation", record_name="FiniAC:RequestInitialisation", timestamp="1772380296999"),
    ]
    suspicious_rows = [
        _row(event_name="FiniAC:RequestInitialisation", record_name="FiniAC:RequestInitialisation", timestamp="1772380296999"),
    ]

    _write_rows(mixed_path, mixed_rows)
    _write_rows(suspicious_path, suspicious_rows)

    examples, manifest = build_training_examples(mixed_path, suspicious_path, window_seconds=300)

    assert len(examples) == 1
    assert examples[0].label == 1
    assert set(examples[0].source_membership) == {"mixed", "suspicious"}
    assert examples[0].features["raw_row_count"] == 4.0
    assert examples[0].features["duplicate_row_count"] == 2.0
    assert examples[0].features["deduped_row_count"] == 2.0
    assert manifest["positive_windows"] == 1
    assert manifest["overlapping_windows"] == 1


def test_assign_group_splits_keeps_group_together(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv.gz"
    suspicious_path = tmp_path / "suspicious.csv.gz"

    mixed_rows = [
        _row(license="license:a", timestamp="1000"),
        _row(license="license:b", timestamp="2000"),
        _row(license="license:c", timestamp="3000"),
        _row(license="license:d", timestamp="4000"),
        _row(license="license:e", timestamp="5000"),
        _row(license="license:f", timestamp="6000"),
    ]
    suspicious_rows = [
        _row(license="license:a", timestamp="1100", event_name="sus:a"),
        _row(license="license:c", timestamp="3100", event_name="sus:c"),
        _row(license="license:e", timestamp="5100", event_name="sus:e"),
    ]

    _write_rows(mixed_path, mixed_rows)
    _write_rows(suspicious_path, suspicious_rows)

    examples, _ = build_training_examples(mixed_path, suspicious_path, window_seconds=300)
    assignments = assign_group_splits(examples, validation_fraction=0.15, test_fraction=0.15, random_seed=42)

    assert assignments
    for example in examples:
        assert assignments[example.group_id] in {"train", "validation", "test"}

    groups_by_license = {example.license: assignments[example.group_id] for example in examples}
    assert len(groups_by_license) == len({example.license for example in examples})


def test_build_training_examples_supports_mixed_only_mode(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv.gz"

    mixed_rows = [
        _row(license="license:a", timestamp="1000", event_name="event:a"),
        _row(license="license:a", timestamp="1500", event_name="event:b"),
        _row(license="license:b", timestamp="2000", event_name="event:c"),
    ]
    _write_rows(mixed_path, mixed_rows)

    examples, manifest = build_training_examples(mixed_path, None, window_seconds=300)

    assert len(examples) == 2
    assert all(example.label == 0 for example in examples)
    assert all(example.source_membership == ("mixed",) for example in examples)
    assert manifest["suspicious_input_path"] is None
    assert manifest["positive_windows"] == 0
    assert manifest["negative_windows"] == 2