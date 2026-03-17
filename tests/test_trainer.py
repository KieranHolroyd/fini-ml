from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np

from fini_ml.trainer import (
    EventDataset,
    RowFeaturizer,
    assign_event_split_mask,
    assign_group_splits,
    build_event_examples,
    build_training_examples,
    compute_binary_metrics,
    select_threshold_for_precision,
)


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

    examples, manifest = build_training_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        window_seconds=300,
        sample_max_uncompressed_bytes=None,
        random_seed=42,
    )

    assert len(examples) == 1
    assert examples[0].label == 1
    assert set(examples[0].source_membership) == {"events", "labeled"}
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

    examples, _ = build_training_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        window_seconds=300,
        sample_max_uncompressed_bytes=None,
        random_seed=42,
    )
    assignments = assign_group_splits(examples, validation_fraction=0.15, test_fraction=0.15, random_seed=42)

    assert assignments
    for example in examples:
        assert assignments[example.group_id] in {"train", "validation", "test"}

    groups_by_license = {example.license: assignments[example.group_id] for example in examples}
    assert len(groups_by_license) == len({example.license for example in examples})


def test_assign_group_splits_uses_time_ordered_groups(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv.gz"

    mixed_rows = [
        _row(license="license:oldest", timestamp="1000", event_name="event:oldest"),
        _row(license="license:older", timestamp="2000", event_name="event:older"),
        _row(license="license:newer", timestamp="3000", event_name="event:newer"),
        _row(license="license:newest", timestamp="4000", event_name="event:newest"),
    ]

    _write_rows(mixed_path, mixed_rows)

    examples, _ = build_training_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=None,
        labeled_input_dir=None,
        window_seconds=300,
        sample_max_uncompressed_bytes=None,
        random_seed=42,
    )

    assignments = assign_group_splits(examples, validation_fraction=0.25, test_fraction=0.25, random_seed=42)

    assert assignments["312|license:oldest"] == "train"
    assert assignments["312|license:older"] == "train"
    assert assignments["312|license:newer"] == "validation"
    assert assignments["312|license:newest"] == "test"


def test_build_training_examples_supports_mixed_only_mode(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv.gz"

    mixed_rows = [
        _row(license="license:a", timestamp="1000", event_name="event:a"),
        _row(license="license:a", timestamp="1500", event_name="event:b"),
        _row(license="license:b", timestamp="2000", event_name="event:c"),
    ]
    _write_rows(mixed_path, mixed_rows)

    examples, manifest = build_training_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=None,
        labeled_input_dir=None,
        window_seconds=300,
        sample_max_uncompressed_bytes=None,
        random_seed=42,
    )

    assert len(examples) == 2
    assert all(example.label == 0 for example in examples)
    assert all(example.source_membership == ("events",) for example in examples)
    assert manifest["labeled_input_path"] is None
    assert manifest["positive_windows"] == 0
    assert manifest["negative_windows"] == 2


def test_build_training_examples_supports_random_subset_from_partition_dir(tmp_path: Path) -> None:
    mixed_dir = tmp_path / "mixed"

    _write_rows(
        mixed_dir / "serverId=101" / "part-00001.csv.gz",
        [
            _row(license="license:a", timestamp="1000", event_name="event:a"),
            _row(license="license:a", timestamp="1500", event_name="event:b"),
        ],
    )
    _write_rows(
        mixed_dir / "serverId=102" / "part-00001.csv.gz",
        [
            _row(license="license:b", timestamp="2000", event_name="event:c"),
            _row(license="license:b", timestamp="2500", event_name="event:d"),
        ],
    )

    examples, manifest = build_training_examples(
        events_input_path=None,
        events_input_dir=mixed_dir,
        labeled_input_path=None,
        labeled_input_dir=None,
        window_seconds=300,
        sample_max_uncompressed_bytes=350,
        random_seed=42,
    )

    assert len(examples) == 1
    assert examples[0].license in {"license:a", "license:b"}
    assert manifest["events_input_path"] is None
    assert manifest["events_input_dir"] == str(mixed_dir)
    assert manifest["sample_max_uncompressed_bytes"] == 350
    assert manifest["rows"]["events"]["partitions_discovered"] == 2
    assert manifest["rows"]["events"]["partitions_selected"] == 1
    assert len(manifest["rows"]["events"]["selected_partitions"]) == 1

def _plain_csv_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def test_row_featurizer_produces_correct_number_of_features() -> None:
    featurizer = RowFeaturizer()
    row = _row()
    features = featurizer.featurize(row)
    assert len(features) == len(featurizer.feature_names)
    # Categorical slots are strings
    for idx in featurizer.cat_feature_indices:
        assert isinstance(features[idx], str)
    # Numeric slots are floats
    for idx in range(len(featurizer.cat_feature_indices), len(features)):
        assert isinstance(features[idx], float)


def test_row_featurizer_feature_count() -> None:
    """Sanity-check: feature vector length equals number of declared features."""
    featurizer = RowFeaturizer()
    features = featurizer.featurize(_row())
    assert len(features) == len(featurizer.feature_names)
    assert "has_bad_item_token" not in featurizer.NUM_FEATURE_NAMES
    assert "has_resource_token" not in featurizer.NUM_FEATURE_NAMES
    assert "source" not in featurizer.CAT_FEATURE_NAMES


def test_row_featurizer_can_disable_standard_meta_features() -> None:
    featurizer = RowFeaturizer(no_standard_meta_features=True)
    features = featurizer.featurize(_row())
    num_names = featurizer.NUM_FEATURE_NAMES
    disabled_names = set(RowFeaturizer.STANDARD_META_FEATURE_NAMES)

    for feature_name, value in zip(num_names, features):
        if feature_name in disabled_names:
            assert value == 0.0


def test_row_featurizer_encodes_timestamp_as_hour_and_day() -> None:
    featurizer = RowFeaturizer()
    # 1772380295981 ms → 2026-02-27 ... UTC  (any timestamp will do, just verify range)
    features = featurizer.featurize(_row(timestamp="1772380295981"))
    num_names = featurizer.NUM_FEATURE_NAMES
    hour_idx = len(featurizer.CAT_FEATURE_NAMES) + num_names.index("hour_of_day")
    dow_idx = len(featurizer.CAT_FEATURE_NAMES) + num_names.index("day_of_week")
    assert 0.0 <= features[hour_idx] <= 23.0
    assert 0.0 <= features[dow_idx] <= 6.0


def test_build_event_examples_labels_suspicious_positive(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [_row(license="license:a"), _row(license="license:b")]
    suspicious_rows = [_row(license="license:c", event_name="drugs:server:GiveItem")]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, manifest, _featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=None,
        random_seed=42,
    )
    assert isinstance(dataset, EventDataset)
    assert len(dataset) == 3
    assert int((dataset.labels == 1).sum()) == 1
    assert int((dataset.labels == 0).sum()) == 2
    pos_idx = int(np.where(dataset.labels == 1)[0][0])
    assert str(dataset.group_ids[pos_idx]) == "312|license:c"
    assert manifest["positive_events"] == 1
    assert manifest["negative_events"] == 2
    assert manifest["total_events"] == 3


def test_build_event_examples_undersamples_negatives(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [_row(license=f"license:{i}") for i in range(20)]
    suspicious_rows = [_row(license="license:sus", event_name="drugs:server:GiveItem")]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, manifest, _featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=5,
        random_seed=42,
    )

    assert int((dataset.labels == 0).sum()) == 5  # 5 * 1 positive


def test_build_event_examples_disables_name_risk_features_by_default(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [_row(license="license:a", event_name="clean:event", record_name="clean:event")]
    suspicious_rows = [_row(license="license:sus", event_name="sus:event", record_name="sus:event")]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, _manifest, featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=None,
        random_seed=42,
    )

    assert isinstance(dataset, EventDataset)
    assert featurizer.suspicious_event_names == frozenset()
    assert featurizer.suspicious_record_names == frozenset()
    assert set(dataset.num_features[:, 0].tolist()) == {0.0}
    assert set(dataset.num_features[:, 1].tolist()) == {0.0}


def test_build_event_examples_disables_standard_meta_features_by_default(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [_row(license="license:a")]
    suspicious_rows = [_row(license="license:sus", event_name="sus:event")]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, manifest, featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=None,
        random_seed=42,
    )

    assert featurizer.no_standard_meta_features is True
    assert manifest["leakage_analysis"]["no_standard_meta_features"] is True
    for feature_name in RowFeaturizer.STANDARD_META_FEATURE_NAMES:
        feature_index = featurizer.NUM_FEATURE_NAMES.index(feature_name)
        assert set(dataset.num_features[:, feature_index].tolist()) == {0.0}


def test_build_event_examples_can_opt_in_to_name_risk_features(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [_row(license="license:a", event_name="clean:event", record_name="clean:event")]
    suspicious_rows = [_row(license="license:sus", event_name="sus:event", record_name="sus:event")]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, _manifest, featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=None,
        random_seed=42,
        no_name_features=False,
    )

    assert featurizer.suspicious_event_names == frozenset({"sus:event"})
    assert featurizer.suspicious_record_names == frozenset({"sus:event"})
    assert sorted(set(dataset.num_features[:, 0].tolist())) == [0.0, 1.0]
    assert sorted(set(dataset.num_features[:, 1].tolist())) == [0.0, 1.0]


def test_build_event_examples_strips_eventai_debug_artifacts_by_default(tmp_path: Path) -> None:
    mixed_path = tmp_path / "mixed.csv"
    suspicious_path = tmp_path / "suspicious.csv"

    mixed_rows = [
        _row(
            license="license:a",
            payload_json="[]",
            meta_extra_json="{}",
        )
    ]
    suspicious_rows = [
        _row(
            license="license:sus",
            payload_json='["arg:item","resource:drugs","bad_item:money","config_path:config.lua"]',
            meta_extra_json='{"resource":"drugs","eventai_type":"EventAI","player_name":"bob","custom":"keep"}',
        )
    ]

    _plain_csv_rows(mixed_path, mixed_rows)
    _plain_csv_rows(suspicious_path, suspicious_rows)

    dataset, manifest, _featurizer = build_event_examples(
        events_input_path=mixed_path,
        events_input_dir=None,
        labeled_input_path=suspicious_path,
        labeled_input_dir=None,
        sample_max_uncompressed_bytes=None,
        max_unlabeled_ratio=None,
        random_seed=42,
    )

    assert manifest["leakage_analysis"]["strip_eventai_debug_features"] is True
    assert float(dataset.num_features[:, 8].max()) == 1.0
    assert float(dataset.num_features[:, 13].max()) == 1.0


def test_assign_event_split_mask_uses_group_timestamps() -> None:
    dataset = EventDataset(
        num_features=np.zeros((4, 2), dtype=np.float32),
        labels=np.array([0, 0, 1, 1], dtype=np.int8),
        group_ids=np.array([
            "312|license:oldest",
            "312|license:older",
            "312|license:newer",
            "312|license:newest",
        ], dtype=object),
        timestamps=np.array([1000, 2000, 3000, 4000], dtype=np.int64),
        event_families=np.array([
            "event:oldest",
            "event:older",
            "event:newer",
            "event:newest",
        ], dtype=object),
    )

    train_mask, validation_mask, test_mask = assign_event_split_mask(
        dataset,
        validation_fraction=0.25,
        test_fraction=0.25,
        random_seed=42,
    )

    assert train_mask.tolist() == [True, True, False, False]
    assert validation_mask.tolist() == [False, False, True, False]
    assert test_mask.tolist() == [False, False, False, True]


def test_assign_event_split_mask_can_hold_out_event_families() -> None:
    dataset = EventDataset(
        num_features=np.zeros((4, 2), dtype=np.float32),
        labels=np.array([0, 0, 1, 1], dtype=np.int8),
        group_ids=np.array([
            "312|license:a",
            "312|license:b",
            "312|license:c",
            "312|license:d",
        ], dtype=object),
        timestamps=np.array([1000, 2000, 3000, 4000], dtype=np.int64),
        event_families=np.array([
            "shared:family",
            "shared:family",
            "rare:family",
            "new:family",
        ], dtype=object),
    )

    train_mask, validation_mask, test_mask = assign_event_split_mask(
        dataset,
        validation_fraction=0.25,
        test_fraction=0.25,
        random_seed=42,
        holdout_mode="event_family_time",
    )

    assert train_mask.tolist() == [True, True, False, False]
    assert validation_mask.tolist() == [False, False, True, False]
    assert test_mask.tolist() == [False, False, False, True]


def test_assign_event_split_mask_expands_validation_and_test_for_min_positives() -> None:
    dataset = EventDataset(
        num_features=np.zeros((6, 2), dtype=np.float32),
        labels=np.array([0, 1, 1, 1, 1, 1], dtype=np.int8),
        group_ids=np.array([
            "312|license:a",
            "312|license:b",
            "312|license:c",
            "312|license:d",
            "312|license:e",
            "312|license:f",
        ], dtype=object),
        timestamps=np.array([1000, 2000, 3000, 4000, 5000, 6000], dtype=np.int64),
        event_families=np.array([
            "family:a",
            "family:b",
            "family:c",
            "family:d",
            "family:e",
            "family:f",
        ], dtype=object),
    )

    train_mask, validation_mask, test_mask = assign_event_split_mask(
        dataset,
        validation_fraction=0.2,
        test_fraction=0.2,
        random_seed=42,
        min_validation_positives=2,
        min_test_positives=2,
    )

    assert train_mask.tolist() == [True, True, False, False, False, False]
    assert validation_mask.tolist() == [False, False, True, True, False, False]
    assert test_mask.tolist() == [False, False, False, False, True, True]


def test_compute_binary_metrics_includes_score_distribution() -> None:
    metrics = compute_binary_metrics(
        y_true=[1, 0, 1, 0],
        scores=[1.0, 0.995, 0.6, 0.1],
        threshold=0.9,
        average_precision_score=lambda y_true, scores: 0.75,
        roc_auc_score=lambda y_true, scores: 0.5,
    )

    distribution = metrics["score_distribution"]
    assert distribution["count"] == 4
    assert distribution["scores_ge_0_90"] == 2
    assert distribution["scores_ge_0_99"] == 2
    assert distribution["scores_eq_1_0"] == 1
    assert distribution["max"] == 1.0
    assert distribution["min"] == 0.1


def test_select_threshold_for_precision_falls_back_to_recall_floor() -> None:
    # Design: two scores tied between positives and negatives so precision can never exceed 0.5.
    # y_true[0]=1,y_true[1]=0 both have score 0.9 → at threshold 0.9: precision=0.5 < 0.99
    # y_true[2]=1,y_true[3]=0 both have score 0.8 → at threshold 0.8: precision=0.5 < 0.99
    # So the primary target (0.99) is never reachable, but recall_floor=0.5 → fallback applies.
    y_true = [1, 0, 1, 0]
    scores = [0.9, 0.9, 0.8, 0.8]
    threshold, met = select_threshold_for_precision(
        y_true=y_true,
        scores=scores,
        target_precision=0.99,
        target_recall_floor=0.5,
    )
    assert met is False
    assert threshold < 1.0  # Fallback picked something useful, not 1.0


def test_select_threshold_for_precision_returns_one_when_no_solution() -> None:
    y_true = [1, 0]
    scores = [0.6, 0.7]
    threshold, met = select_threshold_for_precision(
        y_true=y_true,
        scores=scores,
        target_precision=0.99,
        target_recall_floor=0.0,  # No recall floor → no fallback
    )
    assert threshold == 1.0
    assert met is False
