from __future__ import annotations

import gzip
import json
from pathlib import Path

from r2_exporter.training_data import TrainingDataConfig, TrainingDatasetBuilder, discover_partition_files


def _write_partition(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as handle:
        handle.write("server_id,event_name\n")
        for row in rows:
            handle.write(row)


def test_discover_partition_files_finds_nested_export_parts(tmp_path: Path) -> None:
    _write_partition(tmp_path / "serverId=312" / "part-00001.csv.gz", ["312,a\n"])
    _write_partition(tmp_path / "serverId=999" / "part-00002.csv.gz", ["999,b\n"])

    partitions = discover_partition_files(tmp_path)

    assert [partition.path.name for partition in partitions] == ["part-00001.csv.gz", "part-00002.csv.gz"]
    assert all(partition.compressed_size > 0 for partition in partitions)


def test_training_builder_stops_at_uncompressed_budget_with_partial_final_partition(tmp_path: Path) -> None:
    input_dir = tmp_path / "export"
    row_one = "312,alpha\n"
    row_two = "312,beta\n"
    row_three = "312,gamma\n"
    _write_partition(input_dir / "serverId=312" / "part-00001.csv.gz", [row_one, row_two, row_three])

    output_path = tmp_path / "training.csv.gz"
    manifest_path = tmp_path / "training-manifest.json"
    budget = len(row_one.encode("utf-8")) + len(row_two.encode("utf-8"))

    stats = TrainingDatasetBuilder(
        TrainingDataConfig(
            input_dir=input_dir,
            output_path=output_path,
            manifest_path=manifest_path,
            max_uncompressed_bytes=budget,
            random_seed=1,
        )
    ).run()

    assert stats.rows_written == 2
    assert stats.uncompressed_bytes_written == budget

    with gzip.open(output_path, mode="rt", encoding="utf-8", newline="") as handle:
        lines = handle.read().splitlines()

    assert lines == ["server_id,event_name", "312,alpha", "312,beta"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stats"]["rows_written"] == 2
    assert manifest["selected_partitions"][0]["partial"] is True
    assert manifest["selected_partitions"][0]["rows_written"] == 2


def test_training_builder_is_reproducible_for_same_seed(tmp_path: Path) -> None:
    input_dir = tmp_path / "export"
    _write_partition(input_dir / "serverId=100" / "part-00001.csv.gz", ["100,a\n"])
    _write_partition(input_dir / "serverId=200" / "part-00001.csv.gz", ["200,b\n"])
    _write_partition(input_dir / "serverId=300" / "part-00001.csv.gz", ["300,c\n"])

    config_one = TrainingDataConfig(
        input_dir=input_dir,
        output_path=tmp_path / "training-one.csv.gz",
        manifest_path=tmp_path / "training-one.json",
        max_uncompressed_bytes=1024,
        random_seed=99,
    )
    config_two = TrainingDataConfig(
        input_dir=input_dir,
        output_path=tmp_path / "training-two.csv.gz",
        manifest_path=tmp_path / "training-two.json",
        max_uncompressed_bytes=1024,
        random_seed=99,
    )

    TrainingDatasetBuilder(config_one).run()
    TrainingDatasetBuilder(config_two).run()

    manifest_one = json.loads(config_one.manifest_path.read_text(encoding="utf-8"))
    manifest_two = json.loads(config_two.manifest_path.read_text(encoding="utf-8"))

    assert [item["path"] for item in manifest_one["selected_partitions"]] == [
        item["path"] for item in manifest_two["selected_partitions"]
    ]

    with gzip.open(config_one.output_path, mode="rt", encoding="utf-8", newline="") as handle:
        output_one = handle.read()
    with gzip.open(config_two.output_path, mode="rt", encoding="utf-8", newline="") as handle:
        output_two = handle.read()

    assert output_one == output_two