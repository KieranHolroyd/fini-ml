import csv
import gzip
import threading
from pathlib import Path

from r2_exporter.writer import PartitionedCsvWriter, stable_shard_index


def test_writer_creates_partitioned_gzip_csv(tmp_path: Path) -> None:
    writer = PartitionedCsvWriter(tmp_path, max_rows_per_file=10)
    writer.write_rows(
        [
            {
                "server_id": "2227",
                "event_name": "txsv:checkIfAdmin",
                "record_name": "txsv:checkIfAdmin",
                "source": "1",
                "license": "license:abc",
                "timestamp": "1",
                "payload_json": "[]",
                "meta_logged_in": "true",
                "meta_is_admin": "false",
                "meta_time_since_initialised": "1",
                "meta_coords_x": "0",
                "meta_coords_y": "0",
                "meta_coords_z": "0",
                "meta_state_json": "{}",
                "meta_weapons_json": "[]",
                "meta_shots_json": "[]",
                "meta_extra_json": "{}",
                "source_key": "sample.json",
            },
            {
                "server_id": "2227",
                "event_name": "ox_lib:validateCallback",
                "record_name": "ox_lib:validateCallback",
                "source": "2",
                "license": "license:def",
                "timestamp": "2",
                "payload_json": "[\"one\"]",
                "meta_logged_in": "true",
                "meta_is_admin": "true",
                "meta_time_since_initialised": "2",
                "meta_coords_x": "1",
                "meta_coords_y": "2",
                "meta_coords_z": "3",
                "meta_state_json": "{}",
                "meta_weapons_json": "[]",
                "meta_shots_json": "[]",
                "meta_extra_json": "{}",
                "source_key": "sample-2.json",
            }
        ]
    )
    writer.close()

    output_file = tmp_path / "serverId=2227" / "part-00001.csv.gz"
    assert output_file.exists()

    with gzip.open(output_file, mode="rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert rows[0]["server_id"] == "2227"
    assert {row["event_name"] for row in rows} == {"txsv:checkIfAdmin", "ox_lib:validateCallback"}


def test_writer_flush_is_safe_during_concurrent_partition_creation(tmp_path: Path) -> None:
    writer = PartitionedCsvWriter(tmp_path, max_rows_per_file=10)
    errors: list[Exception] = []

    def write_partition(server_id: int) -> None:
        try:
            writer.write_rows(
                [
                    {
                        "server_id": str(server_id),
                        "event_name": "txsv:checkIfAdmin",
                        "record_name": "txsv:checkIfAdmin",
                        "source": "1",
                        "license": "license:abc",
                        "timestamp": str(server_id),
                        "payload_json": "[]",
                        "meta_logged_in": "true",
                        "meta_is_admin": "false",
                        "meta_time_since_initialised": str(server_id),
                        "meta_coords_x": "0",
                        "meta_coords_y": "0",
                        "meta_coords_z": "0",
                        "meta_state_json": "{}",
                        "meta_weapons_json": "[]",
                        "meta_shots_json": "[]",
                        "meta_extra_json": "{}",
                        "source_key": f"sample-{server_id}.json",
                    }
                ]
            )
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=write_partition, args=(index,)) for index in range(50)]
    for thread in threads:
        thread.start()

    for _ in range(25):
        writer.flush()

    for thread in threads:
        thread.join()

    writer.close()

    assert not errors


def test_writer_can_shard_single_server_output(tmp_path: Path) -> None:
    shard_zero_key = next(key for key in (f"source-{index}" for index in range(1000)) if stable_shard_index(key, 2) == 0)
    shard_one_key = next(key for key in (f"other-{index}" for index in range(1000)) if stable_shard_index(key, 2) == 1)

    writer = PartitionedCsvWriter(tmp_path, write_shards=2, max_rows_per_file=10)
    writer.write_rows(
        [
            {
                "server_id": "2227",
                "event_name": "txsv:checkIfAdmin",
                "record_name": "txsv:checkIfAdmin",
                "source": "1",
                "license": "license:abc",
                "timestamp": "1",
                "payload_json": "[]",
                "meta_logged_in": "true",
                "meta_is_admin": "false",
                "meta_time_since_initialised": "1",
                "meta_coords_x": "0",
                "meta_coords_y": "0",
                "meta_coords_z": "0",
                "meta_state_json": "{}",
                "meta_weapons_json": "[]",
                "meta_shots_json": "[]",
                "meta_extra_json": "{}",
                "source_key": shard_zero_key,
            },
            {
                "server_id": "2227",
                "event_name": "ox_lib:validateCallback",
                "record_name": "ox_lib:validateCallback",
                "source": "2",
                "license": "license:def",
                "timestamp": "2",
                "payload_json": "[]",
                "meta_logged_in": "true",
                "meta_is_admin": "true",
                "meta_time_since_initialised": "2",
                "meta_coords_x": "1",
                "meta_coords_y": "2",
                "meta_coords_z": "3",
                "meta_state_json": "{}",
                "meta_weapons_json": "[]",
                "meta_shots_json": "[]",
                "meta_extra_json": "{}",
                "source_key": shard_one_key,
            },
        ]
    )
    writer.close()

    output_dir = tmp_path / "serverId=2227"
    output_files = sorted(path.name for path in output_dir.glob("part-*.csv.gz"))

    assert output_files == ["part-00-00001.csv.gz", "part-01-00001.csv.gz"]
