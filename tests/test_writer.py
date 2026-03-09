import csv
import gzip
from pathlib import Path

from r2_exporter.writer import PartitionedCsvWriter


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
