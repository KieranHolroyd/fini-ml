from __future__ import annotations

import csv
from pathlib import Path

from fini_ml.eventai import EventAIConversionConfig, EventAIConverter, convert_eventai_row


def test_convert_eventai_row_maps_into_training_schema(tmp_path: Path) -> None:
    row = {
        "timestamp": "2026-03-15 11:36:47",
        "fileid": "2378",
        "playerid": "3524855",
        "serverid": "371",
        "type": "EventAI",
        "message": "detections.log / 371 / 3524855",
        "data": '["eventName(drugs:server:GiveItem)","args([\\"sorted_money\\",25400,\\"token\\"])"]',
        "debugdata": '["resource(drugs)","badItemsFound([\\"sorted_money\\"])","configPaths([\\"config.lua\\"])"]',
        "identifiers": '{"license":"4085430aaaaa8b2e0f351463fa3a73172f014a65","steam":"11000016e460369"}',
        "license": "4085430aaaaa8b2e0f351463fa3a73172f014a65",
        "license2": "4085430aaaaa8b2e0f351463fa3a73172f014a65",
        "name": "bobban70",
        "ip": "94.191.136.2",
        "discord": "894954891397705809",
        "screenshot": "https://s3.fini.dev/i/example.jpg",
        "uid": "",
        "steam": "11000016e460369",
    }

    converted = convert_eventai_row(row, row_index=3, source_path=tmp_path / "eventai.csv")

    assert converted is not None
    assert converted["server_id"] == "371"
    assert converted["event_name"] == "drugs:server:GiveItem"
    assert converted["record_name"] == ""
    assert converted["source"] == "3524855"
    assert converted["license"] == "license:4085430aaaaa8b2e0f351463fa3a73172f014a65"
    assert converted["timestamp"] == "1773574607000"
    assert '"sorted_money"' in converted["payload_json"]
    assert '"resource:drugs"' in converted["payload_json"]
    assert '"bad_item:sorted_money"' in converted["payload_json"]
    assert '"config_path:config.lua"' in converted["payload_json"]
    assert '"player_name":"bobban70"' in converted["meta_extra_json"]
    assert converted["source_key"] == "eventai.csv:3:371:license:4085430aaaaa8b2e0f351463fa3a73172f014a65"


def test_eventai_converter_writes_output_csv(tmp_path: Path) -> None:
    input_path = tmp_path / "eventai.csv"
    output_path = tmp_path / "suspicious-events" / "events.csv"
    with input_path.open(mode="w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["timestamp", "playerid", "serverid", "type", "data", "debugdata", "identifiers", "license"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": "2026-03-15 11:36:47",
                "playerid": "3524855",
                "serverid": "371",
                "type": "EventAI",
                "data": '["eventName(drugs:server:GiveItem)","args([\\"sorted_money\\",25400])"]',
                "debugdata": '["resource(drugs)"]',
                "identifiers": '{"license":"4085430aaaaa8b2e0f351463fa3a73172f014a65"}',
                "license": "4085430aaaaa8b2e0f351463fa3a73172f014a65",
            }
        )

    stats = EventAIConverter(EventAIConversionConfig(input_path=input_path, output_path=output_path)).run()

    assert stats.rows_read == 1
    assert stats.rows_written == 1

    with output_path.open(mode="r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["event_name"] == "drugs:server:GiveItem"
    assert rows[0]["record_name"] == ""
    assert rows[0]["license"] == "license:4085430aaaaa8b2e0f351463fa3a73172f014a65"