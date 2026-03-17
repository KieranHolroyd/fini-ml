from __future__ import annotations

from pathlib import Path

from fini_ml.positive_events import (
    _load_positive_events_json,
    convert_positive_events_records,
    write_positive_event_payloads,
)


def test_convert_positive_events_records_builds_grouped_payload() -> None:
    records = [
        {
            "timestamp": "2026-03-17 11:13:07",
            "playerid": "2610211",
            "serverid": "371",
            "type": "EventAI",
            "message": "detections.log / 371 / 2610211",
            "data": '["eventName(drugs:server:GiveItem)","args([\\"sorted_money\\",25400,\\"token\\"])"]',
            "debugdata": '["resource(drugs)","badItemsFound([\\"sorted_money\\"])","configPaths([\\"config.lua\\"])"]',
            "identifiers": '{"license":"049f9cc8bb1de2ccdaac2c9a9e58d31d71ecb989"}',
            "license": "049f9cc8bb1de2ccdaac2c9a9e58d31d71ecb989",
            "name": "Adr1ANWAssen",
            "discord": "1155561078072291430",
            "ip": "82.196.98.4",
            "filename": "detections.log",
        }
    ]

    payloads = convert_positive_events_records(records, Path("positive-events.json"))

    assert len(payloads) == 1
    payload = payloads[0]
    assert payload["serverId"] == 371
    assert payload["metadata"]["source"] == "2610211"
    assert payload["metadata"]["license"] == "license:049f9cc8bb1de2ccdaac2c9a9e58d31d71ecb989"
    assert "drugs:server:GiveItem" in payload["events"]
    event = payload["events"]["drugs:server:GiveItem"][0]
    assert event["name"] == "drugs:server:GiveItem"
    assert event["payload"][0] == "sorted_money"
    assert "bad_item:sorted_money" in event["payload"]
    assert event["meta"]["coords"] == [0, 0, 0]
    assert event["meta"]["eventai_type"] == "EventAI"
    assert event["meta"]["resource"] == "drugs"
    assert event["meta"]["player_name"] == "Adr1ANWAssen"
    assert "fileid" not in event["meta"]
    assert event["meta"]["raw_data"][0] == "eventName(drugs:server:GiveItem)"
    assert event["sourceKey"] == "positive-events.json:1:371:license:049f9cc8bb1de2ccdaac2c9a9e58d31d71ecb989"


def test_write_positive_event_payloads_writes_single_output(tmp_path: Path) -> None:
    payloads = [{"serverId": 371, "events": {}, "metadata": {"source": "2610211", "license": "license:abc"}}]

    written = write_positive_event_payloads(
        payloads,
        output_path=tmp_path / "positive-events-payload.json",
        output_dir=None,
        overwrite=False,
    )

    assert written == [tmp_path / "positive-events-payload.json"]
    assert written[0].exists()


def test_load_positive_events_json_repairs_missing_object_commas() -> None:
    raw_text = '[{"serverid":371,"timestamp":"2026-03-17 11:13:07"}{"serverid":372,"timestamp":"2026-03-17 11:13:08"}]'

    parsed = _load_positive_events_json(raw_text)

    assert isinstance(parsed, list)
    assert len(parsed) == 2
    assert parsed[0]["serverid"] == 371
    assert parsed[1]["serverid"] == 372