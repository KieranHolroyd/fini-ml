from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path

from fini_ml.cli import _build_parser
from fini_ml.labeled_payloads import LabeledPayloadConversionConfig, LabeledPayloadConverter


def test_labeled_payload_converter_writes_csv_with_real_meta(tmp_path: Path) -> None:
    input_dir = tmp_path / "payloads"
    input_dir.mkdir()
    payload_path = input_dir / "server-371-source-1-license-abc.json"
    payload_path.write_text(
        json.dumps(
            {
                "serverId": 371,
                "events": {
                    "drugs:server:GiveItem": [
                        {
                            "name": "drugs:server:GiveItem",
                            "source": "3524855",
                            "license": "license:4085430aaaaa8b2e0f351463fa3a73172f014a65",
                            "payload": ["sorted_money", 25400],
                            "timestamp": 1773574607000,
                            "sourceKey": "payload-row-1",
                            "meta": {
                                "loggedIn": True,
                                "isAdmin": False,
                                "timeSinceInitialised": 123,
                                "coords": [1, 2, 3],
                                "state": {"cash": 10},
                                "weapons": ["pistol"],
                                "shots": [],
                                "resource": "drugs",
                            },
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "suspicious-events" / "events.from-payloads.csv"

    stats = LabeledPayloadConverter(
        LabeledPayloadConversionConfig(
            input_dir=input_dir,
            output_path=output_path,
        )
    ).run()

    assert stats.files_read == 1
    assert stats.rows_written == 1

    with output_path.open(mode="r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1
    assert rows[0]["event_name"] == "drugs:server:GiveItem"
    assert rows[0]["meta_logged_in"] == "true"
    assert rows[0]["meta_is_admin"] == "false"
    assert rows[0]["meta_time_since_initialised"] == "123"
    assert rows[0]["meta_coords_z"] == "3"
    assert rows[0]["meta_state_json"] == '{"cash":10}'
    assert rows[0]["meta_weapons_json"] == '["pistol"]'
    assert rows[0]["meta_extra_json"] == '{"resource":"drugs"}'
    assert rows[0]["source_key"] == "payload-row-1"


def test_import_labeled_payloads_command_is_registered() -> None:
    parser = _build_parser()

    args = parser.parse_args(
        [
            "import-labeled-payloads",
            "--input-dir",
            "data/labeled-events",
        ]
    )

    assert isinstance(args, Namespace)
    assert args.command == "import-labeled-payloads"
    assert args.input_dir == Path("data/labeled-events")
    assert args.output_path == Path("data/suspicious-events/events.from-payloads.csv")