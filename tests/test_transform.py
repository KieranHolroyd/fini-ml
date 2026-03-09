from r2_exporter.transform import build_rows


def test_build_rows_flattens_events() -> None:
    document = {
        "serverId": 2227,
        "events": {
            "txsv:checkIfAdmin": [
                {
                    "name": "txsv:checkIfAdmin",
                    "source": "1",
                    "license": "license:abc",
                    "payload": [],
                    "timestamp": 1772380295102,
                    "meta": {
                        "loggedIn": True,
                        "coords": [0, 0, 0.989013671875],
                        "state": {},
                        "isAdmin": False,
                        "timeSinceInitialised": 1772380295102,
                        "weapons": [],
                        "shots": [],
                    },
                }
            ]
        },
    }

    rows = build_rows(document, source_key="sample.json")

    assert len(rows) == 1
    assert rows[0]["server_id"] == "2227"
    assert rows[0]["event_name"] == "txsv:checkIfAdmin"
    assert rows[0]["meta_logged_in"] == "true"
    assert rows[0]["meta_is_admin"] == "false"
    assert rows[0]["meta_coords_z"] == "0.989013671875"
    assert rows[0]["source_key"] == "sample.json"
