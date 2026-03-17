from __future__ import annotations

import json
from typing import Any


CSV_COLUMNS = [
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


def _json_dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def _normalize_bool(value: Any) -> str:
    if value is None:
        return ""
    return "true" if bool(value) else "false"


def _normalize_coords(meta: dict[str, Any]) -> tuple[str, str, str]:
    coords = meta.get("coords")
    if not isinstance(coords, list):
        return "", "", ""

    values = [str(coords[index]) if index < len(coords) else "" for index in range(3)]
    return values[0], values[1], values[2]


def build_rows(document: dict[str, Any], source_key: str) -> list[dict[str, str]]:
    server_id = document.get("serverId")
    events = document.get("events")
    if server_id is None:
        raise ValueError("document missing serverId")
    if not isinstance(events, dict):
        raise ValueError("document missing events mapping")

    rows: list[dict[str, str]] = []
    for event_name, records in events.items():
        if not isinstance(records, list):
            continue

        for record in records:
            if not isinstance(record, dict):
                continue

            meta = record.get("meta")
            if not isinstance(meta, dict):
                meta = {}

            coords_x, coords_y, coords_z = _normalize_coords(meta)
            extra_meta = {
                key: value
                for key, value in meta.items()
                if key
                not in {
                    "loggedIn",
                    "isAdmin",
                    "timeSinceInitialised",
                    "coords",
                    "state",
                    "weapons",
                    "shots",
                }
            }

            rows.append(
                {
                    "server_id": str(server_id),
                    "event_name": str(event_name),
                    "record_name": str(record.get("name", event_name)),
                    "source": str(record.get("source", "")),
                    "license": str(record.get("license", "")),
                    "timestamp": str(record.get("timestamp", "")),
                    "payload_json": _json_dumps(record.get("payload", [])),
                    "meta_logged_in": _normalize_bool(meta.get("loggedIn")),
                    "meta_is_admin": _normalize_bool(meta.get("isAdmin")),
                    "meta_time_since_initialised": str(meta.get("timeSinceInitialised", "")),
                    "meta_coords_x": coords_x,
                    "meta_coords_y": coords_y,
                    "meta_coords_z": coords_z,
                    "meta_state_json": _json_dumps(meta.get("state", {})),
                    "meta_weapons_json": _json_dumps(meta.get("weapons", [])),
                    "meta_shots_json": _json_dumps(meta.get("shots", [])),
                    "meta_extra_json": _json_dumps(extra_meta),
                    "source_key": str(record.get("sourceKey") or source_key),
                }
            )

    return rows
