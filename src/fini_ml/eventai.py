from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .transform import CSV_COLUMNS


@dataclass(frozen=True)
class EventAIConversionConfig:
    input_path: Path
    output_path: Path
    overwrite: bool = False


@dataclass(frozen=True)
class EventAIConversionStats:
    rows_read: int
    rows_written: int
    output_path: str


class EventAIConverter:
    def __init__(self, config: EventAIConversionConfig) -> None:
        self._config = config

    def run(self) -> EventAIConversionStats:
        if not self._config.input_path.exists():
            raise FileNotFoundError(f"EventAI input does not exist: {self._config.input_path}")
        if self._config.output_path.exists() and not self._config.overwrite:
            raise FileExistsError(f"output already exists: {self._config.output_path}")

        self._config.output_path.parent.mkdir(parents=True, exist_ok=True)

        rows_read = 0
        rows_written = 0
        with self._config.input_path.open(mode="r", encoding="utf-8", newline="") as input_handle:
            reader = csv.DictReader(input_handle)
            with self._config.output_path.open(mode="w", encoding="utf-8", newline="") as output_handle:
                writer = csv.DictWriter(output_handle, fieldnames=CSV_COLUMNS)
                writer.writeheader()

                for row_index, row in enumerate(reader, start=1):
                    rows_read += 1
                    converted = convert_eventai_row(row, row_index=row_index, source_path=self._config.input_path)
                    if converted is None:
                        continue
                    writer.writerow(converted)
                    rows_written += 1

        return EventAIConversionStats(
            rows_read=rows_read,
            rows_written=rows_written,
            output_path=str(self._config.output_path),
        )


def convert_eventai_row(row: dict[str, str], row_index: int, source_path: Path) -> dict[str, str] | None:
    server_id = _first_non_empty(row.get("serverid"), row.get("server_id"))
    license_value = _normalize_license(
        _first_non_empty(row.get("license"), _extract_identifier_value(row.get("identifiers"), "license"), row.get("license2"))
    )
    timestamp = _parse_timestamp(row.get("timestamp"))
    event_name = _extract_event_name(row.get("data"))

    if not server_id or not license_value or not timestamp or not event_name:
        return None

    debug_payload = _extract_debug_payload(row.get("debugdata"))
    payload_items = _build_payload_items(row.get("data"), debug_payload)

    extra_meta = {
        "eventai_type": row.get("type", ""),
        "message": row.get("message", ""),
        "resource": debug_payload.get("resource", ""),
        "bad_items_found": debug_payload.get("badItemsFound", []),
        "config_paths": debug_payload.get("configPaths", []),
        "debug_fields": debug_payload,
        "player_name": row.get("name", ""),
        "ip": row.get("ip", ""),
        "discord": row.get("discord", ""),
        "fileid": row.get("fileid", ""),
        "playerid": row.get("playerid", ""),
        "screenshot": row.get("screenshot", ""),
        "identifiers": _json_loads(row.get("identifiers"), {}),
        "raw_data": _json_loads(row.get("data"), []),
        "raw_debugdata": _json_loads(row.get("debugdata"), []),
    }

    return {
        "server_id": server_id,
        "event_name": event_name,
        "record_name": "",
        "source": _first_non_empty(row.get("playerid"), row.get("uid"), row.get("steam"), "eventai"),
        "license": license_value,
        "timestamp": timestamp,
        "payload_json": json.dumps(payload_items, separators=(",", ":"), sort_keys=False),
        "meta_logged_in": "",
        "meta_is_admin": "",
        "meta_time_since_initialised": "",
        "meta_coords_x": "",
        "meta_coords_y": "",
        "meta_coords_z": "",
        "meta_state_json": "{}",
        "meta_weapons_json": "[]",
        "meta_shots_json": "[]",
        "meta_extra_json": json.dumps(_drop_empty_values(extra_meta), separators=(",", ":"), sort_keys=True),
        "source_key": f"{source_path.name}:{row_index}:{server_id}:{license_value}",
    }


def _extract_event_name(raw_data: str | None) -> str:
    parsed = _json_loads(raw_data, [])
    if not isinstance(parsed, list):
        return ""
    for item in parsed:
        if not isinstance(item, str):
            continue
        field_name, field_value = _parse_wrapped_field(item)
        if field_name == "eventName" and isinstance(field_value, str):
            return field_value
    return ""


def _build_payload_items(raw_data: str | None, debug_payload: dict[str, Any]) -> list[Any]:
    payload_items: list[Any] = []
    parsed = _json_loads(raw_data, [])
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, str):
                continue
            field_name, field_value = _parse_wrapped_field(item)
            if field_name == "args":
                if isinstance(field_value, list):
                    payload_items.extend(field_value)
                elif field_value not in (None, ""):
                    payload_items.append(field_value)

    resource = debug_payload.get("resource")
    if isinstance(resource, str) and resource:
        payload_items.append(f"resource:{resource}")

    bad_items = debug_payload.get("badItemsFound")
    if isinstance(bad_items, list):
        for item in bad_items:
            if item not in (None, ""):
                payload_items.append(f"bad_item:{item}")

    config_paths = debug_payload.get("configPaths")
    if isinstance(config_paths, list):
        for item in config_paths:
            if item not in (None, ""):
                payload_items.append(f"config_path:{item}")

    return payload_items


def _extract_debug_payload(raw_debugdata: str | None) -> dict[str, Any]:
    parsed = _json_loads(raw_debugdata, [])
    if not isinstance(parsed, list):
        return {}

    debug_payload: dict[str, Any] = {}
    for item in parsed:
        if not isinstance(item, str):
            continue
        field_name, field_value = _parse_wrapped_field(item)
        if field_name:
            debug_payload[field_name] = field_value
    return debug_payload


def _parse_wrapped_field(value: str) -> tuple[str, Any]:
    open_index = value.find("(")
    if open_index <= 0 or not value.endswith(")"):
        return "", value

    field_name = value[:open_index]
    raw_inner = value[open_index + 1 : -1]
    parsed_inner = _json_loads(raw_inner, raw_inner)
    return field_name, parsed_inner


def _extract_identifier_value(raw_identifiers: str | None, key: str) -> str:
    identifiers = _json_loads(raw_identifiers, {})
    if not isinstance(identifiers, dict):
        return ""
    value = identifiers.get(key)
    if value is None:
        return ""
    return str(value)


def _parse_timestamp(raw_timestamp: str | None) -> str:
    if raw_timestamp in (None, ""):
        return ""
    parsed = datetime.strptime(raw_timestamp.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    return str(int(parsed.timestamp() * 1000))


def _normalize_license(value: str | None) -> str:
    if value in (None, ""):
        return ""
    normalized = str(value).strip()
    if not normalized:
        return ""
    if normalized.startswith("license:"):
        return normalized
    return f"license:{normalized}"


def _json_loads(raw_value: str | None, default: Any) -> Any:
    if raw_value in (None, ""):
        return default
    try:
        return json.loads(raw_value)
    except Exception:
        return default


def _first_non_empty(*values: str | None) -> str:
    for value in values:
        if value is None:
            continue
        stripped = str(value).strip()
        if stripped:
            return stripped
    return ""


def _drop_empty_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _drop_empty_values(item)
            for key, item in value.items()
            if item not in (None, "", [], {})
        }
    if isinstance(value, list):
        return [_drop_empty_values(item) for item in value if item not in (None, "", [], {})]
    return value