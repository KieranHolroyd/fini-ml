from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .eventai import (
    _build_payload_items,
    _drop_empty_values,
    _extract_debug_payload,
    _extract_event_name,
    _extract_identifier_value,
    _first_non_empty,
    _normalize_license,
    _parse_timestamp,
)


def convert_positive_events_records(records: list[dict[str, Any]], source_path: Path) -> list[dict[str, Any]]:
    grouped_payloads: dict[tuple[str, str, str], dict[str, Any]] = {}

    for row_index, row in enumerate(records, start=1):
        server_id = _first_non_empty(row.get("serverid"), row.get("server_id"))
        source = _first_non_empty(row.get("playerid"), row.get("uid"), row.get("steam"), "eventai")
        license_value = _normalize_license(
            _first_non_empty(
                row.get("license"),
                _extract_identifier_value(row.get("identifiers"), "license"),
                row.get("license2"),
            )
        )
        timestamp = _parse_timestamp(row.get("timestamp"))
        event_name = _extract_event_name(row.get("data"))

        if not server_id or not license_value or not timestamp or not event_name:
            continue

        key = (server_id, source, license_value)
        payload = grouped_payloads.get(key)
        if payload is None:
            payload = {
                "serverId": _coerce_server_id(server_id),
                "events": defaultdict(list),
                "metadata": {
                    "source": source,
                    "license": license_value,
                    "inputFile": source_path.name,
                    "playerName": row.get("name", ""),
                    "discord": row.get("discord", ""),
                    "ip": row.get("ip", ""),
                },
            }
            grouped_payloads[key] = payload

        debug_payload = _extract_debug_payload(row.get("debugdata"))
        payload_items = _build_payload_items(row.get("data"), debug_payload)
        extra_meta = _drop_empty_values(
            {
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
                "identifiers": _safe_json_loads(row.get("identifiers"), {}),
                "raw_data": _safe_json_loads(row.get("data"), []),
                "raw_debugdata": _safe_json_loads(row.get("debugdata"), []),
            }
        )
        event = {
            "name": event_name,
            "source": source,
            "license": license_value,
            "payload": payload_items,
            "timestamp": int(timestamp),
            "meta": {
                "loggedIn": None,
                "isAdmin": None,
                "timeSinceInitialised": None,
                "coords": [0, 0, 0],
                "state": {},
                "weapons": [],
                "shots": [],
                **extra_meta,
            },
            "sourceKey": f"{source_path.name}:{row_index}:{server_id}:{license_value}",
        }
        payload["events"][event_name].append(event)

    result: list[dict[str, Any]] = []
    for payload in grouped_payloads.values():
        payload["events"] = dict(payload["events"])
        payload["metadata"] = _drop_empty_values(payload["metadata"])
        result.append(payload)
    return result


def load_positive_events(input_path: Path) -> list[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as handle:
        raw_text = handle.read()
    parsed = _load_positive_events_json(raw_text)
    if not isinstance(parsed, list):
        raise ValueError(f"expected a JSON array in {input_path}")
    rows = [row for row in parsed if isinstance(row, dict)]
    return rows


def _load_positive_events_json(raw_text: str) -> Any:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        repaired = re.sub(r"}\s*{", "},{", raw_text)
        return json.loads(repaired)


def write_positive_event_payloads(
    payloads: list[dict[str, Any]],
    output_path: Path | None,
    output_dir: Path | None,
    overwrite: bool,
) -> list[Path]:
    if not payloads:
        raise ValueError("no valid positive-event rows could be converted")

    if len(payloads) == 1:
        target = output_path or Path("positive-events-payload.json")
        _write_json(target, payloads[0], overwrite=overwrite)
        return [target]

    if output_dir is None:
        base_output = output_path or Path("positive-events-payload.json")
        output_dir = base_output.with_suffix("")

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for payload in payloads:
        metadata = payload.get("metadata", {})
        source = str(metadata.get("source", "unknown"))
        license_value = str(metadata.get("license", "unknown")).replace("license:", "")
        server_id = str(payload.get("serverId", "unknown"))
        target = output_dir / f"server-{server_id}-source-{_safe_name(source)}-license-{_safe_name(license_value)}.json"
        _write_json(target, payload, overwrite=overwrite)
        written_paths.append(target)
    return written_paths


def _write_json(path: Path, payload: dict[str, Any], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _safe_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value)
    return safe.strip("-") or "unknown"


def _coerce_server_id(value: str) -> int | str:
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def _safe_json_loads(raw_value: Any, default: Any) -> Any:
    if raw_value in (None, ""):
        return default
    try:
        return json.loads(raw_value)
    except Exception:
        return default


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert EventAI positive-events JSON into grouped payloads accepted by the AI detection pipeline.",
    )
    parser.add_argument("--input-path", type=Path, default=Path("positive-events.json"))
    parser.add_argument("--output-path", type=Path, default=Path("positive-events-payload.json"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    records = load_positive_events(args.input_path)
    payloads = convert_positive_events_records(records, args.input_path)
    written = write_positive_event_payloads(
        payloads,
        output_path=args.output_path,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )

    print(f"converted {len(records)} rows into {len(written)} payload file(s)")
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())