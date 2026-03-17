from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


FEATURE_SCHEMA_VERSION = "v5"


class RowFeaturizer:
    """Converts a single CSV event row into the flat numeric feature vector used at inference time."""

    STANDARD_META_FEATURE_NAMES: list[str] = [
        "meta_logged_in",
        "meta_is_admin",
        "meta_time_since_initialised",
        "meta_coords_x",
        "meta_coords_y",
        "meta_coords_z",
        "meta_state_key_count",
        "meta_weapons_count",
        "meta_shots_count",
    ]

    CAT_FEATURE_NAMES: list[str] = []
    NUM_FEATURE_NAMES: list[str] = [
        "event_name_risk",
        "record_name_risk",
        "meta_logged_in",
        "meta_is_admin",
        "meta_time_since_initialised",
        "meta_coords_x",
        "meta_coords_y",
        "meta_coords_z",
        "payload_item_count",
        "payload_char_count",
        "meta_state_key_count",
        "meta_weapons_count",
        "meta_shots_count",
        "meta_extra_key_count",
        "hour_of_day",
        "day_of_week",
    ]

    def __init__(
        self,
        suspicious_event_names: frozenset[str] | None = None,
        suspicious_record_names: frozenset[str] | None = None,
        no_standard_meta_features: bool = False,
    ) -> None:
        self.suspicious_event_names: frozenset[str] = suspicious_event_names or frozenset()
        self.suspicious_record_names: frozenset[str] = suspicious_record_names or frozenset()
        self.no_standard_meta_features = no_standard_meta_features

    @property
    def feature_names(self) -> list[str]:
        return self.NUM_FEATURE_NAMES

    @property
    def cat_feature_indices(self) -> list[int]:
        return []

    def featurize(self, row: dict[str, str]) -> list[Any]:
        event_name = row.get("event_name") or ""
        record_name = row.get("record_name") or ""

        if self.no_standard_meta_features:
            logged_in_value = 0.0
            is_admin_value = 0.0
            time_since = 0.0
            coords_x = 0.0
            coords_y = 0.0
            coords_z = 0.0
            state_key_count = 0.0
            weapons_count = 0.0
            shots_count = 0.0
        else:
            logged_in = parse_bool(row.get("meta_logged_in"))
            is_admin = parse_bool(row.get("meta_is_admin"))
            logged_in_value = -1.0 if logged_in is None else (1.0 if logged_in else 0.0)
            is_admin_value = -1.0 if is_admin is None else (1.0 if is_admin else 0.0)
            time_since = parse_float(row.get("meta_time_since_initialised")) or 0.0
            coords_x = parse_float(row.get("meta_coords_x")) or 0.0
            coords_y = parse_float(row.get("meta_coords_y")) or 0.0
            coords_z = parse_float(row.get("meta_coords_z")) or 0.0
            state_key_count = float(json_key_count(row.get("meta_state_json") or "{}"))
            weapons_count = float(json_list_count(row.get("meta_weapons_json") or "[]"))
            shots_count = float(json_list_count(row.get("meta_shots_json") or "[]"))

        payload_raw = row.get("payload_json") or ""
        payload_items = load_json(payload_raw, [])
        if not isinstance(payload_items, list):
            payload_items = []
        payload_item_count = float(len(payload_items))
        payload_char_count = float(len(payload_raw))

        extra_key_count = float(json_key_count(row.get("meta_extra_json") or "{}"))

        timestamp_ms = parse_int(row.get("timestamp"))
        if timestamp_ms is not None:
            dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
            hour_of_day = float(dt.hour)
            day_of_week = float(dt.weekday())
        else:
            hour_of_day = 0.0
            day_of_week = 0.0

        event_name_risk = 1.0 if event_name in self.suspicious_event_names else 0.0
        record_name_risk = 1.0 if record_name in self.suspicious_record_names else 0.0

        return [
            event_name_risk,
            record_name_risk,
            logged_in_value,
            is_admin_value,
            time_since,
            coords_x,
            coords_y,
            coords_z,
            payload_item_count,
            payload_char_count,
            state_key_count,
            weapons_count,
            shots_count,
            extra_key_count,
            hour_of_day,
            day_of_week,
        ]


def parse_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    return None


def parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def json_key_count(raw_value: str) -> int:
    value = load_json(raw_value, {})
    if isinstance(value, dict):
        return len(value)
    return 0


def json_list_count(raw_value: str) -> int:
    value = load_json(raw_value, [])
    if isinstance(value, list):
        return len(value)
    return 0


def load_json(raw_value: str, default: Any) -> Any:
    if not raw_value:
        return default
    try:
        return json.loads(raw_value)
    except json.JSONDecodeError:
        return default