from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from .transform import CSV_COLUMNS, build_rows


@dataclass(frozen=True)
class LabeledPayloadConversionConfig:
    output_path: Path
    input_path: Path | None = None
    input_dir: Path | None = None
    overwrite: bool = False


@dataclass(frozen=True)
class LabeledPayloadConversionStats:
    files_read: int
    rows_written: int
    output_path: str


class LabeledPayloadConverter:
    def __init__(self, config: LabeledPayloadConversionConfig) -> None:
        self._config = config

    def run(self) -> LabeledPayloadConversionStats:
        input_paths = self._resolve_input_paths()
        if self._config.output_path.exists() and not self._config.overwrite:
            raise FileExistsError(f"output already exists: {self._config.output_path}")

        self._config.output_path.parent.mkdir(parents=True, exist_ok=True)

        rows_written = 0
        with self._config.output_path.open(mode="w", encoding="utf-8", newline="") as output_handle:
            writer = csv.DictWriter(output_handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()

            for input_path in input_paths:
                with input_path.open("r", encoding="utf-8") as input_handle:
                    payload = json.load(input_handle)
                rows = build_rows(payload, source_key=input_path.name)
                writer.writerows(rows)
                rows_written += len(rows)

        return LabeledPayloadConversionStats(
            files_read=len(input_paths),
            rows_written=rows_written,
            output_path=str(self._config.output_path),
        )

    def _resolve_input_paths(self) -> list[Path]:
        if self._config.input_path is not None and self._config.input_dir is not None:
            raise ValueError("provide only one of input_path or input_dir")
        if self._config.input_path is None and self._config.input_dir is None:
            raise ValueError("missing required input_path or input_dir")

        if self._config.input_path is not None:
            if not self._config.input_path.exists():
                raise FileNotFoundError(f"labeled payload input does not exist: {self._config.input_path}")
            return [self._config.input_path]

        assert self._config.input_dir is not None
        if not self._config.input_dir.exists():
            raise FileNotFoundError(f"labeled payload input does not exist: {self._config.input_dir}")

        input_paths = sorted(path for path in self._config.input_dir.glob("*.json") if path.is_file())
        if not input_paths:
            raise ValueError(f"no JSON payload files found in {self._config.input_dir}")
        return input_paths