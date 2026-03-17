from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from fini_ml.scorer import RowScorer


_WORKER_SCORER: RowScorer | None = None
_WORKER_THRESHOLD: float | None = None
_WORKER_PRETTY: bool = False
_WORKER_OUTPUT_DIR: Path | None = None
_WORKER_OVERWRITE: bool = True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal inference-only CLI for fini-ml scoring.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    score_parser = subparsers.add_parser("score", help="Score flat CSV rows using a trained model")
    score_parser.add_argument("--model-path", type=Path, required=True)
    score_parser.add_argument("--input-path", type=Path, default=None)
    score_parser.add_argument("--output-path", type=Path, default=None)
    score_parser.add_argument("--threshold", type=float, default=None)
    score_parser.add_argument("--batch-size", type=int, default=1000)

    score_event_parser = subparsers.add_parser("score-event", help="Score nested JSON event payloads using a trained model")
    score_event_parser.add_argument("--model-path", type=Path, required=True)
    score_event_parser.add_argument("--input-path", type=Path, default=None)
    score_event_parser.add_argument("--output-path", type=Path, default=None)
    score_event_parser.add_argument("--threshold", type=float, default=None)
    score_event_parser.add_argument("--pretty", action="store_true")

    score_dir_parser = subparsers.add_parser("score-dir", help="Score all nested JSON payloads in a directory using one model load")
    score_dir_parser.add_argument("--model-path", type=Path, required=True)
    score_dir_parser.add_argument("--input-dir", type=Path, required=True)
    score_dir_parser.add_argument("--output-dir", type=Path, required=True)
    score_dir_parser.add_argument("--threshold", type=float, default=None)
    score_dir_parser.add_argument("--pretty", action="store_true")
    score_dir_parser.add_argument("--glob", default="*.json")
    score_dir_parser.add_argument("--summary-path", type=Path, default=None)
    score_dir_parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 1))
    score_dir_parser.add_argument("--overwrite", action="store_true")

    return parser


def _run_score(args: argparse.Namespace) -> int:
    scorer = RowScorer.from_artifact_path(args.model_path)
    input_handle = open(args.input_path, "r", encoding="utf-8", newline="") if args.input_path else sys.stdin
    output_handle = open(args.output_path, "w", encoding="utf-8", newline="") if args.output_path else sys.stdout
    try:
        reader = csv.DictReader(input_handle)
        first_row = next(iter(reader), None)
        if first_row is None:
            return 0
        fieldnames = list(reader.fieldnames or first_row.keys()) + ["suspicious_score", "is_suspicious"]
        writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
        writer.writeheader()

        batch: list[dict[str, str]] = [first_row]
        for row in reader:
            batch.append(row)
            if len(batch) >= args.batch_size:
                _write_score_batch(writer, batch, scorer, args.threshold)
                batch = []
        if batch:
            _write_score_batch(writer, batch, scorer, args.threshold)
        return 0
    finally:
        if args.input_path:
            input_handle.close()
        if args.output_path:
            output_handle.close()


def _write_score_batch(
    writer: csv.DictWriter,
    batch: list[dict[str, str]],
    scorer: RowScorer,
    threshold: float | None,
) -> None:
    results = scorer.score_batch(batch, threshold_override=threshold)
    for original_row, result in zip(batch, results):
        original_row["suspicious_score"] = f"{result.score:.6f}"
        original_row["is_suspicious"] = "1" if result.is_suspicious else "0"
        writer.writerow(original_row)


def _run_score_json(args: argparse.Namespace) -> int:
    scorer = RowScorer.from_artifact_path(args.model_path)
    input_handle = open(args.input_path, "r", encoding="utf-8") if args.input_path else sys.stdin
    output_handle = open(args.output_path, "w", encoding="utf-8") if args.output_path else sys.stdout
    try:
        payload = json.load(input_handle)
        scored_payload = scorer.score_event_payload(payload, threshold_override=args.threshold)
        json.dump(scored_payload, output_handle, indent=2 if args.pretty else None)
        output_handle.write("\n")
        return 0
    finally:
        if args.input_path:
            input_handle.close()
        if args.output_path:
            output_handle.close()


def _run_score_json_dir(args: argparse.Namespace) -> int:
    input_dir = args.input_dir
    output_dir = args.output_dir
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    input_paths = sorted(path for path in input_dir.glob(args.glob) if path.is_file())
    if not input_paths:
        raise ValueError(f"no input files matched {args.glob!r} under {input_dir}")

    total_events = 0
    suspicious_events = 0
    max_score = 0.0

    workers = max(1, int(getattr(args, "workers", 1) or 1))
    _init_score_json_dir_worker(args.model_path, args.threshold, args.pretty, output_dir, getattr(args, "overwrite", False))
    if workers == 1:
        results = [_score_json_dir_path(path) for path in input_paths]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_score_json_dir_path, input_paths))

    for summary in results:
        total_events += int(summary.get("totalEvents", 0))
        suspicious_events += int(summary.get("suspiciousEvents", 0))
        max_score = max(max_score, float(summary.get("maxScore", 0.0)))

    summary_payload = {
        "filesProcessed": len(input_paths),
        "totalEvents": total_events,
        "suspiciousEvents": suspicious_events,
        "maxScore": max_score,
        "threshold": args.threshold,
    }
    summary_path = args.summary_path or (output_dir / "summary.json")
    with summary_path.open("w", encoding="utf-8") as summary_handle:
        json.dump(summary_payload, summary_handle, indent=2)
        summary_handle.write("\n")

    print(json.dumps(summary_payload))
    return 0


def _init_score_json_dir_worker(
    model_path: Path,
    threshold: float | None,
    pretty: bool,
    output_dir: Path,
    overwrite: bool,
) -> None:
    global _WORKER_SCORER, _WORKER_THRESHOLD, _WORKER_PRETTY, _WORKER_OUTPUT_DIR, _WORKER_OVERWRITE
    _WORKER_SCORER = RowScorer.from_artifact_path(model_path)
    _WORKER_THRESHOLD = threshold
    _WORKER_PRETTY = pretty
    _WORKER_OUTPUT_DIR = output_dir
    _WORKER_OVERWRITE = overwrite


def _score_json_dir_path(input_path: Path) -> dict[str, Any]:
    if _WORKER_SCORER is None or _WORKER_OUTPUT_DIR is None:
        raise RuntimeError("score-json-dir worker is not initialized")

    output_path = _WORKER_OUTPUT_DIR / input_path.name
    if output_path.exists() and not _WORKER_OVERWRITE:
        with output_path.open("r", encoding="utf-8") as output_handle:
            existing = json.load(output_handle)
        return dict(existing.get("summary", {}))

    with input_path.open("r", encoding="utf-8") as input_handle:
        payload = json.load(input_handle)
    scored_payload = _WORKER_SCORER.score_event_payload(payload, threshold_override=_WORKER_THRESHOLD)
    with output_path.open("w", encoding="utf-8") as output_handle:
        json.dump(scored_payload, output_handle, indent=2 if _WORKER_PRETTY else None)
        output_handle.write("\n")
    return dict(scored_payload.get("summary", {}))


def main() -> int:
    args = _build_parser().parse_args()
    if args.command == "score":
        return _run_score(args)
    if args.command == "score-event":
        return _run_score_json(args)
    if args.command == "score-dir":
        return _run_score_json_dir(args)
    raise ValueError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())