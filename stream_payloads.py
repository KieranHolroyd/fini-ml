#!/usr/bin/env python3
"""Stream all JSON event payloads from a directory to the scoring server.

Usage:
    python stream_payloads.py [--input-dir DIR] [--server URL]
                              [--workers N] [--output-dir DIR]
                              [--summary-path PATH]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger(__name__)


def _post_payload(server_url: str, path: Path, output_dir: Path | None) -> dict:
    with path.open("rb") as fh:
        body = fh.read()

    req = Request(
        f"{server_url}/score-json",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read())
    elapsed_ms = (time.perf_counter() - t0) * 1000

    summary = result.get("summary", {})
    LOGGER.info(
        "%-60s  events=%-5s suspicious=%-4s max_score=%.4f  %.0fms",
        path.name,
        summary.get("totalEvents", "?"),
        summary.get("suspiciousEvents", "?"),
        float(summary.get("maxScore", 0.0)),
        elapsed_ms,
    )

    if output_dir is not None:
        out = output_dir / path.name
        with out.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")

    return summary


def _wait_for_server(server_url: str, retries: int = 20, delay: float = 0.5) -> None:
    for attempt in range(retries):
        try:
            with urlopen(f"{server_url}/health", timeout=3) as resp:
                health = json.loads(resp.read())
            LOGGER.info("server ready: %s", health)
            return
        except (URLError, OSError):
            if attempt < retries - 1:
                time.sleep(delay)
    raise RuntimeError(f"scoring server at {server_url} did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser(description="Stream JSON payloads to the scoring server.")
    parser.add_argument("--input-dir", type=Path, default=Path("positive-events-payload"))
    parser.add_argument("--server", default="http://127.0.0.1:8731")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write scored JSON files (optional)")
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--glob", default="*.json")
    args = parser.parse_args()

    if not args.input_dir.exists():
        LOGGER.error("input directory does not exist: %s", args.input_dir)
        return 1

    paths = sorted(p for p in args.input_dir.glob(args.glob) if p.is_file())
    if not paths:
        LOGGER.error("no files matched %r under %s", args.glob, args.input_dir)
        return 1

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("waiting for scoring server at %s ...", args.server)
    _wait_for_server(args.server)

    LOGGER.info("streaming %d payloads with %d workers", len(paths), args.workers)
    t_start = time.perf_counter()

    total_events = 0
    total_suspicious = 0
    max_score = 0.0
    errors = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_post_payload, args.server, p, args.output_dir): p
            for p in paths
        }
        for fut in as_completed(futures):
            path = futures[fut]
            try:
                summary = fut.result()
                total_events += int(summary.get("totalEvents", 0))
                total_suspicious += int(summary.get("suspiciousEvents", 0))
                max_score = max(max_score, float(summary.get("maxScore", 0.0)))
            except Exception as exc:
                LOGGER.error("failed to score %s: %s", path.name, exc)
                errors += 1

    elapsed = time.perf_counter() - t_start
    overall = {
        "filesProcessed": len(paths),
        "errors": errors,
        "totalEvents": total_events,
        "suspiciousEvents": total_suspicious,
        "maxScore": max_score,
        "elapsedSeconds": round(elapsed, 2),
        "eventsPerSecond": round(total_events / elapsed, 1) if elapsed > 0 else 0,
    }

    LOGGER.info(
        "done — files=%d events=%d suspicious=%d max_score=%.4f elapsed=%.1fs (%.0f ev/s)",
        len(paths), total_events, total_suspicious, max_score,
        elapsed, overall["eventsPerSecond"],
    )

    summary_path = args.summary_path or (args.output_dir / "summary.json" if args.output_dir else None)
    if summary_path is not None:
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(overall, fh, indent=2)
            fh.write("\n")
        LOGGER.info("summary written to %s", summary_path)
    else:
        print(json.dumps(overall, indent=2))

    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
