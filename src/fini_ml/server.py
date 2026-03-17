"""Lightweight HTTP scoring server for real-time per-event inference.

Endpoints
---------
POST /score-json
    Body: JSON event payload (same shape as the ``score-json`` CLI).
    Returns: scored payload JSON with per-event ``score`` and ``isSuspicious``.

POST /score-json-batch
    Body: JSON array of event payloads.
    Returns: JSON array of scored payloads.

GET /health
    Returns: ``{"status": "ok", "model_backend": "...", "threshold": ...}``
"""
from __future__ import annotations

import json
import logging
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any

from .scorer import RowScorer

LOGGER = logging.getLogger(__name__)


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle each request in its own thread."""
    daemon_threads = True


class _ScoringHandler(BaseHTTPRequestHandler):
    scorer: RowScorer  # set on the class before the server starts
    threshold: float | None = None
    log_requests: bool = True

    # ------------------------------------------------------------------ routing

    def do_GET(self) -> None:
        if self.path == "/health":
            self._respond_json(200, {
                "status": "ok",
                "model_backend": self.scorer.metadata.get("model_backend", self.scorer._model_backend),
                "threshold": self.scorer._threshold,
                "feature_schema_version": self.scorer.metadata.get("feature_schema_version"),
            })
        else:
            self._respond_json(404, {"error": f"not found: {self.path}"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            self._respond_json(400, {"error": f"invalid JSON: {exc}"})
            return

        t0 = time.perf_counter()
        try:
            if self.path == "/score-json":
                result = self.scorer.score_event_payload(payload, threshold_override=self.threshold)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                LOGGER.info(
                    "scored payload server_id=%s events=%s suspicious=%s elapsed_ms=%.1f",
                    payload.get("serverId", "?"),
                    result.get("summary", {}).get("totalEvents", "?"),
                    result.get("summary", {}).get("suspiciousEvents", "?"),
                    elapsed_ms,
                )
                self._respond_json(200, result)

            elif self.path == "/score-json-batch":
                if not isinstance(payload, list):
                    self._respond_json(400, {"error": "body must be a JSON array of payloads"})
                    return
                results = [
                    self.scorer.score_event_payload(p, threshold_override=self.threshold)
                    for p in payload
                ]
                elapsed_ms = (time.perf_counter() - t0) * 1000
                LOGGER.info(
                    "scored batch count=%d elapsed_ms=%.1f",
                    len(results), elapsed_ms,
                )
                self._respond_json(200, results)

            else:
                self._respond_json(404, {"error": f"not found: {self.path}"})

        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("error scoring payload: %s", exc)
            self._respond_json(500, {"error": str(exc)})

    # ------------------------------------------------------------------ helpers

    def _respond_json(self, status: int, body: Any) -> None:
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, fmt: str, *args: Any) -> None:  # override stdlib noise
        if self.log_requests:
            LOGGER.debug("HTTP %s", fmt % args)


def serve(
    model_path: Path,
    host: str = "127.0.0.1",
    port: int = 8731,
    threshold: float | None = None,
    log_requests: bool = False,
) -> None:
    """Load the model and start the HTTP server (blocks until interrupted)."""
    LOGGER.info("loading model from %s", model_path)
    scorer = RowScorer.from_artifact_path(model_path)
    LOGGER.info(
        "model loaded backend=%s threshold=%.4f",
        scorer._model_backend,
        scorer._threshold,
    )

    _ScoringHandler.scorer = scorer
    _ScoringHandler.threshold = threshold
    _ScoringHandler.log_requests = log_requests

    server = _ThreadingHTTPServer((host, port), _ScoringHandler)
    LOGGER.info("scoring server listening on http://%s:%d", host, port)
    LOGGER.info("  POST /score-json        — single payload")
    LOGGER.info("  POST /score-json-batch  — array of payloads")
    LOGGER.info("  GET  /health            — readiness check")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("server stopped")
    finally:
        server.server_close()
