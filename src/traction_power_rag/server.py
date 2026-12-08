"""Pure standard-library HTTP JSON server for traction_power_rag."""

from __future__ import annotations

import argparse
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from traction_power_rag.breaker_cite_ledger import StaleLedgerConfigError
from traction_power_rag.rag_coordinator import TractionRagCoordinator
from traction_power_rag.switch_rev_resolver import RevisionCycleError
from traction_power_rag.traction_wal_db import StaleEditionVersionError, TractionStorageError


REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active edition version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/rag/ask", "summary": "Multi-turn SOP retrieval with ACL and grounding"},
    {"method": "POST", "path": "/api/rag/ask-batch", "summary": "Batch re-check of SOP queries on one edition snapshot"},
    {"method": "POST", "path": "/api/rag/acl-prune", "summary": "Pre-scoring voltage qualification ACL pruning"},
    {"method": "POST", "path": "/api/rag/ground", "summary": "Citation grounding and free-energy abstention"},
    {"method": "GET", "path": "/api/editions/state", "summary": "Inspect edition vault state and config_hash"},
    {"method": "POST", "path": "/api/editions/publish", "summary": "Publish SOP revision with optimistic lock"},
    {"method": "POST", "path": "/api/editions/revoke", "summary": "Revoke SOP revision with optimistic lock"},
    {"method": "POST", "path": "/api/eval/rag", "summary": "Offline Recall@k, MRR, and faithfulness eval"},
    {"method": "GET", "path": "/api/ledger/chain", "summary": "Verify and inspect SHA-256 citation ledger"},
)


class TractionHttpHandler(BaseHTTPRequestHandler):
    """Thread-safe JSON handler dispatching traction_power_rag endpoints."""

    coordinator: TractionRagCoordinator
    state_lock: threading.RLock

    def log_message(self, format: str, *args: Any) -> None:
        """Silence default stderr access logs during test execution."""
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return {}
        try:
            length = int(length_header)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 2 * 1024 * 1024:
            raise ValueError("Request payload size out of allowed bounds")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        """Handle GET endpoints."""
        path = urlparse(self.path).path
        try:
            with self.state_lock:
                if path == "/healthz":
                    state = self.coordinator.get_edition_state()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "service": "traction_power_rag",
                            "active_version": state["active_version"],
                            "config_hash": state["config_hash"],
                        },
                    )
                elif path == "/routes":
                    self._send_json(HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)})
                elif path == "/api/editions/state":
                    self._send_json(HTTPStatus.OK, self.coordinator.get_edition_state())
                elif path == "/api/ledger/chain":
                    self._send_json(HTTPStatus.OK, self.coordinator.get_ledger_chain())
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"Unknown route: {path}", "code": "NOT_FOUND"},
                    )
        except Exception as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc), "code": type(exc).__name__},
            )

    def do_POST(self) -> None:
        """Handle POST endpoints with strict HTTP 400 JSON validation."""
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
            with self.state_lock:
                if path == "/api/rag/ask":
                    res = self.coordinator.ask_switching_sop(payload)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/rag/ask-batch":
                    queries = payload.get("queries")
                    if not isinstance(queries, list):
                        raise ValueError("queries must be a list of ask payloads")
                    res = self.coordinator.ask_switching_sop_batch(
                        queries,
                        record_ledger=bool(payload.get("record_ledger", True)),
                    )
                    self._send_json(HTTPStatus.OK, {"results": res})
                elif path == "/api/rag/acl-prune":
                    res = self.coordinator.prune_acl(payload)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/rag/ground":
                    res = self.coordinator.ground_evidence(payload)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/editions/publish":
                    res = self.coordinator.publish_edition(payload)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/editions/revoke":
                    res = self.coordinator.revoke_edition(payload)
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/eval/rag":
                    res = self.coordinator.evaluate_rag(payload)
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": f"Unknown route: {path}", "code": "NOT_FOUND"},
                    )
        except (
            ValueError,
            KeyError,
            TypeError,
            RevisionCycleError,
            StaleEditionVersionError,
            StaleLedgerConfigError,
            TractionStorageError,
        ) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc), "code": type(exc).__name__},
            )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    coordinator: TractionRagCoordinator | None = None,
) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer bound to TractionRagCoordinator."""
    coord = coordinator or TractionRagCoordinator()
    lock = threading.RLock()

    class BoundHandler(TractionHttpHandler):
        coordinator = coord
        state_lock = lock

    return ThreadingHTTPServer((host, port), BoundHandler)


def main() -> int:
    """CLI entrypoint starting the HTTP JSON server."""
    parser = argparse.ArgumentParser(description="Run traction_power_rag HTTP server")
    parser.add_argument("--host", default=os.environ.get("TRACTION_RAG_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("TRACTION_RAG_PORT", "8000")))
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    coord = TractionRagCoordinator(db_path=args.db) if args.db else TractionRagCoordinator()
    srv = create_server(host=args.host, port=args.port, coordinator=coord)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
