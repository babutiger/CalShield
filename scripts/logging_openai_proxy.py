#!/usr/bin/env python3
"""Transparent JSON-logging proxy for a local OpenAI-compatible server."""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProxyState:
    def __init__(self, upstream: str, log_path: Path):
        self.upstream = upstream.rstrip("/")
        self.log_path = log_path
        self.lock = threading.Lock()
        self.next_id = 0

    def request_id(self) -> int:
        with self.lock:
            request_id = self.next_id
            self.next_id += 1
        return request_id

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


class LoggingProxyHandler(BaseHTTPRequestHandler):
    server_version = "CalShieldLoggingProxy/1.0"

    @property
    def state(self) -> ProxyState:
        return self.server.proxy_state  # type: ignore[attr-defined]

    def log_message(self, format_string: str, *args) -> None:
        return

    def do_GET(self) -> None:
        self._forward()

    def do_POST(self) -> None:
        self._forward()

    def _forward(self) -> None:
        request_id = self.state.request_id()
        length = int(self.headers.get("Content-Length", "0"))
        request_body = self.rfile.read(length) if length else b""
        request_json = None
        if request_body:
            try:
                request_json = json.loads(request_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                request_json = None
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {
                "authorization",
                "connection",
                "content-length",
                "host",
            }
        }
        headers["Content-Type"] = self.headers.get(
            "Content-Type", "application/json"
        )
        upstream_request = urllib.request.Request(
            self.state.upstream + self.path,
            data=request_body if self.command == "POST" else None,
            headers=headers,
            method=self.command,
        )
        started_at = utc_now()
        start = time.perf_counter()
        status = 502
        response_headers = {}
        response_body = b""
        error_text = None
        try:
            with urllib.request.urlopen(
                upstream_request, timeout=600
            ) as response:
                status = response.status
                response_headers = dict(response.headers.items())
                response_body = response.read()
        except urllib.error.HTTPError as error:
            status = error.code
            response_headers = dict(error.headers.items())
            response_body = error.read()
            error_text = repr(error)
        except Exception as error:  # pragma: no cover - network failure path
            error_text = repr(error)
            response_body = json.dumps(
                {"error": {"message": error_text}}
            ).encode("utf-8")
        duration = time.perf_counter() - start
        response_json = None
        if response_body:
            try:
                response_json = json.loads(response_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                response_json = None

        self.send_response(status)
        content_type = response_headers.get(
            "Content-Type", "application/json"
        )
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

        self.state.append(
            {
                "proxy_request_id": request_id,
                "started_at_utc": started_at,
                "duration_seconds": duration,
                "method": self.command,
                "path": self.path,
                "request_headers": headers,
                "request_json": request_json,
                "request_body_utf8": (
                    None
                    if request_json is not None
                    else request_body.decode("utf-8", errors="replace")
                ),
                "response_status": status,
                "response_json": response_json,
                "response_body_utf8": (
                    None
                    if response_json is not None
                    else response_body.decode("utf-8", errors="replace")
                ),
                "error": error_text,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=8001)
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if args.log.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.log} exists; pass --overwrite for a fresh run"
        )
    if args.log.exists():
        args.log.unlink()
    state = ProxyState(args.upstream, args.log)
    server = ThreadingHTTPServer(
        (args.listen_host, args.listen_port), LoggingProxyHandler
    )
    server.proxy_state = state  # type: ignore[attr-defined]
    print(
        json.dumps(
            {
                "status": "READY",
                "listen": f"{args.listen_host}:{args.listen_port}",
                "upstream": args.upstream,
                "log": str(args.log),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
