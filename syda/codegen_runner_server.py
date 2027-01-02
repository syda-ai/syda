"""A code-gen runner service: runs model-written generators for other syda processes.

    python -m syda.codegen_runner_server --socket /run/syda-codegen/runner.sock
    python -m syda.codegen_runner_server --host 0.0.0.0 --port 8765

Point syda at it with ``SYDA_CODEGEN_RUNNER_URL`` (``unix:///run/syda-codegen/runner.sock``
or ``http://runner:8765``). Run it somewhere generated code can't do harm:
no network access beyond the socket or port, no secrets in its environment,
a read-only filesystem, and ideally a sandboxed runtime (gVisor, a microVM).

Every request runs in a fresh child process with its own limits. The policy
and limits come from this service's environment, never from the request:
``SYDA_CODEGEN_POLICY`` (strict | isolated), ``SYDA_CODEGEN_SANDBOX_TIMEOUT``,
``SYDA_CODEGEN_SANDBOX_MEMORY_MB``, ``SYDA_CODEGEN_ALLOWED_IMPORTS``.
``SYDA_CODEGEN_RUNNER_TOKEN`` makes it require ``Authorization: Bearer <token>``.

API: ``POST /v1/run`` with the JSON request described in ``syda/_codegen_runner.py``
(plus ``"protocol": 1``) returns the reply JSON; ``413`` when the body is
larger than ``SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES`` (default 16 MB);
``GET /healthz`` returns ``ok``.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import socketserver
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ._codegen_runner import policy_from_env
from .codegen_sandbox import PROTOCOL, CodegenRunnerUnavailable, run_request


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


class _Handler(BaseHTTPRequestHandler):
    server_version = "syda-codegen-runner"
    sys_version = ""
    policy = "strict"
    token = ""
    max_bytes = 16 * 1024 * 1024
    slots: threading.Semaphore = threading.Semaphore(2)
    # A client that stops sending mid-request can't hold a thread forever.
    timeout = 60

    def log_message(self, format, *args):  # noqa: A002 - signature from the base class
        sys.stderr.write("[codegen-runner] " + (format % args) + "\n")

    def _reply(self, status: int, payload) -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json" if not isinstance(payload, bytes) else "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        if not self.token:
            return True
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied.encode(), f"Bearer {self.token}".encode())

    def do_GET(self):  # noqa: N802
        if self.path == "/healthz":
            self._reply(200, b"ok")
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/run":
            return self._reply(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._reply(400, {"error": "bad Content-Length"})
        if length < 0:
            return self._reply(400, {"error": "bad Content-Length"})
        if length > self.max_bytes:
            return self._reply(413, {"error": "request too large"})
        body = self.rfile.read(length)
        # Read the body before refusing, so the client sees the 401 rather than a broken pipe.
        if not self._authorized():
            return self._reply(401, {"error": "unauthorized"})
        try:
            request = json.loads(body)
        except ValueError:
            return self._reply(400, {"error": "invalid JSON"})
        if not isinstance(request, dict) or request.get("protocol") != PROTOCOL:
            return self._reply(400, {"error": f"expected protocol {PROTOCOL}"})
        with self.slots:
            try:
                reply = run_request(request, policy=self.policy)
            except CodegenRunnerUnavailable as error:
                return self._reply(500, {"error": str(error)})
        self._reply(200, reply)


if hasattr(socketserver, "UnixStreamServer"):  # not on Windows: use --port there

    class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

        def get_request(self):
            request, _ = super().get_request()
            return request, ("unix", 0)

else:
    _UnixHTTPServer = None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run model-written code-gen generators for syda.")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--socket", help="Unix socket path to listen on")
    where.add_argument("--port", type=int, help="TCP port to listen on")
    parser.add_argument("--host", default="127.0.0.1", help="TCP address (default 127.0.0.1)")
    args = parser.parse_args(argv)

    _Handler.policy = policy_from_env()
    _Handler.token = os.getenv("SYDA_CODEGEN_RUNNER_TOKEN", "").strip()
    _Handler.max_bytes = _int_env("SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES", 16 * 1024 * 1024)
    _Handler.slots = threading.Semaphore(_int_env("SYDA_CODEGEN_RUNNER_CONCURRENCY", 2))

    if args.socket:
        if _UnixHTTPServer is None:
            parser.error("--socket needs Unix sockets; use --port on this system")
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        server = _UnixHTTPServer(args.socket, _Handler)
        os.chmod(args.socket, 0o660)
        where_text = args.socket
    else:
        server = ThreadingHTTPServer((args.host, args.port), _Handler)
        where_text = f"{args.host}:{args.port}"
    print(f"[codegen-runner] listening on {where_text} (policy {_Handler.policy})", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
