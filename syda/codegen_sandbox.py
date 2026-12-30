"""Run model-written code-gen column generators isolated from the syda process.

In code-gen mode the model writes small Python functions that fill columns.
Running them in-process is fine when whoever runs syda also chooses the model
and writes the prompt. When syda runs as a service for other people, whoever
controls the prompt or the model endpoint controls that code, so it has to run
isolated. Enable with ``ModelConfig(codegen_sandbox=True)`` or
``SYDA_CODEGEN_SANDBOX=1``.

Where the code runs
-------------------
* **Local child process** (default): a fresh ``python -I`` with an empty
  environment, an empty temporary directory and resource limits (CPU, memory,
  no file writes, no new processes).
* **A separate runner** when ``SYDA_CODEGEN_RUNNER_URL`` is set
  (``unix:///path/to.sock`` or ``http(s)://host:port``). The runner can live
  in a container with no network and no secrets, under gVisor, in a microVM,
  or on a serverless platform. ``python -m syda.codegen_runner_server`` is a
  ready-made runner. Rows are sent in chunks (``SYDA_CODEGEN_RUNNER_CHUNK_ROWS``,
  ``SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES``), several at a time
  (``SYDA_CODEGEN_RUNNER_CONCURRENCY``); a chunk the runner reports as too large
  (HTTP 413) is split and retried. ``SYDA_CODEGEN_RUNNER_TOKEN`` is sent as a
  bearer token. A runner that is starting up (connection refused, missing
  socket, HTTP 502/503/504, for example a serverless runner waking from idle)
  is retried for up to ``SYDA_CODEGEN_RUNNER_WAIT_SECONDS`` (default 180)
  before the run fails.

Policy (``SYDA_CODEGEN_POLICY``)
--------------------------------
* ``strict`` (default): a static check (functions and allowlisted imports
  only; no private attributes or reflective builtins) plus, inside the child,
  an audit hook that denies file, network, import, subprocess and exec
  operations before generated code runs. Rejected columns fall back to LLM
  generation. ``SYDA_CODEGEN_ALLOWED_IMPORTS`` extends the allowlist.
* ``isolated``: any code and any installed module. Only honoured together with
  ``SYDA_CODEGEN_RUNNER_URL``, and the runner itself must also be configured
  with ``isolated``: it is for runners whose surroundings already provide
  isolation (no network, no secrets, separate kernel or VM).

Values always come back as JSON, never pickled. Tuning:
``SYDA_CODEGEN_SANDBOX_TIMEOUT`` seconds of CPU per run (default 120) and
``SYDA_CODEGEN_SANDBOX_MEMORY_MB`` (default 1024).
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import pandas as pd

from ._codegen_runner import (
    UnsafeGeneratorError,
    decode_value,
    encode_value,
    function_names,
    validate_generator_source,
)

__all__ = [
    "CodegenRunnerUnavailable",
    "SandboxedColumnGenerator",
    "SandboxResult",
    "UnsafeGeneratorError",
    "codegen_policy",
    "run_generators",
    "run_request",
    "sandbox_enabled",
    "validate_generator_source",
]

PROTOCOL = 1
_RUNNER = Path(__file__).with_name("_codegen_runner.py")
_TRUTHY = {"1", "true", "yes", "on"}


class CodegenRunnerUnavailable(RuntimeError):
    """The configured code-gen runner could not be reached or failed as a whole."""


class _TooLarge(Exception):
    pass


class _NotReady(CodegenRunnerUnavailable):
    """The runner isn't answering yet (starting up or waking); worth waiting for."""

    def __init__(self, message: str, retry_after: float = 0.0):
        super().__init__(message)
        self.retry_after = retry_after


def sandbox_enabled(configured: bool = False) -> bool:
    """True when the model config asks for it or ``SYDA_CODEGEN_SANDBOX`` is set."""
    return bool(configured) or os.getenv("SYDA_CODEGEN_SANDBOX", "").strip().lower() in _TRUTHY


def runner_url() -> str:
    return os.getenv("SYDA_CODEGEN_RUNNER_URL", "").strip()


def codegen_policy() -> str:
    """``isolated`` only when both requested and a separate runner is configured."""
    policy = os.getenv("SYDA_CODEGEN_POLICY", "strict").strip().lower() or "strict"
    if policy == "isolated" and runner_url():
        return "isolated"
    if policy not in ("strict", "isolated"):
        raise ValueError(f"SYDA_CODEGEN_POLICY must be strict or isolated, not {policy!r}")
    if policy == "isolated":
        print("[syda] Warning: SYDA_CODEGEN_POLICY=isolated needs SYDA_CODEGEN_RUNNER_URL; using strict")
    return "strict"


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


@dataclass
class SandboxResult:
    values: Dict[str, List[Any]] = field(default_factory=dict)
    errors: Dict[str, str] = field(default_factory=dict)


class SandboxedColumnGenerator:
    """A code-gen column generator whose code only ever runs in the sandbox.

    ``_run_local_generation`` batches consecutive sandboxed columns into one
    run via ``run_generators``. Calling the object directly works for a single
    row but starts a run per call.
    """

    _syda_codegen = True

    def __init__(self, column: str, source: str, function: Optional[str] = None):
        names = validate_generator_source(source) if codegen_policy() == "strict" else function_names(source)
        self.column = column
        self.source = source
        self.function = function if function in names else (
            f"generate_{column}" if f"generate_{column}" in names else names[0]
        )

    def __call__(self, row: pd.Series, col_name: str) -> Any:
        result = run_generators(row.to_frame().T, [self])
        if self.column in result.errors:
            raise RuntimeError(result.errors[self.column])
        return result.values[self.column][0]

    def __repr__(self) -> str:
        return f"SandboxedColumnGenerator(column={self.column!r}, function={self.function!r})"


# ── Running one request in a local child process (also used by runners) ──────

def run_request(request: Dict[str, Any], policy: str = "strict",
                cpu_seconds: Optional[int] = None, memory_mb: Optional[int] = None) -> Dict[str, Any]:
    """Run one runner request in a fresh child process and return its reply.

    Limits and policy come from the caller (the runner's own configuration),
    never from the request. Raises ``CodegenRunnerUnavailable`` when the child
    fails as a whole (crash, CPU or wall-clock limit, unreadable output).
    """
    cpu_seconds = cpu_seconds or _int_env("SYDA_CODEGEN_SANDBOX_TIMEOUT", 120)
    memory_mb = memory_mb or _int_env("SYDA_CODEGEN_SANDBOX_MEMORY_MB", 1024)
    child_request = {
        "generators": request.get("generators", []),
        "index": request.get("index", []),
        "columns": request.get("columns", {}),
        "cpu_seconds": cpu_seconds,
        "memory_mb": memory_mb,
    }
    rows = max(len(child_request["index"]), 1)
    max_output = 1_048_576 + 4096 * rows * max(len(child_request["generators"]), 1)

    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "LC_ALL": "C.UTF-8", "SYDA_CODEGEN_POLICY": policy}
    extra_imports = os.getenv("SYDA_CODEGEN_ALLOWED_IMPORTS")
    if extra_imports:
        env["SYDA_CODEGEN_ALLOWED_IMPORTS"] = extra_imports
    with tempfile.TemporaryDirectory(prefix="syda-codegen-") as workdir:
        env["HOME"] = env["TMPDIR"] = workdir
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(_RUNNER)],
                input=json.dumps(child_request).encode(),
                capture_output=True, cwd=workdir, env=env,
                timeout=cpu_seconds + 15, check=False,
            )
        except subprocess.TimeoutExpired:
            raise CodegenRunnerUnavailable(f"timed out after {cpu_seconds + 15}s") from None
        except OSError as error:
            raise CodegenRunnerUnavailable(f"could not start the sandbox: {error}") from None

    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode(errors="replace").strip().splitlines()[-1:] or [f"exit code {completed.returncode}"]
        raise CodegenRunnerUnavailable(f"sandbox process failed ({detail[0][:300]})")
    if len(completed.stdout) > max_output:
        raise CodegenRunnerUnavailable("sandbox output exceeded the size limit")
    try:
        reply = json.loads(completed.stdout)
    except ValueError as error:
        raise CodegenRunnerUnavailable(f"unreadable sandbox output ({error})") from None
    if not isinstance(reply, dict):
        raise CodegenRunnerUnavailable("unreadable sandbox output")
    return reply


# ── Talking to a separate runner ─────────────────────────────────────────────

class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _post_once(url: str, body: bytes, timeout: float) -> Dict[str, Any]:
    parts = urlsplit(url)
    if parts.scheme == "unix":
        connection: http.client.HTTPConnection = _UnixHTTPConnection(parts.path, timeout)
        path = "/v1/run"
    elif parts.scheme in ("http", "https"):
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        connection = cls(parts.hostname or "localhost", parts.port, timeout=timeout)
        path = (parts.path.rstrip("/") or "") + "/v1/run"
    else:
        raise CodegenRunnerUnavailable(f"unsupported SYDA_CODEGEN_RUNNER_URL scheme {parts.scheme!r}")

    headers = {"Content-Type": "application/json"}
    token = os.getenv("SYDA_CODEGEN_RUNNER_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
    except (ConnectionRefusedError, FileNotFoundError, ConnectionResetError) as error:
        # Nothing listening yet (a runner container or service starting up).
        raise _NotReady(f"code-gen runner unreachable ({error})") from None
    except (OSError, http.client.HTTPException) as error:
        # Timeouts included: the code may have run, so don't send it again.
        raise CodegenRunnerUnavailable(f"code-gen runner unreachable ({error})") from None
    finally:
        connection.close()
    if response.status == 413:
        raise _TooLarge()
    if response.status in (502, 503, 504):
        try:
            retry_after = float(response.getheader("Retry-After") or 0)
        except ValueError:
            retry_after = 0.0
        raise _NotReady(
            f"code-gen runner returned HTTP {response.status}: {payload[:300].decode(errors='replace')}",
            retry_after=retry_after,
        )
    if response.status != 200:
        raise CodegenRunnerUnavailable(f"code-gen runner returned HTTP {response.status}: {payload[:300].decode(errors='replace')}")
    try:
        reply = json.loads(payload)
    except ValueError:
        raise CodegenRunnerUnavailable("code-gen runner returned unreadable JSON") from None
    if not isinstance(reply, dict):
        raise CodegenRunnerUnavailable("code-gen runner returned unreadable JSON")
    return reply


def _runner_wait_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("SYDA_CODEGEN_RUNNER_WAIT_SECONDS", "180")))
    except ValueError:
        return 180.0


def _post_to_runner(url: str, request: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    """POST one chunk, waiting (up to SYDA_CODEGEN_RUNNER_WAIT_SECONDS) while the
    runner is starting up. A runner error that isn't about readiness (HTTP 502
    from a crashed run, say) is tried at most three times."""
    body = json.dumps({"protocol": PROTOCOL, **request}).encode()
    wait = _runner_wait_seconds()
    deadline = time.monotonic() + wait
    delay, errors_502, announced = 1.0, 0, False
    while True:
        try:
            return _post_once(url, body, timeout)
        except _NotReady as error:
            errors_502 += "HTTP 502" in str(error)
            left = deadline - time.monotonic()
            if left <= 0 or errors_502 >= 3:
                waited = f" after waiting {wait:.0f}s" if wait else ""
                raise CodegenRunnerUnavailable(f"{error}{waited}") from None
            if not announced:
                print(f"[syda] Code-gen runner not ready ({error}); waiting up to {wait:.0f}s for it")
                announced = True
            time.sleep(min(left, max(delay, error.retry_after)))
            delay = min(delay * 2, 10.0)


def _remote_run(request: Dict[str, Any], rows: int, url: str, timeout: float) -> List[Dict[str, Any]]:
    """Send one chunk; on 413 split it in half and retry. Returns replies in row order."""
    try:
        return [_post_to_runner(url, request, timeout)]
    except _TooLarge:
        if rows <= 1:
            raise CodegenRunnerUnavailable("a single row is larger than the code-gen runner accepts") from None
    half = rows // 2
    left = {**request, "index": request["index"][:half], "columns": {c: v[:half] for c, v in request["columns"].items()}}
    right = {**request, "index": request["index"][half:], "columns": {c: v[half:] for c, v in request["columns"].items()}}
    return _remote_run(left, half, url, timeout) + _remote_run(right, rows - half, url, timeout)


# ── Public entry point ────────────────────────────────────────────────────────

def run_generators(
    frame: pd.DataFrame,
    generators: List[SandboxedColumnGenerator],
    timeout: Optional[int] = None,
    memory_mb: Optional[int] = None,
) -> SandboxResult:
    """Run generators in order over ``frame`` (each sees the columns filled
    before it) and return the values per column.

    A generator that fails returns an error for its column only. Raises
    ``CodegenRunnerUnavailable`` if a configured runner can't be used at all,
    so a broken runner fails the job instead of silently producing empty columns.
    """
    if not generators:
        return SandboxResult()
    specs = [{"column": g.column, "source": g.source, "function": g.function} for g in generators]
    index = [encode_value(i) for i in frame.index]
    columns = {str(c): [encode_value(v) for v in frame[c].tolist()] for c in frame.columns}
    url = runner_url()

    if not url:
        try:
            replies = [run_request({"generators": specs, "index": index, "columns": columns},
                                   policy="strict", cpu_seconds=timeout, memory_mb=memory_mb)]
        except CodegenRunnerUnavailable as error:
            return SandboxResult(errors={g.column: str(error) for g in generators})
    else:
        rows = len(frame)
        sample = min(rows, 200)
        sample_bytes = len(json.dumps({c: v[:sample] for c, v in columns.items()})) if sample else 0
        per_row = sample_bytes / max(sample, 1) + 64 * len(generators) + 16
        max_bytes = _int_env("SYDA_CODEGEN_RUNNER_MAX_REQUEST_BYTES", 4_000_000)
        chunk_rows = max(1, min(_int_env("SYDA_CODEGEN_RUNNER_CHUNK_ROWS", 20_000), int(max_bytes // per_row)))
        bounds = [(start, min(start + chunk_rows, rows)) for start in range(0, max(rows, 1), chunk_rows)]
        request_timeout = (timeout or _int_env("SYDA_CODEGEN_SANDBOX_TIMEOUT", 120)) + 60

        def send(bound):
            start, end = bound
            request = {"generators": specs, "index": index[start:end],
                       "columns": {c: v[start:end] for c, v in columns.items()}}
            return _remote_run(request, end - start, url, request_timeout)

        workers = min(_int_env("SYDA_CODEGEN_RUNNER_CONCURRENCY", 4), len(bounds))
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
            replies = [reply for chunk_replies in pool.map(send, bounds) for reply in chunk_replies]

    return _merge(replies, generators, len(frame))


def _merge(replies: List[Dict[str, Any]], generators: List[SandboxedColumnGenerator], rows: int) -> SandboxResult:
    result = SandboxResult()
    for g in generators:
        collected: List[Any] = []
        for reply in replies:
            error = (reply.get("errors") or {}).get(g.column)
            raw = (reply.get("values") or {}).get(g.column)
            if error is not None:
                result.errors[g.column] = str(error)[:500]
                break
            if not isinstance(raw, list):
                result.errors[g.column] = "no values returned"
                break
            collected.extend(raw)
        else:
            if len(collected) != rows:
                result.errors[g.column] = "wrong number of values returned"
                continue
            try:
                result.values[g.column] = [decode_value(v) for v in collected]
            except (ValueError, TypeError, AttributeError) as error:
                result.errors[g.column] = f"unreadable value ({error})"
    return result
