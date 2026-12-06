"""Run model-written code-gen column generators in an isolated child process.

In code-gen mode the model writes small Python functions that fill columns.
Running them in-process is fine when whoever runs syda also chooses the model
and writes the prompt. When syda runs as a service for other people, whoever
controls the prompt or the model endpoint controls that code, so it has to run
isolated. Enable with ``ModelConfig(codegen_sandbox=True)`` or
``SYDA_CODEGEN_SANDBOX=1``.

Independent layers:

1. A static check (in the parent, and again in the child): the source may only
   define functions, import from a short allowlist, and may not touch private
   or dunder attributes or reflective builtins.
2. A fresh interpreter (``python -I``) with an empty environment, an empty
   temporary working directory, and resource limits: CPU time, memory, no file
   writes, no new processes.
3. Inside the child, an audit hook installed before any generator runs denies
   every audited operation: opening files, sockets, subprocesses, new
   imports, ctypes, exec and compile.
4. A wall-clock timeout, and the parent reads back bounded JSON only.

Python-level checks are not a complete sandbox on their own. Operators who
need stronger isolation can also run the worker under an OS-level sandbox
(gVisor, Kata Containers, nsjail, a restrictive seccomp profile).

Tuning (environment variables): ``SYDA_CODEGEN_SANDBOX_TIMEOUT`` seconds per
batch of columns (default 120), ``SYDA_CODEGEN_SANDBOX_MEMORY_MB`` (default 1024).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ._codegen_runner import UnsafeGeneratorError, decode_value, encode_value, validate_generator_source

__all__ = [
    "SandboxedColumnGenerator",
    "SandboxResult",
    "UnsafeGeneratorError",
    "run_generators",
    "sandbox_enabled",
    "validate_generator_source",
]

_RUNNER = Path(__file__).with_name("_codegen_runner.py")
_TRUTHY = {"1", "true", "yes", "on"}


def sandbox_enabled(configured: bool = False) -> bool:
    """True when the model config asks for it or ``SYDA_CODEGEN_SANDBOX`` is set."""
    return bool(configured) or os.getenv("SYDA_CODEGEN_SANDBOX", "").strip().lower() in _TRUTHY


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
    child process via ``run_generators``. Calling the object directly works
    for a single row but starts a process per call.
    """

    _syda_codegen = True

    def __init__(self, column: str, source: str, function: Optional[str] = None):
        names = validate_generator_source(source)
        self.column = column
        self.source = source
        self.function = function if function in names else (
            f"generate_{column}" if f"generate_{column}" in names else names[0]
        )

    def __call__(self, row: pd.Series, col_name: str) -> Any:
        frame = row.to_frame().T
        result = run_generators(frame, [self])
        if self.column in result.errors:
            raise RuntimeError(result.errors[self.column])
        return result.values[self.column][0]

    def __repr__(self) -> str:
        return f"SandboxedColumnGenerator(column={self.column!r}, function={self.function!r})"


def run_generators(
    frame: pd.DataFrame,
    generators: List[SandboxedColumnGenerator],
    timeout: Optional[int] = None,
    memory_mb: Optional[int] = None,
) -> SandboxResult:
    """Run generators in order over ``frame`` (each sees the columns filled
    before it) in one child process and return the values per column."""
    if not generators:
        return SandboxResult()
    timeout = timeout or _int_env("SYDA_CODEGEN_SANDBOX_TIMEOUT", 120)
    memory_mb = memory_mb or _int_env("SYDA_CODEGEN_SANDBOX_MEMORY_MB", 1024)

    index = [encode_value(i) for i in frame.index]
    request = {
        "generators": [{"column": g.column, "source": g.source, "function": g.function} for g in generators],
        "index": index,
        "columns": {str(c): [encode_value(v) for v in frame[c].tolist()] for c in frame.columns},
        "cpu_seconds": timeout,
        "memory_mb": memory_mb,
    }
    # Generous ceiling on the reply: about 4 KB per generated cell.
    max_output = 1_048_576 + 4096 * max(len(frame), 1) * len(generators)

    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LC_ALL": "C.UTF-8"}
    with tempfile.TemporaryDirectory(prefix="syda-codegen-") as workdir:
        env["HOME"] = workdir
        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(_RUNNER)],
                input=json.dumps(request).encode(),
                capture_output=True,
                cwd=workdir,
                env=env,
                timeout=timeout + 15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _failed(generators, f"timed out after {timeout + 15}s")
        except OSError as error:
            return _failed(generators, f"could not start the sandbox: {error}")

    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode(errors="replace").strip().splitlines()[-1:] or [f"exit code {completed.returncode}"]
        return _failed(generators, f"sandbox process failed ({detail[0][:300]})")
    if len(completed.stdout) > max_output:
        return _failed(generators, "sandbox output exceeded the size limit")
    try:
        reply = json.loads(completed.stdout)
        result = SandboxResult(errors={str(k): str(v)[:500] for k, v in dict(reply.get("errors", {})).items()})
        for g in generators:
            raw = reply.get("values", {}).get(g.column)
            if raw is None:
                result.errors.setdefault(g.column, "no values returned")
            elif not isinstance(raw, list) or len(raw) != len(frame):
                result.errors[g.column] = "wrong number of values returned"
            else:
                result.values[g.column] = [decode_value(v) for v in raw]
        return result
    except (ValueError, TypeError, AttributeError) as error:
        return _failed(generators, f"unreadable sandbox output ({error})")


def _failed(generators: List[SandboxedColumnGenerator], message: str) -> SandboxResult:
    return SandboxResult(errors={g.column: message for g in generators})
