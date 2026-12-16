"""Child-process side of the code-gen sandbox (see ``syda/codegen_sandbox.py``).

Run as a script, never imported by the child as part of the ``syda`` package:
importing ``syda`` would pull in the whole library. This file uses only the
standard library and pandas.

The parent imports this module only for ``validate_generator_source`` and the
JSON value encoding shared by both sides.

Protocol: one JSON request on stdin, one JSON response on stdout.
  request  {"generators": [{"column", "source", "function"}], "index": [...],
            "columns": {name: [encoded values]}, "cpu_seconds": int, "memory_mb": int}
  response {"values": {column: [encoded values]}, "errors": {column: message}}

The policy comes from the environment the parent gives this process, never
from the request:
  SYDA_CODEGEN_POLICY=strict    (default) static check + audit-hook lock-down
  SYDA_CODEGEN_POLICY=isolated  neither; only for runners whose surroundings
                                already provide isolation (no network, no
                                secrets, a separate kernel or VM)
  SYDA_CODEGEN_ALLOWED_IMPORTS  extra comma-separated modules for strict mode
"""
from __future__ import annotations

import ast
import datetime as _dt
import decimal as _decimal
import json
import math as _math
import os
import sys
import uuid as _uuid

# Modules generated code may import in strict mode. Each is imported before
# lock-down, so the import inside a generator is a cache lookup and needs no
# file access. Optional ones count only when installed.
ALLOWED_IMPORTS = frozenset({
    "calendar", "collections", "datetime", "decimal", "hashlib", "itertools",
    "json", "math", "random", "re", "statistics", "string", "time", "uuid",
})
OPTIONAL_IMPORTS = ("faker", "numpy")
POLICIES = ("strict", "isolated")


def _installed(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def allowed_imports() -> frozenset:
    """The strict-mode allowlist: built-ins, installed optional modules, and
    anything listed in ``SYDA_CODEGEN_ALLOWED_IMPORTS``."""
    extra = {m.strip() for m in os.getenv("SYDA_CODEGEN_ALLOWED_IMPORTS", "").split(",") if m.strip()}
    return ALLOWED_IMPORTS | {m for m in (*OPTIONAL_IMPORTS, *extra) if _installed(m)}


def policy_from_env() -> str:
    policy = os.getenv("SYDA_CODEGEN_POLICY", "strict").strip().lower() or "strict"
    if policy not in POLICIES:
        raise ValueError(f"SYDA_CODEGEN_POLICY must be one of {', '.join(POLICIES)}, not {policy!r}")
    return policy


def function_names(source: str) -> list[str]:
    """Names of the module-level functions in ``source`` (syntax check only)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise UnsafeGeneratorError(f"syntax error: {error.msg}") from None
    names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if not names:
        raise UnsafeGeneratorError("no function defined")
    return names

# Builtins that give reflective access (attribute lookup by string, frames,
# scopes) or reach outside the process.
BLOCKED_NAMES = frozenset({
    "__import__", "breakpoint", "compile", "copyright", "credits", "delattr",
    "dir", "eval", "exec", "exit", "getattr", "globals", "hasattr", "help",
    "input", "license", "locals", "memoryview", "open", "quit", "setattr", "vars",
})

# str.format / format_map can read attributes from a string at run time
# ("{0.__class__}"), which a static check cannot see.
BLOCKED_ATTRIBUTES = frozenset({"format", "format_map"})

_SAFE_STATIC = (ast.Constant, ast.Name, ast.Attribute, ast.Subscript, ast.Tuple,
                ast.List, ast.BinOp, ast.UnaryOp, ast.Load)


class UnsafeGeneratorError(ValueError):
    """Generated source does something a column generator has no reason to do."""


def validate_generator_source(source: str, allowed: frozenset | None = None) -> list[str]:
    """Check model-written generator source; return the names of the functions it defines.

    Allowed at module level: function definitions (no decorators, constant
    defaults), docstrings and imports from ``ALLOWED_IMPORTS``. Anywhere: no
    private or dunder attributes, no reflective builtins, no classes,
    ``global``/``nonlocal`` or async code.
    """
    allowed = allowed_imports() if allowed is None else allowed
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise UnsafeGeneratorError(f"syntax error: {error.msg}") from None

    functions: list[str] = []
    for statement in tree.body:
        if isinstance(statement, ast.FunctionDef):
            if statement.decorator_list:
                raise UnsafeGeneratorError("decorators are not allowed")
            arguments = statement.args
            static_parts = [*arguments.defaults, *(d for d in arguments.kw_defaults if d is not None)]
            static_parts += [a.annotation for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs) if a.annotation]
            if statement.returns is not None:
                static_parts.append(statement.returns)
            for part in static_parts:
                if not all(isinstance(node, _SAFE_STATIC) or isinstance(node, (ast.operator, ast.unaryop)) for node in ast.walk(part)):
                    raise UnsafeGeneratorError("defaults and annotations must be constants")
            functions.append(statement.name)
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            pass  # checked by the walk below
        elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            pass  # docstring or comment string
        else:
            raise UnsafeGeneratorError(f"only function definitions and imports are allowed at module level (line {statement.lineno})")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    raise UnsafeGeneratorError(f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module or node.module.split(".")[0] not in allowed:
                raise UnsafeGeneratorError(f"import from '{node.module or '.'}' is not allowed")
            if any(alias.name == "*" or alias.name.startswith("_") for alias in node.names):
                raise UnsafeGeneratorError("star or private imports are not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BLOCKED_ATTRIBUTES:
                raise UnsafeGeneratorError(f"attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or node.id.startswith("__"):
                raise UnsafeGeneratorError(f"name '{node.id}' is not allowed")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            raise UnsafeGeneratorError(f"{type(node).__name__} is not allowed")
    if not functions:
        raise UnsafeGeneratorError("no function defined")
    return functions


# ── Value encoding (JSON only: nothing from the child is ever unpickled) ──────

def encode_value(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if _math.isfinite(value) else {"$t": "float", "v": repr(value)}
    if isinstance(value, _dt.datetime):
        return {"$t": "datetime", "v": value.isoformat()}
    if isinstance(value, _dt.date):
        return {"$t": "date", "v": value.isoformat()}
    if isinstance(value, _dt.time):
        return {"$t": "time", "v": value.isoformat()}
    if isinstance(value, _dt.timedelta):
        return {"$t": "timedelta", "v": value.total_seconds()}
    if isinstance(value, _decimal.Decimal):
        return {"$t": "decimal", "v": str(value)}
    if isinstance(value, _uuid.UUID):
        return {"$t": "uuid", "v": str(value)}
    item = getattr(type(value), "item", None)  # numpy / pandas scalars
    if item is not None and type(value).__module__.split(".")[0] in ("numpy", "pandas"):
        try:
            return encode_value(value.item())
        except Exception:
            pass
    if type(value).__name__ == "Timestamp":
        return {"$t": "datetime", "v": value.isoformat()}
    if type(value).__name__ in ("NaTType", "NAType"):
        return None
    return str(value)


def decode_value(value):
    if not isinstance(value, dict):
        return value
    kind, raw = value.get("$t"), value.get("v")
    if kind == "datetime":
        return _dt.datetime.fromisoformat(raw)
    if kind == "date":
        return _dt.date.fromisoformat(raw)
    if kind == "time":
        return _dt.time.fromisoformat(raw)
    if kind == "timedelta":
        return _dt.timedelta(seconds=raw)
    if kind == "decimal":
        return _decimal.Decimal(raw)
    if kind == "uuid":
        return _uuid.UUID(raw)
    if kind == "float":
        return float(raw)
    return str(value)


# ── Child process ─────────────────────────────────────────────────────────────

def _deny(event, _args):
    raise PermissionError(f"blocked in the code-gen sandbox: {event}")


def lock_down() -> None:
    """Deny every audited operation from now on: files, sockets, processes,
    new imports, ctypes, exec/compile. Audit hooks cannot be removed."""
    sys.addaudithook(_deny)


def _apply_limits(cpu_seconds: int, memory_mb: int) -> None:
    try:
        import resource
    except ImportError:  # not POSIX
        return

    def limit(name, soft, hard=None):
        kind = getattr(resource, name, None)
        if kind is None:
            return
        try:
            resource.setrlimit(kind, (soft, soft if hard is None else hard))
        except (ValueError, OSError):
            pass  # not supported on this platform (e.g. RLIMIT_AS on macOS)

    limit("RLIMIT_CPU", cpu_seconds, cpu_seconds + 1)
    limit("RLIMIT_FSIZE", 0)   # no file writes (pipes are unaffected)
    limit("RLIMIT_NPROC", 0)   # no new processes (ignored for root)
    limit("RLIMIT_CORE", 0)
    limit("RLIMIT_NOFILE", 16)
    try:  # cap address space at what is mapped now plus the budget
        with open("/proc/self/statm") as statm:
            mapped = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        limit("RLIMIT_AS", mapped + memory_mb * 1024 * 1024)
    except (OSError, ValueError):
        pass


def _preload(modules) -> None:
    """Import allowed modules (and warm up Faker's default locale) before lock-down."""
    import importlib
    for name in sorted(modules):
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 - an unusable optional module just stays unavailable
            continue
        if name == "faker":
            try:
                module.Faker().name()
            except Exception:  # noqa: BLE001
                pass


def _main() -> None:
    import pandas as pd

    policy = policy_from_env()
    strict = policy == "strict"
    allowed = allowed_imports()
    if strict:
        _preload(allowed)

    request = json.loads(sys.stdin.buffer.read())
    _apply_limits(int(request.get("cpu_seconds", 60)), int(request.get("memory_mb", 1024)))

    index = request["index"]
    frame = pd.DataFrame({name: [decode_value(v) for v in values] for name, values in request["columns"].items()}, index=index)
    if frame.empty and len(frame.columns) == 0:
        frame = pd.DataFrame(index=index)
    frame.apply(lambda row: None, axis=1)  # load pandas' lazy imports before lock-down

    # Define every function before lock-down. Validation guarantees module-level
    # code only defines functions and imports allowed (already loaded) modules.
    functions, errors = {}, {}
    for spec in request["generators"]:
        column = spec["column"]
        try:
            names = validate_generator_source(spec["source"], allowed) if strict else function_names(spec["source"])
            namespace: dict = {}
            exec(compile(spec["source"], f"<generator {column}>", "exec"), namespace)  # noqa: S102
            name = spec.get("function") if spec.get("function") in names else (f"generate_{column}" if f"generate_{column}" in names else names[0])
            functions[column] = namespace[name]
        except Exception as error:  # noqa: BLE001
            errors[column] = f"{type(error).__name__}: {error}"

    if strict:
        lock_down()

    values = {}
    for spec in request["generators"]:
        column = spec["column"]
        if column not in functions:
            continue
        try:
            series = frame.apply(lambda row, fn=functions[column], col=column: fn(row, col), axis=1)
            column_values = list(series) if len(frame) else []
            frame[column] = column_values
            values[column] = [encode_value(v) for v in column_values]
        except Exception as error:  # noqa: BLE001
            errors[column] = f"{type(error).__name__}: {error}"

    sys.stdout.write(json.dumps({"values": values, "errors": errors}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    # Python 3.10 puts the script's directory (the syda package) first on
    # sys.path even with -I; drop it so nothing there shadows a stdlib module.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _here]
    _main()
