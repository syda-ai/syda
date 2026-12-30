"""The code-gen sandbox: model-written generators run isolated when enabled."""
import datetime as dt
import decimal
import json
import subprocess
import sys
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from syda import _codegen_runner as runner
from syda.codegen_sandbox import (
    SandboxedColumnGenerator,
    UnsafeGeneratorError,
    run_generators,
    sandbox_enabled,
    validate_generator_source,
)


def frame(n=5, columns=("id", "email")):
    df = pd.DataFrame(index=range(n))
    for c in columns:
        df[c] = None
    return df


# ── Static check ──────────────────────────────────────────────────────────────

GOOD = [
    "def generate_id(row, col_name):\n    return row.name + 1\n",
    "import random\nfrom datetime import datetime, timedelta\n"
    "def generate_x(row, col_name):\n    return datetime(2024, 1, 1) + timedelta(days=random.randint(0, 9))\n",
    '"""doc"""\ndef _pick(options):\n    import random\n    return random.choice(options)\n'
    "def generate_status(row, col_name) -> str:\n    return _pick(['a', 'b'])\n",
    "def generate_code(row, col_name, width=6):\n    return f\"C{row.name:0{width}d}\"\n",
]

BAD = {
    "import os\ndef generate_x(row, col_name):\n    return 1\n": "import of 'os'",
    "def generate_x(row, col_name):\n    import subprocess\n    return 1\n": "import of 'subprocess'",
    "def generate_x(row, col_name):\n    return open('/etc/passwd').read()\n": "name 'open'",
    "def generate_x(row, col_name):\n    return ().__class__.__bases__\n": "attribute '__",
    "def generate_x(row, col_name):\n    return getattr(row, 'x')\n": "name 'getattr'",
    "def generate_x(row, col_name):\n    return eval('1')\n": "name 'eval'",
    "def generate_x(row, col_name):\n    return '{0.__class__}'.format(row)\n": "attribute 'format'",
    "def generate_x(row, col_name):\n    return __builtins__\n": "name '__builtins__'",
    "print('hi')\ndef generate_x(row, col_name):\n    return 1\n": "module level",
    "@staticmethod\ndef generate_x(row, col_name):\n    return 1\n": "decorators",
    "def generate_x(row, col_name, d=print('x')):\n    return 1\n": "constants",
    "class A:\n    pass\n": "module level",
    "from . import generate\ndef generate_x(row, col_name):\n    return 1\n": "import from",
    "from random import *\ndef generate_x(row, col_name):\n    return 1\n": "star",
    "def generate_x(row, col_name):\n    global y\n    return 1\n": "Global",
    "x = 1\n": "module level",
    "def generate_x(:\n": "syntax error",
}


@pytest.mark.parametrize("source", GOOD)
def test_ordinary_generators_pass_the_static_check(source):
    assert validate_generator_source(source)


@pytest.mark.parametrize("source,reason", BAD.items())
def test_unsafe_generators_are_rejected(source, reason):
    with pytest.raises(UnsafeGeneratorError, match=reason):
        validate_generator_source(source)


# ── Running generators ────────────────────────────────────────────────────────

def test_generators_run_in_order_and_see_earlier_columns():
    df = frame(50)
    gens = [
        SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return row.name + 1\n"),
        SandboxedColumnGenerator("email", "def generate_email(row, col_name):\n    return f\"user{row['id']}@example.com\"\n"),
    ]
    result = run_generators(df, gens)
    assert result.errors == {}
    assert result.values["id"] == list(range(1, 51))
    assert result.values["email"][9] == "user10@example.com"


def test_values_keep_their_python_types():
    source = (
        "import datetime, decimal, uuid\n"
        "def generate_v(row, col_name):\n"
        "    return [datetime.datetime(2024, 5, 1, 9, 30), datetime.date(2024, 5, 1), decimal.Decimal('1.10'),\n"
        "            uuid.UUID(int=row.name), None, 2.5, True, float('nan')][row.name]\n"
    )
    result = run_generators(frame(8, ("v",)), [SandboxedColumnGenerator("v", source)])
    values = result.values["v"]
    assert values[:4] == [dt.datetime(2024, 5, 1, 9, 30), dt.date(2024, 5, 1), decimal.Decimal("1.10"), uuid.UUID(int=3)]
    assert values[4:7] == [None, 2.5, True]
    assert values[7] != values[7]  # NaN survives


def test_existing_column_values_reach_the_sandbox():
    df = frame(3, ("parent_id", "label"))
    df["parent_id"] = [10, 20, 30]  # e.g. filled by a foreign-key sampler
    gen = SandboxedColumnGenerator("label", "def generate_label(row, col_name):\n    return f\"p{row['parent_id']}\"\n")
    assert run_generators(df, [gen]).values["label"] == ["p10", "p20", "p30"]


def test_one_failing_column_does_not_lose_the_others():
    gens = [
        SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1 / 0\n"),
        SandboxedColumnGenerator("email", "def generate_email(row, col_name):\n    return 'a@b.c'\n"),
    ]
    result = run_generators(frame(), gens)
    assert "ZeroDivisionError" in result.errors["id"]
    assert result.values["email"] == ["a@b.c"] * 5


def test_child_gets_an_empty_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://secret")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs, cmd=cmd)
        return SimpleNamespace(returncode=0, stdout=b'{"values": {"id": [1]}, "errors": {}}', stderr=b"")

    gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
    with patch("syda.codegen_sandbox.subprocess.run", side_effect=fake_run):
        run_generators(frame(1, ("id",)), [gen])
    assert "DATABASE_URL" not in seen["env"]
    assert set(seen["env"]) <= {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LC_ALL", "HOME",
                                "TMPDIR", "SYDA_CODEGEN_POLICY"}
    assert seen["env"]["SYDA_CODEGEN_POLICY"] == "strict"
    assert seen["cmd"][1] == "-I"


def test_runaway_generator_is_stopped():
    gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    while True:\n        pass\n")
    started = time.monotonic()
    result = run_generators(frame(1, ("id",)), [gen], timeout=2)
    assert "id" in result.errors and "id" not in result.values
    assert time.monotonic() - started < 20


@pytest.mark.parametrize("reply", [
    b"not json",
    b'{"values": {"id": [1, 2]}, "errors": {}}',          # wrong length
    b'{"values": {"id": [{"$t": "datetime", "v": 5}]}}',  # malformed tagged value
])
def test_bad_child_output_is_reported_not_trusted(reply):
    gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
    with patch("syda.codegen_sandbox.subprocess.run",
               return_value=SimpleNamespace(returncode=0, stdout=reply, stderr=b"")):
        result = run_generators(frame(1, ("id",)), [gen])
    assert "id" in result.errors and "id" not in result.values


# ── The lock-down itself, without the static check in front of it ─────────────

LOCKDOWN_PROBE = r"""
import importlib.util, json, os, socket, sys
spec = importlib.util.spec_from_file_location("runner", sys.argv[1])
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
runner.lock_down()
attempts = {
    "open": lambda: open(sys.argv[1]).read(),
    "socket": lambda: socket.socket(),
    "os.system": lambda: os.system("true"),
    "os.listdir": lambda: os.listdir("/"),
    "new import": lambda: __import__("ftplib"),
    "exec": lambda: exec("1"),
    "compile": lambda: compile("1", "x", "exec"),
}
blocked = {}
for name, attempt in attempts.items():
    try:
        attempt()
        blocked[name] = False
    except PermissionError:
        blocked[name] = True
sys.stdout.write(json.dumps(blocked))
sys.stdout.flush()
os._exit(0)
"""


def test_lock_down_blocks_files_network_processes_and_imports():
    out = subprocess.run([sys.executable, "-I", "-c", LOCKDOWN_PROBE, runner.__file__],
                         capture_output=True, timeout=60, check=True)
    blocked = json.loads(out.stdout)
    assert blocked == {name: True for name in blocked}, blocked


# ── Wiring into the generator ─────────────────────────────────────────────────

def test_sandbox_switch(monkeypatch):
    monkeypatch.delenv("SYDA_CODEGEN_SANDBOX", raising=False)
    assert not sandbox_enabled(False)
    assert sandbox_enabled(True)
    monkeypatch.setenv("SYDA_CODEGEN_SANDBOX", "1")
    assert sandbox_enabled(False)


def _generator(**config):
    from syda.generate import SyntheticDataGenerator
    from syda.schemas import ModelConfig
    with patch("syda.llm._build_pydantic_ai_model", return_value=MagicMock()):
        return SyntheticDataGenerator(model_config=ModelConfig(generation_mode="codegen", **config))


def _analyze(gen, simple):
    agent = MagicMock()
    agent.run_sync.return_value = SimpleNamespace(
        output=SimpleNamespace(simple=simple, semantic=[]), usage=None)
    with patch.object(gen.llm_client, "create_agent", return_value=agent), \
         patch.object(gen.llm_client, "get_model_settings", return_value={}):
        return gen._analyze_and_generate_code({"id": "integer", "note": "text"}, {}, None, "t")


def test_sandbox_mode_never_runs_model_code_in_process():
    gen = _generator(codegen_sandbox=True)
    simple = {
        "id": "def generate_id(row, col_name):\n    return row.name + 1\n",
        "note": "import os\ndef generate_note(row, col_name):\n    return os.environ\n",
    }
    with patch("builtins.exec", side_effect=AssertionError("exec in parent")):
        semantic = _analyze(gen, simple)
    assert semantic == ["note"]  # rejected code falls back to the LLM
    assert isinstance(gen.generator_manager.column_generators["t__id"], SandboxedColumnGenerator)

    df = gen._run_local_generation({"id": "integer", "note": "text"}, 4, schema_name="t")
    assert df["id"].tolist() == [1, 2, 3, 4]


def test_codegen_columns_are_not_regenerated_after_constraints():
    gen = _generator()
    _analyze(gen, {"id": "def generate_id(row, col_name):\n    return 7\n"})
    df = pd.DataFrame({"id": [1, 2, 3], "note": ["a", "b", "c"]})
    out = gen._apply_type_generators(df, {"id": "integer", "note": "text"}, schema_name="t")
    assert out["id"].tolist() == [1, 2, 3]


def test_cache_load_without_execute_never_runs_the_file(tmp_path):
    from syda.codegen_cache import CodegenCache
    cache = CodegenCache(str(tmp_path))
    marker = tmp_path / "ran"
    cache.save("abc", {"id": f"def generate_id(row, col_name):\n    return 1\nopen({str(marker)!r}, 'w')"}, [], "m", "t")
    loaded = cache.load("abc", execute=False)
    assert loaded["simple"] == {} and "generate_id" in loaded["module_source"]
    assert not marker.exists()


# ── Policies, allowlist and a separate runner ─────────────────────────────────

import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from syda import codegen_runner_server
from syda.codegen_sandbox import CodegenRunnerUnavailable, codegen_policy


def test_allowlist_can_be_extended(monkeypatch):
    source = "import fractions\ndef generate_x(row, col_name):\n    return str(fractions.Fraction(1, 3))\n"
    with pytest.raises(UnsafeGeneratorError):
        validate_generator_source(source)
    monkeypatch.setenv("SYDA_CODEGEN_ALLOWED_IMPORTS", "fractions, not_installed_module")
    assert validate_generator_source(source)
    result = run_generators(frame(2, ("x",)), [SandboxedColumnGenerator("x", source)])
    assert result.values["x"] == ["1/3", "1/3"]


def test_numpy_is_allowed_when_installed():
    source = "import numpy as np\ndef generate_x(row, col_name):\n    return float(np.round(np.random.normal(50, 5), 2))\n"
    result = run_generators(frame(20, ("x",)), [SandboxedColumnGenerator("x", source)])
    assert result.errors == {} and all(isinstance(v, float) for v in result.values["x"])


def test_isolated_policy_requires_a_runner(monkeypatch):
    monkeypatch.setenv("SYDA_CODEGEN_POLICY", "isolated")
    monkeypatch.delenv("SYDA_CODEGEN_RUNNER_URL", raising=False)
    assert codegen_policy() == "strict"
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", "unix:///nowhere.sock")
    assert codegen_policy() == "isolated"
    # isolated accepts any code client-side (the runner is the boundary)
    assert SandboxedColumnGenerator("x", "import os\ndef generate_x(row, col_name):\n    return 1\n")


@pytest.fixture
def runner_service(tmp_path, monkeypatch):
    """A real codegen_runner_server on a Unix socket, in a thread."""
    def start(policy="strict", token=""):
        import tempfile
        path = os.path.join(tempfile.mkdtemp(prefix="sc"), "r.sock")  # AF_UNIX paths are short on macOS
        monkeypatch.setenv("SYDA_CODEGEN_POLICY", policy)
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_TOKEN", token)
        codegen_runner_server._Handler.policy = policy
        codegen_runner_server._Handler.token = token
        server = codegen_runner_server._UnixHTTPServer(path, codegen_runner_server._Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"unix://{path}")
        started.append(server)
        return path
    started = []
    yield start
    for server in started:
        server.shutdown()
        server.server_close()
    codegen_runner_server._Handler.policy = "strict"
    codegen_runner_server._Handler.token = ""


def test_generators_run_through_a_runner_service(runner_service, monkeypatch):
    runner_service()
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_CHUNK_ROWS", "7")  # several chunks, in order
    gens = [
        SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return row.name + 1\n"),
        SandboxedColumnGenerator("email", "def generate_email(row, col_name):\n    return f\"u{row['id']}@x.io\"\n"),
    ]
    result = run_generators(frame(30), gens)
    assert result.errors == {}
    assert result.values["id"] == list(range(1, 31))
    assert result.values["email"][29] == "u30@x.io"


def test_isolated_runner_allows_any_import(runner_service, monkeypatch):
    runner_service(policy="isolated")
    gen = SandboxedColumnGenerator("x", "import fractions\ndef generate_x(row, col_name):\n    return str(fractions.Fraction(row.name, 7))\n")
    assert run_generators(frame(3, ("x",)), [gen]).values["x"] == ["0", "1/7", "2/7"]


def test_strict_runner_still_rejects_unsafe_code_sent_by_a_misconfigured_client(runner_service, monkeypatch):
    runner_service(policy="strict")
    monkeypatch.setenv("SYDA_CODEGEN_POLICY", "isolated")  # client thinks it may send anything
    gen = SandboxedColumnGenerator("x", "import os\ndef generate_x(row, col_name):\n    return os.getcwd()\n")
    result = run_generators(frame(2, ("x",)), [gen])
    assert "import of 'os'" in result.errors["x"]


def test_runner_token_is_enforced(runner_service, monkeypatch):
    runner_service(token="s3cret")
    gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
    assert run_generators(frame(2, ("id",)), [gen]).values["id"] == [1, 1]
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_TOKEN", "wrong")
    with pytest.raises(CodegenRunnerUnavailable, match="401"):
        run_generators(frame(2, ("id",)), [gen])


def test_unreachable_runner_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"unix://{tmp_path}/missing.sock")
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_WAIT_SECONDS", "0")
    gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
    with pytest.raises(CodegenRunnerUnavailable, match="unreachable"):
        run_generators(frame(2, ("id",)), [gen])


def test_oversized_chunks_are_split_and_retried(monkeypatch):
    """A runner with a small body limit (like a serverless payload cap) answers 413."""
    seen_sizes = []

    class Small(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rows = len(request["index"])
            seen_sizes.append(rows)
            if rows > 5:
                self.send_response(413); self.send_header("Content-Length", "0"); self.end_headers()
                return
            body = json.dumps({"values": {"id": [i + 1 for i in request["index"]]}, "errors": {}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Small)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"http://127.0.0.1:{server.server_address[1]}")
        gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return row.name + 1\n")
        result = run_generators(frame(23, ("id",)), [gen])
    finally:
        server.shutdown(); server.server_close()
    assert result.values["id"] == list(range(1, 24))
    assert max(s for s in seen_sizes if s <= 5) <= 5 and 23 in seen_sizes


def test_runner_refuses_a_negative_content_length(runner_service):
    import socket as _socket

    path = runner_service()
    sock = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    sock.settimeout(5)
    sock.connect(path)
    sock.sendall(b"POST /v1/run HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n")
    status_line = sock.recv(200).split(b"\r\n", 1)[0]
    sock.close()
    assert b" 400 " in status_line + b" "


def _runner_answering(statuses):
    """An HTTP runner that answers with each status in turn, then 200."""
    seen = []

    class Waking(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status = statuses[len(seen)] if len(seen) < len(statuses) else 200
            seen.append(status)
            if status != 200:
                body = b'{"error": "runner waking up"}'
                self.send_response(status); self.send_header("Retry-After", "0")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            body = json.dumps({"values": {"id": [i + 1 for i in request["index"]]}, "errors": {}}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Waking)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_a_waking_runner_is_waited_for(monkeypatch):
    monkeypatch.setattr("syda.codegen_sandbox.time.sleep", lambda seconds: None)
    server, seen = _runner_answering([503, 503, 504, 502])
    try:
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"http://127.0.0.1:{server.server_address[1]}")
        gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return row.name + 1\n")
        result = run_generators(frame(4, ("id",)), [gen])
    finally:
        server.shutdown(); server.server_close()
    assert result.values["id"] == [1, 2, 3, 4]
    assert seen == [503, 503, 504, 502, 200]


def test_a_runner_that_never_wakes_fails_with_the_wait_in_the_message(monkeypatch):
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_WAIT_SECONDS", "0.3")
    server, seen = _runner_answering([503] * 1000)
    try:
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"http://127.0.0.1:{server.server_address[1]}")
        gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
        with pytest.raises(CodegenRunnerUnavailable, match=r"503.*after waiting 0s"):
            run_generators(frame(2, ("id",)), [gen])
    finally:
        server.shutdown(); server.server_close()
    assert len(seen) >= 1


def test_a_runner_that_keeps_crashing_is_not_retried_for_long(monkeypatch):
    monkeypatch.setattr("syda.codegen_sandbox.time.sleep", lambda seconds: None)
    server, seen = _runner_answering([502] * 1000)
    try:
        monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"http://127.0.0.1:{server.server_address[1]}")
        gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return 1\n")
        with pytest.raises(CodegenRunnerUnavailable, match="502"):
            run_generators(frame(2, ("id",)), [gen])
    finally:
        server.shutdown(); server.server_close()
    assert len(seen) == 3


def test_a_runner_socket_that_appears_later_is_used(runner_service, monkeypatch):
    """The worker starts before the runner container: the socket shows up a little later."""
    import tempfile
    path = os.path.join(tempfile.mkdtemp(prefix="sl"), "r.sock")
    monkeypatch.setenv("SYDA_CODEGEN_RUNNER_URL", f"unix://{path}")
    started = []

    def late_start():
        import time as _time
        _time.sleep(1.5)
        server = codegen_runner_server._UnixHTTPServer(path, codegen_runner_server._Handler)
        started.append(server)
        server.serve_forever()

    threading.Thread(target=late_start, daemon=True).start()
    try:
        gen = SandboxedColumnGenerator("id", "def generate_id(row, col_name):\n    return row.name + 1\n")
        assert run_generators(frame(3, ("id",)), [gen]).values["id"] == [1, 2, 3]
    finally:
        for server in started:
            server.shutdown(); server.server_close()
