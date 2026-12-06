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
    assert set(seen["env"]) <= {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "LC_ALL", "HOME"}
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
    assert isinstance(gen.generator_manager.column_generators["id"], SandboxedColumnGenerator)

    df = gen._run_local_generation({"id": "integer", "note": "text"}, 4)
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
