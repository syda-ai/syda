"""The code-gen runner server must import where Unix sockets are missing (Windows)."""
import importlib
import socketserver

import pytest


def test_imports_without_unix_sockets(monkeypatch):
    import syda.codegen_runner_server as server

    monkeypatch.delattr(socketserver, "UnixStreamServer")
    try:
        reloaded = importlib.reload(server)
        assert reloaded._UnixHTTPServer is None
        with pytest.raises(SystemExit):
            reloaded.main(["--socket", "/tmp/x.sock"])
    finally:
        monkeypatch.undo()
        importlib.reload(server)
