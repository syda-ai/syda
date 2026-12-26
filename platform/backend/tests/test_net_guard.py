"""Outbound address guard: user-supplied database hosts and model endpoints."""

import ipaddress
import socket
import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import job_runner, net_guard
from app.api import agent, connections, generation, settings
from app.api.auth import require_authenticated
from app.main import app
from app.models.user import User

ALWAYS_BLOCKED = [
    "169.254.169.254", "169.254.1.1", "fd00:ec2::254", "fe80::1", "100.100.100.200",
    "224.0.0.1", "ff02::1", "240.0.0.1", "255.255.255.255", "0.0.0.0", "0.1.2.3", "::",
    "::ffff:169.254.169.254", "64:ff9b::a9fe:a9fe", "2002:a9fe:a9fe::1",
]
PRIVATE = ["127.0.0.1", "::1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "100.64.0.1", "fd12::1", "::ffff:127.0.0.1"]
PUBLIC = ["8.8.8.8", "2606:4700::1111", "::ffff:8.8.8.8"]


def _resolves_to(*addresses):
    def getaddrinfo(host, port, *args, **kwargs):
        return [
            (socket.AF_INET6 if ":" in address else socket.AF_INET, socket.SOCK_STREAM, 6, "",
             (address, port or 0, 0, 0) if ":" in address else (address, port or 0))
            for address in addresses
        ]
    return getaddrinfo


@pytest.mark.parametrize("address", ALWAYS_BLOCKED)
def test_metadata_link_local_and_reserved_are_always_refused(address):
    assert not net_guard.address_allowed(ipaddress.ip_address(address), allow_private=True)
    assert not net_guard.address_allowed(ipaddress.ip_address(address), allow_private=False)


@pytest.mark.parametrize("address", PRIVATE)
def test_private_and_loopback_follow_the_setting(address):
    assert net_guard.address_allowed(ipaddress.ip_address(address), allow_private=True)
    assert not net_guard.address_allowed(ipaddress.ip_address(address), allow_private=False)


@pytest.mark.parametrize("address", PUBLIC)
def test_public_addresses_are_allowed(address):
    assert net_guard.address_allowed(ipaddress.ip_address(address), allow_private=False)


def test_private_networks_allowed_by_default(monkeypatch):
    monkeypatch.delenv("SYDA_ALLOW_PRIVATE_NETWORKS", raising=False)
    assert net_guard.private_networks_allowed()
    monkeypatch.setenv("SYDA_ALLOW_PRIVATE_NETWORKS", "false")
    assert not net_guard.private_networks_allowed()


def test_any_refused_answer_refuses_the_host(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("8.8.8.8", "169.254.169.254"))
    with pytest.raises(net_guard.AddressNotAllowed, match="isn't allowed"):
        net_guard.vet_host("mixed.example", 5432)


def test_private_answer_refused_when_private_networks_disabled(monkeypatch):
    monkeypatch.setenv("SYDA_ALLOW_PRIVATE_NETWORKS", "false")
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("10.0.0.5"))
    with pytest.raises(net_guard.AddressNotAllowed):
        net_guard.vet_host("db.internal.example", 5432)
    monkeypatch.setenv("SYDA_ALLOW_PRIVATE_NETWORKS", "true")
    assert net_guard.vet_host("db.internal.example", 5432) == ["10.0.0.5"]


def test_unresolvable_host_and_bad_url(monkeypatch):
    def fail(*args, **kwargs):
        raise socket.gaierror("no such host")
    monkeypatch.setattr(socket, "getaddrinfo", fail)
    with pytest.raises(net_guard.HostUnresolvable):
        net_guard.vet_host("missing.example")
    with pytest.raises(net_guard.HostUnresolvable):
        net_guard.vet_url("https:///v1")


def test_literal_metadata_address_is_refused_without_mocking():
    with pytest.raises(net_guard.AddressNotAllowed):
        net_guard.vet_url("http://169.254.169.254/latest")
    with pytest.raises(net_guard.AddressNotAllowed):
        net_guard.vet_url("http://[fd00:ec2::254]/")


# Database connections -------------------------------------------------------

def _connection(host="db.example", dialect="PostgreSQL"):
    return connections.ConnectionRequest(dialect=dialect, host=host, port=5432, database="shop", username="u", password="p")


def test_inspect_refuses_metadata_host(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    with pytest.raises(HTTPException) as caught:
        connections.inspect_connection(_connection())
    assert caught.value.status_code == 400
    assert caught.value.detail == "This address isn't allowed on this server."


def test_inspect_refuses_private_host_when_disabled(monkeypatch):
    monkeypatch.setenv("SYDA_ALLOW_PRIVATE_NETWORKS", "false")
    with pytest.raises(HTTPException) as caught:
        connections.inspect_connection(_connection("127.0.0.1"))
    assert caught.value.status_code == 400


def test_export_refuses_blocked_host_before_connecting(monkeypatch, tmp_path):
    from app.models.entities import JobRecord
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    (tmp_path / "job-1").mkdir()
    (tmp_path / "job-1" / "t.csv").write_text("id\n1\n")
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = JobRecord(id="job-1", status="complete", scenario={})
    request = connections.ConnectionExportRequest(
        dialect="PostgreSQL", host="db.example", port=5432, database="shop", username="u", password="p", jobId="job-1",
    )
    with patch.object(connections, "DATA_DIR", tmp_path), patch.object(connections, "create_engine") as create:
        with pytest.raises(HTTPException) as caught:
            connections.export_connection(request, db=db, user=MagicMock())
    assert caught.value.status_code == 400
    create.assert_not_called()


def test_postgres_connection_is_pinned_to_the_vetted_address(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("203.0.113.7"))
    monkeypatch.setattr(net_guard, "address_allowed", lambda address, allow_private=None: True)
    with patch.object(connections, "create_engine") as create:
        connections.connection_engine(_connection())
    assert create.call_args.kwargs["connect_args"]["hostaddr"] == "203.0.113.7"
    assert create.call_args.args[0].host == "db.example"  # kept for TLS verification
    with patch.object(connections, "create_engine") as create:
        connections.connection_engine(_connection(dialect="MySQL"))
    assert create.call_args.args[0].host == "203.0.113.7"


def test_saving_a_profile_refuses_blocked_hosts(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    db = MagicMock()
    db.get.return_value = None
    request = connections.ConnectionProfileRequest(dialect="PostgreSQL", host="db.example", port=5432, database="d", username="u", name="n")
    with pytest.raises(HTTPException) as caught:
        connections.save_profile(uuid.uuid4(), request, db=db, user=MagicMock(id=uuid.uuid4()))
    assert caught.value.status_code == 400
    db.commit.assert_not_called()


# Model endpoints ------------------------------------------------------------

_USER = User(id=uuid.uuid4(), email="guard@example.com", hashed_password="x", is_active=True,
             is_superuser=False, is_verified=True, display_name="Guard")


@pytest.fixture
def client():
    app.dependency_overrides.clear()
    app.dependency_overrides[require_authenticated] = lambda: _USER
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_model_endpoint_refused_at_save_time(monkeypatch, client):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    sent = MagicMock()
    monkeypatch.setattr(settings.httpx, "AsyncClient", sent)
    response = client.post("/api/settings/detect", json={
        "key": "test-key-123456", "provider": "openai_compatible",
        "base_url": "https://models.example/v1",
    })
    assert response.status_code == 400
    assert response.json()["detail"] == "This address isn't allowed on this server."
    sent.assert_not_called()


def _compatible_provider(*_args, **_kwargs):
    return {"id": "openai_compatible", "name": "Other", "model": "m", "agent_model": "openai:m",
            "key": "k", "base_url": "https://models.example/v1", "preference": "openai_compatible",
            "configured": {}}


def test_model_endpoint_refused_at_use_time(monkeypatch, client):
    """A saved endpoint whose DNS now points somewhere refused is caught before use."""
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    monkeypatch.setattr(agent, "resolve_provider", _compatible_provider)
    monkeypatch.setattr(generation, "resolve_provider", _compatible_provider)
    chat = client.post("/api/agent/chat", json={"messages": [{"role": "user", "content": "hello"}]})
    assert chat.status_code == 400
    assert chat.json()["detail"] == "This address isn't allowed on this server."
    complete = client.post("/api/agent/chat/complete", json={"prompt": "hello"})
    assert complete.status_code == 400


def test_worker_rechecks_model_endpoint(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolves_to("169.254.169.254"))
    monkeypatch.setattr(job_runner, "has_credential", lambda *args: True)
    monkeypatch.setattr(job_runner, "provider_key", lambda *args: "k")
    monkeypatch.setattr(job_runner, "provider_headers", lambda *args: {})
    ran = MagicMock()
    failed = {}
    monkeypatch.setattr(job_runner, "run_generation", ran)
    monkeypatch.setattr(job_runner, "update_attempt", lambda *args: None)
    monkeypatch.setattr(job_runner, "fail_attempt", lambda job_id, token, error: failed.setdefault("error", error))
    snapshot = {"id": "openai_compatible", "model": "m", "base_url": "https://models.example/v1"}
    job_runner.execute_job("job-1", claimed=("token", {}, snapshot, uuid.uuid4()))
    ran.assert_not_called()
    assert isinstance(failed["error"], net_guard.AddressNotAllowed)


# ── Connect-time guard (DNS rebinding) ─────────────────────────────────────

import asyncio
import http.server
import threading

import httpx


class _Hello(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = self.headers.get("Host", "").encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hello)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()


async def _get(url):
    async with httpx.AsyncClient(transport=net_guard.guarded_transport(), follow_redirects=False) as client:
        return await client.get(url)


def test_guarded_transport_connects_to_the_vetted_address(local_server, monkeypatch):
    # The name only ever reaches the address vet_host returned, and keeps its Host header.
    monkeypatch.setattr(net_guard, "vet_host", lambda host, port=None: ["127.0.0.1"])
    response = asyncio.run(_get(f"http://models.example.test:{local_server}/v1/models"))
    assert response.status_code == 200
    assert response.text == f"models.example.test:{local_server}"


def test_guarded_transport_refuses_a_rebound_address(monkeypatch):
    # The name passed the first check, then resolves to the metadata service when connecting.
    def rebound(host, port=None):
        raise net_guard.AddressNotAllowed()

    monkeypatch.setattr(net_guard, "vet_host", rebound)
    with pytest.raises(httpx.ConnectError):
        asyncio.run(_get("http://rebind.example.test/latest/meta-data"))


def test_guarded_transport_tries_each_vetted_address(local_server, monkeypatch):
    # The first address refuses the connection (nothing listens on ::1 here); the next one answers.
    monkeypatch.setattr(net_guard, "vet_host", lambda host, port=None: ["::1", "127.0.0.1"])
    response = asyncio.run(_get(f"http://pair.example.test:{local_server}/"))
    assert response.status_code == 200


@pytest.mark.parametrize("provider", ["anthropic", "openai_compatible", "gemini", "azureopenai"])
def test_provider_clients_use_the_guarded_transport(provider):
    # Every SDK gets a guarded transport built from its own httpx package
    # (the Anthropic SDK uses httpx2, the others httpx).
    from syda.llm import LLMClient

    from app.provider_settings import provider_model_config

    config = provider_model_config({"id": provider, "model": "m", "key": "k", "base_url": "https://gw.example.test/v1"})
    model = LLMClient(config)._model
    if provider == "gemini":
        transport = model.client._api_client._http_options.async_client_args["transport"]
    else:
        transport = model.client._client._transport
    assert isinstance(transport._pool._network_backend, net_guard._VettingBackend)


@pytest.mark.parametrize("value", ["localhost", "http://localhost:11434/v1", "127.0.0.1", "http://127.0.0.1:8000", "::1", "http://[::1]:11434/v1", "db.localhost"])
def test_loopback_addresses_get_a_docker_hint(value):
    assert "host.docker.internal" in net_guard.loopback_hint(value)


@pytest.mark.parametrize("value", ["", None, "host.docker.internal", "http://10.0.0.5:11434/v1", "db.example.com", "https://gateway.example.com/v1"])
def test_other_addresses_get_no_hint(value):
    assert net_guard.loopback_hint(value) == ""


def test_a_database_on_localhost_that_fails_mentions_host_docker_internal():
    from sqlalchemy.exc import OperationalError
    from pydantic import SecretStr

    request = connections.ConnectionRequest(dialect="PostgreSQL", host="localhost", port=5432, database="shop", username="shop", password=SecretStr("pw"))
    with patch.object(connections, "connection_engine", side_effect=OperationalError("connect", {}, Exception("refused"))):
        with pytest.raises(HTTPException) as raised:
            connections._count_tables(request)
    assert raised.value.status_code == 400
    assert "host.docker.internal" in raised.value.detail
