"""Provider connections: AI gateways, custom headers, typed model names and Azure."""

import socket
import uuid

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import database
from app.api import settings
from app.models.entities import UserPreference, UserProviderCredential
from app.provider_settings import provider_model_config, resolve_provider

PASSWORD = "correct horse battery staple"
GATEWAY = "https://ai-gateway.example.com"
HEADER_SECRET = "team-token-7f3a9c"


@pytest.fixture
def public_dns(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))])


@pytest.fixture
def model_lists(monkeypatch):
    """Answers model-list requests; records each request. Set `routes[url_prefix] = (status, body)`."""
    routes: dict[str, tuple[int, object]] = {}
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        for prefix, (status, body) in routes.items():
            if str(request.url).startswith(prefix):
                return httpx.Response(status, json=body)
        return httpx.Response(404, json={"error": "not found"})

    real = httpx.AsyncClient
    # The mock replaces the guarded transport (tested in test_net_guard.py).
    monkeypatch.setattr(settings.httpx, "AsyncClient", lambda **kwargs: real(**{**kwargs, "transport": httpx.MockTransport(handler)}))
    return routes, seen


@pytest.fixture
def test_calls(monkeypatch):
    """Replaces the live test request; set `result["error"]` to make it fail."""
    calls: list[dict] = []
    result: dict = {}

    async def fake(connection):
        calls.append(connection)
        if result.get("error"):
            raise result["error"]

    monkeypatch.setattr(settings, "_test_model", fake)
    return calls, result


@pytest.fixture
def user(real_auth_app, public_dns):
    with TestClient(real_auth_app) as client:
        email = "gateway@example.com"
        registered = client.post("/api/auth/register", json={"email": email, "password": PASSWORD, "display_name": "G"})
        assert registered.status_code == 201
        assert client.post("/api/auth/cookie/login", data={"username": email, "password": PASSWORD}).status_code == 204
        yield client, uuid.UUID(registered.json()["id"])


def _provider(body: dict, provider: str) -> dict:
    return next(item for item in body["providers"] if item["id"] == provider)


def test_anthropic_through_a_gateway_with_custom_headers(user, model_lists, test_calls):
    client, user_id = user
    routes, seen = model_lists
    routes[f"{GATEWAY}/v1/models"] = (200, {"data": [{"id": "claims-sonnet"}, {"id": "claude-haiku-4-5"}]})
    request = {"key": "sk-ant-gateway-123", "provider": "anthropic", "base_url": f"{GATEWAY}/",
               "headers": {"x-team-token": HEADER_SECRET}, "timeout": 90, "max_retries": 1, "temperature": 0.4}

    detected = client.post("/api/settings/detect", json=request)
    assert detected.status_code == 200, detected.text
    # A gateway's own aliases are kept: no claude- prefix filter.
    assert detected.json()["models"] == ["claims-sonnet", "claude-haiku-4-5"]
    assert detected.json()["listed"] is True
    listing = seen[-1]
    assert str(listing.url) == f"{GATEWAY}/v1/models?limit=1000"
    assert listing.headers["x-api-key"] == "sk-ant-gateway-123"
    assert listing.headers["x-team-token"] == HEADER_SECRET

    saved = client.post("/api/settings/credentials", json={**request, "model": "claims-sonnet"})
    assert saved.status_code == 200, saved.text
    assert test_calls[0] == []  # A listed model needs no test request.
    anthropic = _provider(saved.json(), "anthropic")
    assert anthropic["baseUrl"] == GATEWAY
    assert anthropic["headerNames"] == ["x-team-token"]
    assert anthropic["timeout"] == 90 and anthropic["temperature"] == 0.4
    assert HEADER_SECRET not in saved.text
    assert HEADER_SECRET not in client.get("/api/settings").text

    with database.SessionLocal() as db:
        credential = db.get(UserProviderCredential, (user_id, "anthropic"))
        assert credential.encrypted_headers and HEADER_SECRET not in credential.encrypted_headers
        resolved = resolve_provider(db, user_id)
    assert resolved["id"] == "anthropic" and resolved["model"] == "claims-sonnet"
    config = provider_model_config(resolved, max_tokens=100)
    extra = dict(config.extra_kwargs)
    from app.net_guard import guarded_transport
    assert extra.pop("http_transport") is guarded_transport
    assert extra == {
        "api_key": "sk-ant-gateway-123", "follow_redirects": False, "base_url": GATEWAY,
        "default_headers": {"x-team-token": HEADER_SECRET}, "timeout": 90, "max_retries": 1,
    }
    assert config.temperature == 0.4 and config.max_tokens == 100


def test_fine_tuned_openai_models_are_listed_and_unlisted_names_are_test_called(user, model_lists, test_calls):
    client, _ = user
    routes, _ = model_lists
    calls, result = test_calls
    routes["https://api.openai.com/v1/models"] = (200, {"data": [
        {"id": "gpt-4o-mini"}, {"id": "ft:gpt-4o-mini:acme::claims01"}, {"id": "text-embedding-3-small"},
    ]})
    detected = client.post("/api/settings/detect", json={"key": "sk-proj-abcdefgh"})
    assert detected.json()["models"] == ["ft:gpt-4o-mini:acme::claims01", "gpt-4o-mini"]

    result["error"] = HTTPException(status_code=422, detail="OpenAI has no model or deployment named 'ft:gpt-4o:acme::gone'.")
    refused = client.post("/api/settings/credentials", json={"key": "sk-proj-abcdefgh", "provider": "openai", "model": "ft:gpt-4o:acme::gone"})
    assert refused.status_code == 422 and "no model" in refused.json()["detail"]
    assert not _provider(client.get("/api/settings").json(), "openai")["configured"]

    result.clear()
    saved = client.post("/api/settings/credentials", json={"key": "sk-proj-abcdefgh", "provider": "openai", "model": "ft:gpt-4o:acme::new"})
    assert saved.status_code == 200, saved.text
    assert calls[-1]["model"] == "ft:gpt-4o:acme::new"
    assert _provider(saved.json(), "openai")["model"] == "ft:gpt-4o:acme::new"

    # Switching to another unlisted name is test-called too; a listed one is not.
    assert client.put("/api/settings/models/openai", json={"model": "my-alias"}).status_code == 200
    assert calls[-1]["model"] == "my-alias"
    count = len(calls)
    assert client.put("/api/settings/models/openai", json={"model": "gpt-4o-mini"}).status_code == 200
    assert len(calls) == count


def test_gateway_without_a_model_list_and_header_only_auth(user, model_lists, test_calls):
    client, user_id = user
    calls, _ = test_calls
    request = {"provider": "openai_compatible", "base_url": f"{GATEWAY}/v1", "headers": {"x-portkey-api-key": HEADER_SECRET}}
    detected = client.post("/api/settings/detect", json=request)
    assert detected.status_code == 200, detected.text
    assert detected.json()["listed"] is False and detected.json()["models"] == []
    saved = client.post("/api/settings/credentials", json={**request, "model": "company/claims-llm"})
    assert saved.status_code == 200, saved.text
    assert calls[-1]["key"] == "" and calls[-1]["headers"] == {"x-portkey-api-key": HEADER_SECRET}
    assert _provider(saved.json(), "openai_compatible")["configured"]
    with database.SessionLocal() as db:
        resolved = resolve_provider(db, user_id)
    assert resolved["id"] == "openai_compatible" and resolved["key"] == ""
    assert provider_model_config(resolved).extra_kwargs["api_key"] is None


def test_a_connection_needs_a_key_or_headers(user, model_lists):
    client, _ = user
    response = client.post("/api/settings/detect", json={"provider": "openai_compatible", "base_url": f"{GATEWAY}/v1"})
    assert response.status_code == 422


@pytest.mark.parametrize("headers, message", [
    ({"Host": "evil.example"}, "set automatically"),
    ({"Cookie": "a=b"}, "set automatically"),
    ({"x-ok": "line\r\nInjected: 1"}, "valid value"),
    ({"bad name": "v"}, "valid header name"),
    ({f"x-{n}": "v" for n in range(11)}, "at most"),
])
def test_unsafe_headers_are_refused(user, model_lists, headers, message):
    client, _ = user
    response = client.post("/api/settings/detect", json={"key": "sk-proj-abcdefgh", "provider": "openai", "base_url": GATEWAY, "headers": headers})
    assert response.status_code == 422
    assert message in response.json()["detail"]


def test_gateway_on_an_internal_address_is_refused(user, model_lists, monkeypatch):
    client, _ = user
    _, seen = model_lists
    monkeypatch.setenv("SYDA_ALLOW_PRIVATE_NETWORKS", "false")
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))])
    response = client.post("/api/settings/detect", json={"key": "sk-ant-gateway-123", "provider": "anthropic", "base_url": "https://gateway.internal"})
    assert response.status_code == 400
    assert response.json()["detail"] == "This address isn't allowed on this server."
    assert seen == []


def test_azure_openai_deployment(user, model_lists, test_calls):
    client, user_id = user
    calls, _ = test_calls
    missing_url = client.post("/api/settings/detect", json={"key": "azure-key-123456", "provider": "azureopenai"})
    assert missing_url.status_code == 422
    request = {"key": "azure-key-123456", "provider": "azureopenai", "base_url": "https://acme.openai.azure.com", "api_version": "2025-01-01-preview"}
    detected = client.post("/api/settings/detect", json=request)
    assert detected.json()["listed"] is False
    saved = client.post("/api/settings/credentials", json={**request, "model": "claims-gpt4o"})
    assert saved.status_code == 200, saved.text
    assert calls[-1]["model"] == "claims-gpt4o"
    azure = _provider(saved.json(), "azureopenai")
    assert azure["configured"] and azure["apiVersion"] == "2025-01-01-preview"
    with database.SessionLocal() as db:
        config = provider_model_config(resolve_provider(db, user_id))
    assert config.provider == "azureopenai" and config.model_name == "claims-gpt4o"
    assert config.extra_kwargs["azure_endpoint"] == "https://acme.openai.azure.com"
    assert config.extra_kwargs["api_version"] == "2025-01-01-preview"
    assert "base_url" not in config.extra_kwargs


def test_editing_a_connection_keeps_what_is_left_out(user, model_lists, test_calls):
    client, user_id = user
    routes, _ = model_lists
    routes[f"{GATEWAY}/v1/models"] = (200, {"data": [{"id": "claims-model"}]})
    request = {"key": "sk-proj-abcdefgh", "provider": "openai", "base_url": f"{GATEWAY}/v1", "headers": {"x-team-token": HEADER_SECRET}, "timeout": 60}
    assert client.post("/api/settings/credentials", json={**request, "model": "claims-model"}).status_code == 200

    edited = client.put("/api/settings/connection/openai", json={"max_retries": 4})
    assert edited.status_code == 200, edited.text
    openai = _provider(edited.json(), "openai")
    assert openai["headerNames"] == ["x-team-token"] and openai["timeout"] == 60 and openai["maxRetries"] == 4
    with database.SessionLocal() as db:
        resolved = resolve_provider(db, user_id)
    assert resolved["key"] == "sk-proj-abcdefgh" and resolved["headers"] == {"x-team-token": HEADER_SECRET}

    cleared = client.put("/api/settings/connection/openai", json={"headers": {}, "timeout": None})
    openai = _provider(cleared.json(), "openai")
    assert openai["headerNames"] == [] and openai["timeout"] is None and openai["maxRetries"] == 4

    removed = client.delete("/api/settings/credentials/openai")
    assert removed.status_code == 200
    assert _provider(removed.json(), "openai")["baseUrl"] is None
    with database.SessionLocal() as db:
        assert db.get(UserPreference, (user_id, "endpoint:openai")) is None
        assert db.get(UserPreference, (user_id, "options:openai")) is None


@pytest.mark.parametrize("status, expected", [(401, 422), (404, 422), (429, 503), (500, 422)])
def test_test_request_errors_are_explained(status, expected, monkeypatch):
    import asyncio
    from pydantic_ai.exceptions import ModelHTTPError

    class Agent:
        async def run(self, prompt):
            raise ModelHTTPError(status_code=status, model_name="m", body=None)

    class Client:
        def __init__(self, config):
            pass

        def create_agent(self, *args, **kwargs):
            return Agent()

    monkeypatch.setattr("syda.llm.LLMClient", Client)
    connection = {"id": "openai", "model": "m", "key": "k", "base_url": None, "headers": {}, "options": {}}
    with pytest.raises(HTTPException) as raised:
        asyncio.run(settings._test_model(connection))
    assert raised.value.status_code == expected


def test_endpoint_check_ends_the_read_transaction_first(monkeypatch):
    """A slow DNS check must not hold a transaction open (SQLite deadlocks with the worker)."""
    import asyncio

    order: list[str] = []

    class Db:
        def commit(self):
            order.append("commit")

    async def vet(url):
        order.append(f"vet {url}")

    monkeypatch.setattr(settings, "vetted_endpoint", vet)
    asyncio.run(settings.vetted_provider_endpoint({"base_url": GATEWAY}, Db()))
    assert order == ["commit", f"vet {GATEWAY}"]
    order.clear()
    asyncio.run(settings.vetted_provider_endpoint({"base_url": None}, Db()))
    assert order == []


def test_keys_of_three_or_more_characters_are_accepted(user, model_lists):
    client, _ = user
    routes, seen = model_lists
    routes["https://api.openai.com/v1/models"] = (200, {"data": [{"id": "gpt-4o-mini"}]})

    too_short = client.post("/api/settings/detect", json={"key": "ab", "provider": "openai"})
    assert too_short.status_code == 422 and too_short.json()["detail"] == "Enter a valid API key."
    assert not seen

    detected = client.post("/api/settings/detect", json={"key": "abc", "provider": "openai"})
    assert detected.status_code == 200, detected.text
    assert seen[-1].headers["authorization"] == "Bearer abc"


def test_one_edit_changes_key_and_model_together(user, model_lists, test_calls):
    client, user_id = user
    routes, seen = model_lists
    calls, result = test_calls
    routes["https://api.anthropic.com/v1/models"] = (200, {"data": [{"id": "claude-haiku-4-5"}, {"id": "claude-sonnet-5-5"}]})
    assert client.post("/api/settings/credentials", json={"key": "sk-ant-old-key", "provider": "anthropic", "model": "claude-haiku-4-5"}).status_code == 200

    edited = client.put("/api/settings/connection/anthropic", json={"key": "sk-ant-new-key", "model": "claude-sonnet-5-5"})
    assert edited.status_code == 200, edited.text
    assert _provider(edited.json(), "anthropic")["model"] == "claude-sonnet-5-5"
    # The new model was checked against the provider's list using the new key.
    assert seen[-1].headers["x-api-key"] == "sk-ant-new-key"
    with database.SessionLocal() as db:
        resolved = resolve_provider(db, user_id)
    assert resolved["key"] == "sk-ant-new-key" and resolved["model"] == "claude-sonnet-5-5"

    # A failed check saves nothing.
    result["error"] = HTTPException(status_code=422, detail="Anthropic has no model or deployment named 'nope'.")
    refused = client.put("/api/settings/connection/anthropic", json={"key": "sk-ant-third-key", "model": "nope"})
    assert refused.status_code == 422
    assert calls[-1]["key"] == "sk-ant-third-key" and calls[-1]["model"] == "nope"
    with database.SessionLocal() as db:
        resolved = resolve_provider(db, user_id)
    assert resolved["key"] == "sk-ant-new-key" and resolved["model"] == "claude-sonnet-5-5"
