"""Workspace provider preferences and local credential setup.

A provider connection is an API key plus optional connection settings: a base
URL (an AI gateway or proxy in the provider's own API format), extra request
headers (gateway auth or routing; encrypted like the key and never sent back),
an Azure API version, timeout, retries, temperature and top_p.

Models come from the provider's model list when it has one. A model that isn't
listed (a fine-tuned model, a gateway alias, an Azure deployment) is accepted
after a short test request succeeds.
"""

import asyncio
import json
import re
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .auth import require_authenticated
from ..database import get_db
from ..models.entities import UserPreference
from ..models.user import User
from ..net_guard import AddressNotAllowed, HostUnresolvable, guarded_transport, loopback_hint, vet_url_async
from ..provider_settings import (
    DEFAULT_AZURE_API_VERSION,
    PROVIDERS,
    URL_REQUIRED,
    credential_source,
    has_credential,
    provider_endpoint,
    provider_headers,
    provider_key,
    provider_model_config,
    provider_options,
    remove_provider_key,
    resolve_provider,
    save_provider_headers,
    save_provider_key,
)

router = APIRouter(prefix="/settings", tags=["Settings"])

OFFICIAL_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "grok": "https://api.x.ai/v1",
}
MAX_HEADERS = 10
# Set by the HTTP client itself; a custom value would break or smuggle requests.
RESERVED_HEADERS = {
    "host", "content-length", "content-type", "transfer-encoding", "connection", "keep-alive",
    "upgrade", "te", "trailer", "expect", "cookie", "proxy-authorization", "proxy-connection",
}
HEADER_NAME = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")
MODEL_NAME = re.compile(r"^[A-Za-z0-9._:/@+=-]{1,200}$")
TEST_TIMEOUT_SECONDS = 45


class SettingsUpdate(BaseModel):
    provider: str


class ConnectionFields(BaseModel):
    base_url: str | None = None
    # None keeps the saved headers when editing; {} removes them.
    headers: dict[str, str] | None = None
    api_version: str | None = Field(default=None, max_length=40)
    timeout: int | None = Field(default=None, ge=5, le=600)
    max_retries: int | None = Field(default=None, ge=0, le=10)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)


class KeyRequest(ConnectionFields):
    key: str = ""
    provider: str | None = None


class KeySaveRequest(ConnectionFields):
    key: str = ""
    provider: str
    model: str


class ConnectionUpdate(ConnectionFields):
    # None or empty keeps the saved key / model.
    key: str | None = None
    model: str | None = None


class ModelUpdate(BaseModel):
    model: str


def _detect_prefix(key: str) -> str | None:
    if key.startswith("sk-ant-"):
        return "anthropic"
    if key.startswith(("AIza", "AQ.")):
        return "gemini"
    if key.startswith("xai-"):
        return "grok"
    if key.startswith(("sk-proj-", "sk-svcacct-")):
        return "openai"
    return None


def _clean_key(key: str | None, *, optional: bool = False) -> str:
    cleaned = (key or "").strip()
    if not cleaned and optional:
        return ""
    if not 3 <= len(cleaned) <= 2048 or any(character.isspace() or ord(character) < 32 for character in cleaned):
        raise HTTPException(status_code=422, detail="Enter a valid API key.")
    return cleaned


def _validated_base_url(base_url: str | None) -> str:
    if not base_url or not base_url.strip():
        raise HTTPException(status_code=422, detail="Enter the API base URL.")
    value = base_url.strip()
    parsed = urlsplit(value)
    if (
        len(value) > 255 or parsed.scheme not in ("http", "https") or not parsed.hostname
        or parsed.username or parsed.password or parsed.query or parsed.fragment
    ):
        raise HTTPException(status_code=422, detail="Enter a valid API base URL.")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "host.docker.internal"):
        raise HTTPException(status_code=422, detail="Use HTTPS for a remote API URL.")
    return value.rstrip("/")


def _clean_headers(headers: dict[str, str] | None) -> dict[str, str] | None:
    if headers is None:
        return None
    if len(headers) > MAX_HEADERS:
        raise HTTPException(status_code=422, detail=f"Add at most {MAX_HEADERS} headers.")
    cleaned: dict[str, str] = {}
    for name, value in headers.items():
        name = name.strip()
        if not HEADER_NAME.match(name):
            raise HTTPException(status_code=422, detail=f"'{name[:64]}' isn't a valid header name.")
        if name.lower() in RESERVED_HEADERS:
            raise HTTPException(status_code=422, detail=f"The {name} header is set automatically and can't be changed.")
        value = value.strip()
        if not value or len(value) > 4096 or any(ord(character) < 32 or ord(character) == 127 for character in value):
            raise HTTPException(status_code=422, detail=f"Enter a valid value for the {name} header.")
        cleaned[name] = value
    return cleaned


def _clean_model(model: str) -> str:
    cleaned = model.strip()
    if not MODEL_NAME.match(cleaned):
        raise HTTPException(status_code=422, detail="Enter a valid model name.")
    return cleaned


async def vetted_endpoint(url: str) -> None:
    """Refuse model endpoints on addresses this server must not reach."""
    try:
        await vet_url_async(url)
    except (AddressNotAllowed, HostUnresolvable) as error:
        raise HTTPException(status_code=400, detail=str(error)) from None


async def vetted_provider_endpoint(provider: dict[str, Any], db: Session) -> None:
    """Check a resolved provider's endpoint before using it.

    Ends the open read transaction first: the DNS lookup can take a while, and
    on SQLite a reader waiting here can deadlock with a writer.
    """
    if provider.get("base_url"):
        db.commit()
        await vetted_endpoint(provider["base_url"])


def _options(fields: ConnectionFields, saved: dict[str, Any] | None = None) -> dict[str, Any]:
    """Nonsecret options to store; a field left out of an edit keeps its saved value."""
    options = dict(saved or {})
    for field, name in (("api_version", "apiVersion"), ("timeout", "timeout"), ("max_retries", "maxRetries"),
                        ("temperature", "temperature"), ("top_p", "topP")):
        if field in fields.model_fields_set:
            value = getattr(fields, field)
            if value is None or value == "":
                options.pop(name, None)
            else:
                options[name] = value.strip() if isinstance(value, str) else value
    return options


def _connection(provider: str, key: str, base_url: str | None, headers: dict[str, str], options: dict[str, Any], model: str = "") -> dict[str, Any]:
    """A provider dict in resolve_provider's shape, for checks before anything is saved."""
    return {"id": provider, "model": model, "key": key, "base_url": base_url, "headers": headers, "options": options}


def _list_url(connection: dict[str, Any]) -> str | None:
    provider, base = connection["id"], connection["base_url"]
    if provider == "azureopenai":
        return None  # Deployments are listed by Azure's management API, not with an API key.
    root = base or OFFICIAL_URLS.get(provider)
    if provider == "anthropic":
        return f"{root}/v1/models?limit=1000"
    if provider == "gemini":
        return f"{root}/v1beta/models?pageSize=1000"
    return f"{root}/models"


def _request_headers(connection: dict[str, Any]) -> dict[str, str]:
    provider, key = connection["id"], connection["key"]
    headers: dict[str, str] = {}
    if key:
        if provider == "anthropic":
            headers["x-api-key"] = key
        elif provider == "gemini":
            headers["x-goog-api-key"] = key
        elif provider == "azureopenai":
            headers["api-key"] = key
        else:
            headers["Authorization"] = f"Bearer {key}"
    if provider == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    return {**headers, **connection["headers"]}


def _model_ids(connection: dict[str, Any], body: Any) -> list[str]:
    provider, gateway = connection["id"], bool(connection["base_url"])
    entries = body.get("models" if provider == "gemini" else "data", []) if isinstance(body, dict) else []
    if provider == "gemini":
        models = [
            item["name"].removeprefix("models/") for item in entries
            if isinstance(item, dict) and isinstance(item.get("name"), str)
            and (gateway or (item["name"].startswith("models/gemini-") and "generateContent" in item.get("supportedGenerationMethods", [])))
        ]
    else:
        ids = [item["id"] for item in entries if isinstance(item, dict) and isinstance(item.get("id"), str)]
        if provider == "openai_compatible" or gateway:
            # A gateway names its models however it likes (aliases, other vendors' models).
            models = ids
        else:
            prefixes = {"openai": ("gpt-", "o1", "o3", "o4", "o5", "ft:"), "anthropic": ("claude-",), "grok": ("grok-",)}[provider]
            models = [
                model for model in ids
                if model.startswith(prefixes)
                and not any(part in model for part in ("image", "audio", "embedding", "tts", "realtime", "vision"))
            ]
    return sorted(set(models))


async def _available_models(connection: dict[str, Any]) -> tuple[list[str], bool]:
    """The provider's text models, and whether it listed them at all.

    A gateway without a model list (or an Azure resource) returns ([], False):
    its models are typed in and checked with a test request instead.
    """
    name = PROVIDERS[connection["id"]]["name"]
    gateway = bool(connection["base_url"])
    if gateway:
        await vetted_endpoint(connection["base_url"])
    url = _list_url(connection)
    if url is None:
        return [], False
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False, transport=guarded_transport()) as client:
            response = await client.get(url, headers=_request_headers(connection))
    except httpx.RequestError as error:
        raise HTTPException(status_code=503, detail=f"Could not reach {connection['base_url'] or name} to check this key.{loopback_hint(connection['base_url'])}") from error
    if response.status_code in (401, 403):
        raise HTTPException(status_code=422, detail=f"{name} did not accept this key{' or these headers' if connection['headers'] else ''}.")
    try:
        body = response.json() if response.is_success else None
    except ValueError:
        body = None
    models = _model_ids(connection, body) if body is not None else []
    if models:
        return models, True
    if gateway or connection["id"] == "openai_compatible":
        return [], False
    if not response.is_success:
        raise HTTPException(status_code=503, detail=f"{name} could not validate this key right now.")
    raise HTTPException(status_code=422, detail="This key has no supported text generation models available.")


async def _test_model(connection: dict[str, Any]) -> None:
    """Send one short request, so a typed model name, gateway or deployment is known to work."""
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
    from syda.llm import LLMClient

    name = PROVIDERS[connection["id"]]["name"]
    model = connection["model"]
    try:
        agent = LLMClient(provider_model_config(connection, max_tokens=64)).create_agent(str, retries=0)
        await asyncio.wait_for(agent.run("Reply with the word OK."), timeout=TEST_TIMEOUT_SECONDS)
    except ModelHTTPError as error:
        status = error.status_code
        if status in (401, 403):
            raise HTTPException(status_code=422, detail=f"{name} did not accept this key{' or these headers' if connection['headers'] else ''}.") from None
        if status == 404:
            raise HTTPException(status_code=422, detail=f"{name} has no model or deployment named '{model}'.") from None
        if status == 429:
            raise HTTPException(status_code=503, detail=f"{name} is rate limiting requests; try again shortly.") from None
        raise HTTPException(status_code=422, detail=f"{name} refused a test request to '{model}' (HTTP {status}).") from None
    except (ModelAPIError, asyncio.TimeoutError, httpx.HTTPError) as error:
        raise HTTPException(status_code=503, detail=f"Could not reach {connection['base_url'] or name} with a test request.{loopback_hint(connection['base_url'])}") from error
    except UnexpectedModelBehavior:
        # The model answered, just not with plain text (a reasoning model can spend
        # the small token budget before saying anything): the connection works.
        return
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except Exception as error:  # noqa: BLE001 - shown to the person configuring the model
        from ..user_errors import log_failure
        reference = log_failure("a test request to a model", error)
        raise HTTPException(status_code=422, detail=f"A test request to '{model}' didn't work. Check the model name and the connection's settings (reference {reference}).") from None


async def _check_model(connection: dict[str, Any]) -> None:
    models, listed = await _available_models(connection)
    if not (listed and connection["model"] in models):
        await _test_model(connection)


def _recommended_model(provider: str, models: list[str]) -> str | None:
    if not models:
        return None
    default = PROVIDERS[provider]["model"]
    if default and default in models:
        return default
    for term in ("flash", "haiku", "mini", "sonnet"):
        matches = [model for model in models if term in model and "preview" not in model]
        if matches:
            return matches[-1]
    return models[-1]


def _preference(db: Session, user: User, key: str) -> UserPreference | None:
    return db.get(UserPreference, (user.id, key))


def _set_preference(db: Session, user: User, key: str, value: str | None) -> None:
    preference = _preference(db, user, key)
    if value is None or value == "":
        if preference:
            db.delete(preference)
    elif preference:
        preference.value = value
    else:
        db.add(UserPreference(user_id=user.id, key=key, value=value))


def _new_connection(provider: str, request: ConnectionFields, key: str, model: str = "") -> dict[str, Any]:
    if provider not in PROVIDERS:
        raise HTTPException(status_code=422, detail="Choose a supported provider.")
    headers = _clean_headers(request.headers) or {}
    if not key and not headers:
        raise HTTPException(status_code=422, detail="Enter an API key, or the headers your gateway uses to sign in.")
    base_url = _validated_base_url(request.base_url) if (request.base_url or provider in URL_REQUIRED) else None
    return _connection(provider, key, base_url, headers, _options(request), model)


def _save_connection(db: Session, user: User, connection: dict[str, Any]) -> None:
    provider = connection["id"]
    save_provider_key(db, user.id, provider, connection["key"])
    db.flush()
    save_provider_headers(db, user.id, provider, connection["headers"])
    _set_preference(db, user, f"endpoint:{provider}", connection["base_url"])
    _set_preference(db, user, f"options:{provider}", json.dumps(connection["options"]) if connection["options"] else None)
    _set_preference(db, user, f"model:{provider}", connection["model"])


def _saved_connection(db: Session, user: User, provider: str) -> dict[str, Any]:
    if provider not in PROVIDERS:
        raise HTTPException(status_code=404, detail="Unknown provider.")
    if not has_credential(provider, user.id, db):
        raise HTTPException(status_code=404, detail="No key is configured for this provider.")
    model = (_preference(db, user, f"model:{provider}") or UserPreference(value=PROVIDERS[provider]["model"])).value
    connection = _connection(
        provider, provider_key(provider, user.id, db) or "", provider_endpoint(provider, user.id, db),
        provider_headers(provider, user.id, db), provider_options(provider, user.id, db), model,
    )
    # Callers go on to contact the provider, which can take a while: don't hold
    # a transaction (and, on SQLite, a lock) open across that.
    db.rollback()
    return connection


def _settings_response(db: Session, user: User) -> dict:
    resolved = resolve_provider(db, user.id)
    providers = []
    for name, details in PROVIDERS.items():
        options = provider_options(name, user.id, db)
        providers.append({
            "id": name,
            "name": details["name"],
            "model": (_preference(db, user, f"model:{name}") or UserPreference(value=details["model"])).value,
            "configured": resolved["configured"][name],
            "source": credential_source(name, user.id, db),
            "baseUrl": provider_endpoint(name, user.id, db),
            "urlRequired": name in URL_REQUIRED,
            # Header values can be secrets: only their names are shown.
            "headerNames": sorted(provider_headers(name, user.id, db)),
            "apiVersion": options.get("apiVersion") or (DEFAULT_AZURE_API_VERSION if name == "azureopenai" else None),
            "timeout": options.get("timeout"),
            "maxRetries": options.get("maxRetries"),
            "temperature": options.get("temperature"),
            "topP": options.get("topP"),
        })
    return {
        "preferredProvider": resolved["preference"],
        "activeProvider": resolved["id"],
        "activeModel": resolved["model"],
        "providers": providers,
    }


@router.get("")
def get_settings(db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    return _settings_response(db, user)


@router.put("")
def update_settings(update: SettingsUpdate, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    if update.provider not in (*PROVIDERS, "automatic", "offline"):
        raise HTTPException(status_code=422, detail="Unknown provider.")
    if update.provider in PROVIDERS and not resolve_provider(db, user.id)["configured"][update.provider]:
        raise HTTPException(status_code=422, detail="Add a key for this provider before selecting it.")
    _set_preference(db, user, "provider", update.provider)
    db.commit()
    return _settings_response(db, user)


@router.post("/detect")
async def detect_key(request: KeyRequest):
    headers = _clean_headers(request.headers) or {}
    key = _clean_key(request.key, optional=bool(headers))
    provider = request.provider or (_detect_prefix(key) if key else None)
    if provider is None:
        return {"needsProvider": True, "providers": [{"id": name, "name": details["name"]} for name, details in PROVIDERS.items()]}
    connection = _new_connection(provider, request, key)
    models, listed = await _available_models(connection)
    return {
        "needsProvider": False, "provider": provider, "providerName": PROVIDERS[provider]["name"],
        "baseUrl": connection["base_url"], "models": models, "listed": listed,
        "recommendedModel": _recommended_model(provider, models),
    }


@router.post("/credentials")
async def save_key(request: KeySaveRequest, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    headers = _clean_headers(request.headers) or {}
    key = _clean_key(request.key, optional=bool(headers))
    connection = _new_connection(request.provider, request, key, _clean_model(request.model))
    await _check_model(connection)
    _save_connection(db, user, connection)
    _set_preference(db, user, "provider", request.provider)
    db.commit()
    return _settings_response(db, user)


@router.put("/connection/{provider}")
async def update_connection(provider: str, request: ConnectionUpdate, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Change a saved connection's key, URL, headers, options or model; omitted fields keep their saved values."""
    saved = _saved_connection(db, user, provider)
    headers = saved["headers"] if request.headers is None else (_clean_headers(request.headers) or {})
    key = _clean_key(request.key) if request.key else saved["key"]
    if not key and not headers:
        raise HTTPException(status_code=422, detail="Enter an API key, or the headers your gateway uses to sign in.")
    if "base_url" in request.model_fields_set:
        base_url = _validated_base_url(request.base_url) if (request.base_url or provider in URL_REQUIRED) else None
    else:
        base_url = saved["base_url"]
    model = _clean_model(request.model) if request.model else saved["model"]
    connection = _connection(provider, key, base_url, headers, _options(request, saved["options"]), model)
    await _check_model(connection)
    _save_connection(db, user, connection)
    db.commit()
    return _settings_response(db, user)


@router.delete("/credentials/{provider}")
def delete_key(provider: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    if provider not in PROVIDERS:
        raise HTTPException(status_code=404, detail="Unknown provider.")
    if credential_source(provider, user.id, db) != "user":
        raise HTTPException(status_code=404, detail="No API key is saved for this account.")
    remove_provider_key(db, user.id, provider)
    preference = _preference(db, user, "provider")
    if preference and preference.value == provider:
        preference.value = "automatic"
    db.commit()
    return _settings_response(db, user)


@router.get("/models/{provider}")
async def list_models(provider: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    connection = _saved_connection(db, user, provider)
    models, listed = await _available_models(connection)
    return {"models": models, "listed": listed, "recommendedModel": _recommended_model(provider, models)}


@router.put("/models/{provider}")
async def update_model(provider: str, update: ModelUpdate, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    connection = {**_saved_connection(db, user, provider), "model": _clean_model(update.model)}
    await _check_model(connection)
    _set_preference(db, user, f"model:{provider}", connection["model"])
    db.commit()
    return _settings_response(db, user)
