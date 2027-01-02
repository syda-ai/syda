"""Per-user model preferences and encrypted provider credentials."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy.orm import Session

from .database import SessionLocal
from .models.entities import (
    JobRecord,
    ScenarioRecord,
    UserPreference,
    UserProviderCredential,
    WorkspacePreference,
)

PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {"name": "OpenAI", "model": "gpt-4o-mini"},
    "anthropic": {"name": "Anthropic", "model": "claude-sonnet-5-5"},
    "gemini": {"name": "Google Gemini", "model": "gemini-2.5-flash"},
    "grok": {"name": "xAI", "model": "grok-4"},
    "azureopenai": {"name": "Azure OpenAI", "model": ""},
    "openai_compatible": {"name": "Other compatible API", "model": ""},
}
# These have no public default address: the connection names its own URL
# (an Azure resource endpoint, or the compatible service's API base URL).
URL_REQUIRED = ("azureopenai", "openai_compatible")
DEFAULT_AZURE_API_VERSION = "2024-10-21"

# SYDA_SETTINGS_DIR moves keys and secrets out of the code folder (the desktop
# app keeps them in the user's app-data folder).
SETTINGS_DIR = Path(os.getenv("SYDA_SETTINGS_DIR") or Path(__file__).resolve().parents[1] / "data" / "settings")
LEGACY_KEYS_PATH = SETTINGS_DIR / "provider_keys.json"
FERNET_KEY_PATH = SETTINGS_DIR / "provider_fernet.key"


def _fernet() -> Fernet:
    configured = os.getenv("PROVIDER_ENCRYPTION_KEY")
    if configured:
        return Fernet(configured.encode())
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        key = FERNET_KEY_PATH.read_bytes().strip()
    except FileNotFoundError:
        key = Fernet.generate_key()
        descriptor, name = tempfile.mkstemp(prefix=".provider-fernet-", dir=SETTINGS_DIR)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(key)
            os.chmod(name, 0o600)
            os.replace(name, FERNET_KEY_PATH)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    return Fernet(key)


def encrypt_secret(value: str) -> str:
    """Encrypt a user secret (for example a saved database password) with the provider key."""
    return _fernet().encrypt(value.encode()).decode()


def decrypt_secret(token: str) -> str:
    """Raises RuntimeError when the token can't be read, e.g. after the encryption key changed."""
    try:
        return _fernet().decrypt(token.encode()).decode()
    except (InvalidToken, UnicodeDecodeError) as error:
        raise RuntimeError("Could not decrypt a saved secret. Check PROVIDER_ENCRYPTION_KEY.") from error


def model_max_tokens() -> int:
    """Output token limit for model calls.

    Without one, some provider SDKs fall back to a small default (4096) and cut
    structured output short, which surfaces as empty tool calls and failed runs.
    """
    try:
        return max(1024, int(os.getenv("GENERATION_MAX_TOKENS", "16384")))
    except ValueError:
        return 16384


def provider_key(provider: str, user_id: UUID | None = None, db: Session | None = None) -> str | None:
    if user_id is None or db is None:
        return None
    credential = db.get(UserProviderCredential, (user_id, provider))
    if not credential:
        return None
    try:
        return _fernet().decrypt(credential.encrypted_key.encode()).decode()
    except (InvalidToken, UnicodeDecodeError) as error:
        raise RuntimeError("Could not decrypt the saved provider key. Check PROVIDER_ENCRYPTION_KEY.") from error


def credential_source(provider: str, user_id: UUID | None = None, db: Session | None = None) -> str | None:
    if user_id is not None:
        return "user" if db is not None and db.get(UserProviderCredential, (user_id, provider)) else None
    return None


def save_provider_key(db: Session, user_id: UUID, provider: str, key: str) -> None:
    record = db.get(UserProviderCredential, (user_id, provider))
    encrypted_key = _fernet().encrypt(key.encode()).decode()
    if record:
        record.encrypted_key = encrypted_key
    else:
        db.add(UserProviderCredential(user_id=user_id, provider=provider, encrypted_key=encrypted_key))


def remove_provider_key(db: Session, user_id: UUID, provider: str) -> None:
    record = db.get(UserProviderCredential, (user_id, provider))
    if record:
        db.delete(record)
    for name in (f"endpoint:{provider}", f"options:{provider}"):
        preference = db.get(UserPreference, (user_id, name))
        if preference:
            db.delete(preference)


def has_credential(provider: str, user_id: UUID | None, db: Session) -> bool:
    """A saved connection; its key may be empty when a gateway authenticates by header."""
    return user_id is not None and db.get(UserProviderCredential, (user_id, provider)) is not None


def provider_headers(provider: str, user_id: UUID | None, db: Session) -> dict[str, str]:
    if user_id is None:
        return {}
    credential = db.get(UserProviderCredential, (user_id, provider))
    if not credential or not credential.encrypted_headers:
        return {}
    try:
        return json.loads(_fernet().decrypt(credential.encrypted_headers.encode()).decode())
    except (InvalidToken, UnicodeDecodeError, ValueError) as error:
        raise RuntimeError("Could not decrypt the saved provider headers. Check PROVIDER_ENCRYPTION_KEY.") from error


def save_provider_headers(db: Session, user_id: UUID, provider: str, headers: dict[str, str]) -> None:
    record = db.get(UserProviderCredential, (user_id, provider))
    if record:
        record.encrypted_headers = _fernet().encrypt(json.dumps(headers).encode()).decode() if headers else None


def provider_endpoint(provider: str, user_id: UUID | None, db: Session) -> str | None:
    record = db.get(UserPreference, (user_id, f"endpoint:{provider}")) if user_id is not None else None
    return record.value if record else None


def provider_options(provider: str, user_id: UUID | None, db: Session) -> dict[str, Any]:
    """Nonsecret connection options: apiVersion, timeout, maxRetries, temperature, topP."""
    record = db.get(UserPreference, (user_id, f"options:{provider}")) if user_id is not None else None
    try:
        options = json.loads(record.value) if record else {}
    except ValueError:
        options = {}
    return options if isinstance(options, dict) else {}


def provider_model_config(provider: dict[str, Any], **settings: Any):
    """The syda ModelConfig for a resolved provider (see resolve_provider)."""
    from syda.schemas import ModelConfig

    options = provider.get("options") or {}
    from .net_guard import guarded_transport

    # Every request connects only to an address the guard has vetted at connect time.
    extra: dict[str, Any] = {
        "api_key": provider.get("key") or None,
        "follow_redirects": False,
        "http_transport": guarded_transport,  # called with each SDK's httpx package
    }
    if provider.get("base_url"):
        extra["azure_endpoint" if provider["id"] == "azureopenai" else "base_url"] = provider["base_url"]
    if provider.get("headers"):
        extra["default_headers"] = provider["headers"]
    if provider["id"] == "azureopenai":
        extra["api_version"] = options.get("apiVersion") or DEFAULT_AZURE_API_VERSION
    if options.get("timeout"):
        extra["timeout"] = options["timeout"]
    if options.get("maxRetries") is not None:
        extra["max_retries"] = options["maxRetries"]
    for name, setting in (("temperature", "temperature"), ("topP", "top_p")):
        if options.get(name) is not None:
            settings.setdefault(setting, options[name])
    return ModelConfig(provider=provider["id"], model_name=provider["model"], extra_kwargs=extra, **settings)


def configured_providers(db: Session, user_id: UUID) -> dict[str, bool]:
    return {provider: has_credential(provider, user_id, db) for provider in PROVIDERS}


def _preference(db: Session, user_id: UUID | None, name: str) -> UserPreference | WorkspacePreference | None:
    if user_id is not None:
        return db.get(UserPreference, (user_id, name))
    # Keep no-user calls useful for internal tools that only use server settings.
    return db.get(WorkspacePreference, name)


def provider_preference(db: Session, user_id: UUID | None = None) -> str:
    preference = _preference(db, user_id, "provider")
    return preference.value if preference and preference.value in (*PROVIDERS, "automatic", "offline") else "automatic"


def resolve_provider(db: Session | None = None, user_id: UUID | None = None) -> dict[str, Any]:
    own_session = db is None
    if db is None:
        db = SessionLocal()
    try:
        preference = provider_preference(db, user_id)
        models = {
            name: (_preference(db, user_id, f"model:{name}") or WorkspacePreference(value=details["model"])).value
            for name, details in PROVIDERS.items()
        }
        configured = {
            name: has_credential(name, user_id, db)
            and bool(models[name])
            and (name not in URL_REQUIRED or bool(provider_endpoint(name, user_id, db)))
            for name in PROVIDERS
        }
        if preference == "offline":
            selected = "offline"
        elif preference in PROVIDERS and configured[preference]:
            selected = preference
        else:
            selected = next((name for name in PROVIDERS if configured[name]), "offline")
        if selected == "offline":
            return {"id": selected, "name": "Offline", "model": "Local schema synthesizer", "agent_model": None, "preference": preference, "configured": configured}
        model = models[selected]
        agent_prefix = "google" if selected == "gemini" else ("openai" if selected in ("grok", "openai_compatible", "azureopenai") else selected)
        return {
            "id": selected,
            "name": PROVIDERS[selected]["name"],
            "model": model,
            "agent_model": f"{agent_prefix}:{model}",
            "key": provider_key(selected, user_id, db),
            "headers": provider_headers(selected, user_id, db),
            "base_url": provider_endpoint(selected, user_id, db),
            "options": provider_options(selected, user_id, db),
            "preference": preference,
            "configured": configured,
        }
    finally:
        if own_session:
            db.close()


def adopt_legacy_shared_data(db: Session, user_id: UUID) -> None:
    """Assign pre-auth shared rows and settings to the first account, without losing them."""
    db.query(ScenarioRecord).filter(ScenarioRecord.user_id.is_(None)).update(
        {ScenarioRecord.user_id: user_id}, synchronize_session=False
    )
    db.query(JobRecord).filter(JobRecord.user_id.is_(None)).update(
        {JobRecord.user_id: user_id}, synchronize_session=False
    )
    for old_preference in db.query(WorkspacePreference).all():
        if not db.get(UserPreference, (user_id, old_preference.key)):
            db.add(UserPreference(user_id=user_id, key=old_preference.key, value=old_preference.value))

    legacy_keys: dict[str, str] = {}
    try:
        raw_keys = json.loads(LEGACY_KEYS_PATH.read_text())
        if isinstance(raw_keys, dict):
            legacy_keys = {name: value for name, value in raw_keys.items() if name in PROVIDERS and isinstance(value, str)}
    except (FileNotFoundError, ValueError, OSError):
        pass
    for provider, key in legacy_keys.items():
        if key and not db.get(UserProviderCredential, (user_id, provider)):
            db.add(UserProviderCredential(
                user_id=user_id,
                provider=provider,
                encrypted_key=_fernet().encrypt(key.encode()).decode(),
            ))
    db.query(WorkspacePreference).delete(synchronize_session=False)
    db.commit()
    if legacy_keys:
        LEGACY_KEYS_PATH.unlink(missing_ok=True)
