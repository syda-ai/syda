import uuid
from typing import Any, Optional
from datetime import datetime, timezone
from sqlalchemy import Boolean, String, Integer, Text, JSON, DateTime, ForeignKey, Uuid, false
from sqlalchemy.orm import Mapped, mapped_column
from ..database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(value: datetime | None) -> str | None:
    """A stored time with its UTC offset; the columns drop it, and browsers read a bare time as local."""
    if value is None:
        return None
    return (value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value).isoformat()


class JobRecord(Base):
    """Stores synthetic data generation job executions and evaluation states."""

    __tablename__ = "generation_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), default="generating", index=True)
    scenario_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    current_stage: Mapped[str] = mapped_column(String(255), default="Initializing")
    scenario: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    stats: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    download_url: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    provider_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    attempt_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    output_attempt: Mapped[str | None] = mapped_column(String(36), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_dispatch_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # A small sample made from the scenario editor; kept out of the run history and chats.
    preview: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())

    def to_dict(self):
        return {
            "jobId": self.id,
            "status": self.status,
            "scenarioId": self.scenario_id,
            "progress": self.progress,
            "currentStage": self.current_stage,
            "scenario": self.scenario,
            "stats": self.stats,
            "downloadUrl": self.download_url,
            "preview": bool(self.preview),
            "createdAt": utc_iso(self.created_at),
            "updatedAt": utc_iso(self.updated_at),
        }


class ScenarioRecord(Base):
    """Stores saved scenario configurations and templates."""

    __tablename__ = "scenarios"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    record_count: Mapped[int] = mapped_column(Integer, default=10000)
    secondary_metric: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    workflow: Mapped[Any] = mapped_column(JSON, nullable=False)
    rules: Mapped[Any] = mapped_column(JSON, nullable=False)
    configuration: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # The chat it was designed in, so a chat's scenarios can be listed together. The chat may be deleted later.
    conversation_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    def apply(self, configuration: dict[str, Any]) -> None:
        """Take every value from a scenario configuration (by alias, as the API sends it)."""
        self.title = configuration["title"]
        self.description = configuration["description"]
        self.record_count = configuration["recordCount"]
        self.secondary_metric = configuration["secondaryMetric"]
        self.workflow = configuration["workflow"]
        self.rules = configuration["rules"]
        self.configuration = configuration

    def to_dict(self):
        configuration = self.configuration or {
            "title": self.title,
            "description": self.description,
            "recordCount": self.record_count,
            "secondaryMetric": self.secondary_metric or {"label": "", "value": ""},
            "workflow": self.workflow,
            "rules": self.rules,
        }
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "recordCount": self.record_count,
            "secondaryMetric": self.secondary_metric,
            "workflow": self.workflow,
            "rules": self.rules,
            "configuration": configuration,
            "createdAt": utc_iso(self.created_at),
            "updatedAt": utc_iso(self.updated_at),
        }


class WorkspacePreference(Base):
    """Legacy global preferences retained only for one-time account migration."""

    __tablename__ = "workspace_preferences"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(255), nullable=False)


class UserPreference(Base):
    """Nonsecret settings owned by one authenticated user."""

    __tablename__ = "user_preferences"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), primary_key=True)
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(String(255), nullable=False)


class UserProviderCredential(Base):
    """Encrypted provider credential owned by one authenticated user."""

    __tablename__ = "user_provider_credentials"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), primary_key=True)
    provider: Mapped[str] = mapped_column(String(40), primary_key=True)
    encrypted_key: Mapped[str] = mapped_column(Text, nullable=False)
    # JSON {name: value} of extra request headers (gateway auth or routing), encrypted like the key.
    encrypted_headers: Mapped[str | None] = mapped_column(Text, nullable=True)


class ChatConversation(Base):
    """A user's saved AI-assisted scenario design conversation."""

    __tablename__ = "chat_conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()), index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(160), nullable=False, default="New conversation")
    messages: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    runs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    scenario_draft: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Every scenario in the chat: [{draftId, scenarioId, scenario}], most recently changed last.
    scenario_drafts: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON, nullable=True)
    draft_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # The saved scenario this chat designs; editor saves flow back into scenario_draft.
    scenario_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    # Database tables attached in the chat box ({name, schemas}; structure and metadata, example values only if the connection opts in), kept across reloads.
    schema_source: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow, index=True)

    def to_dict(self, include_content: bool = True):
        payload: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "scenarioId": self.scenario_id,
            "createdAt": utc_iso(self.created_at),
            "updatedAt": utc_iso(self.updated_at),
            "messageCount": len(self.messages) if isinstance(self.messages, (list, tuple)) else 0,
        }
        if include_content:
            payload["messages"] = self.messages or []
            payload["runs"] = self.runs or []
            payload["scenarioDraft"] = self.scenario_draft
            payload["scenarioDrafts"] = self.scenario_drafts or []
            payload["draftVersion"] = self.draft_version or 0
            payload["schemaSource"] = self.schema_source
        return payload


class ConnectionProfile(Base):
    """A user's saved database connection. The password, when saved, is encrypted and never returned."""

    __tablename__ = "connection_profiles"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    dialect: Mapped[str] = mapped_column(String(20), nullable=False)
    host: Mapped[str] = mapped_column(String(255), nullable=False)
    port: Mapped[int] = mapped_column(Integer, nullable=False)
    database: Mapped[str] = mapped_column(String(128), nullable=False)
    username: Mapped[str] = mapped_column(String(128), nullable=False)
    encrypted_password: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Off by default: reading example values reads data, not only structure.
    example_values: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "dialect": self.dialect, "host": self.host,
            "port": self.port, "database": self.database, "username": self.username,
            "hasPassword": bool(self.encrypted_password),
            "exampleValues": bool(self.example_values),
            "updatedAt": utc_iso(self.updated_at),
        }


class InviteCode(Base):
    """A sign-up invitation. Only the SHA-256 of the code is stored."""

    __tablename__ = "invite_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    max_uses: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    uses: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    note: Mapped[str] = mapped_column(String(200), nullable=False, default="", server_default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    revoked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())


class EmailSignInCode(Base):
    """A one-time sign-in code sent by email. Only an HMAC of the code is stored.

    Rows are kept for a day after they are created so the per-address and
    server-wide send limits can count them, then removed.
    """

    __tablename__ = "email_sign_in_codes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False, index=True)
    code_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ApiToken(Base):
    """A personal access token for the Studio API (/api/v1). Only the SHA-256 of the token is stored.

    Scopes say what it may do: read (scenarios, runs, results), run (start and
    cancel runs, test writes to a database) and export (write runs into a
    database for real).
    """

    __tablename__ = "api_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), ForeignKey("user.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    # The start of the token, shown in lists so people can tell their tokens apart.
    prefix: Mapped[str] = mapped_column(String(20), nullable=False)
    scopes: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "prefix": self.prefix, "scopes": list(self.scopes or []),
            "createdAt": utc_iso(self.created_at), "expiresAt": utc_iso(self.expires_at),
            "lastUsedAt": utc_iso(self.last_used_at),
        }
