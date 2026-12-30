"""Personal access tokens for the Studio API (/api/v1).

People create and revoke tokens in the app (signed in with the session cookie),
under /api/settings/tokens. A token is shown once; only its SHA-256 is stored.
The /api/v1 routes accept a token as `Authorization: Bearer syda_pat_...`, and
only those routes do: the app's own endpoints keep the session cookie, and a
token can't create or list tokens.
"""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ..database import get_db
from ..models.entities import ApiToken
from ..models.user import User

TOKEN_PREFIX = "syda_pat_"
SCOPES = ("read", "edit", "run", "export")
MAX_TOKENS_PER_USER = 25
# last_used_at is written at most this often per token, not on every request.
LAST_USED_RESOLUTION = timedelta(minutes=1)

router = APIRouter(prefix="/settings/tokens", tags=["API tokens"])


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _aware(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


class TokenCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    scopes: list[Literal["read", "edit", "run", "export"]] = Field(default_factory=lambda: ["read", "run"], min_length=1)
    # None: the token doesn't expire.
    expires_in_days: int | None = Field(default=90, alias="expiresInDays", ge=1, le=366)

    model_config = {"populate_by_name": True}

    @field_validator("name")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Give the token a name.")
        return value

    @field_validator("scopes")
    @classmethod
    def _with_read(cls, value: list[str]) -> list[str]:
        # Running or exporting is no use without seeing the run, so read always comes along.
        return [scope for scope in SCOPES if scope in {*value, "read"}]


def _active(db: Session, user: User):
    now = datetime.now(timezone.utc)
    rows = db.query(ApiToken).filter(ApiToken.user_id == user.id, ApiToken.revoked_at.is_(None)).order_by(ApiToken.created_at.desc()).all()
    return [row for row in rows if not row.expires_at or _aware(row.expires_at) > now]


def _cookie_user(request: Request) -> User:
    # Set by require_authenticated, which these routes are mounted behind (session cookie only).
    return request.state.current_user


@router.get("")
def list_tokens(db: Session = Depends(get_db), user: User = Depends(_cookie_user)):
    return [row.to_dict() for row in _active(db, user)]


@router.post("", status_code=201)
def create_token(body: TokenCreate, db: Session = Depends(get_db), user: User = Depends(_cookie_user)):
    if len(_active(db, user)) >= MAX_TOKENS_PER_USER:
        raise HTTPException(409, f"You have {MAX_TOKENS_PER_USER} tokens. Revoke one you no longer use first.")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    row = ApiToken(
        user_id=user.id, name=body.name, token_hash=hash_token(token), prefix=token[: len(TOKEN_PREFIX) + 4],
        scopes=body.scopes,
        expires_at=datetime.now(timezone.utc) + timedelta(days=body.expires_in_days) if body.expires_in_days else None,
    )
    db.add(row)
    db.commit()
    # The only time the token itself is sent.
    return {**row.to_dict(), "token": token}


@router.delete("/{token_id}", status_code=204)
def revoke_token(token_id: str, db: Session = Depends(get_db), user: User = Depends(_cookie_user)):
    row = db.get(ApiToken, token_id)
    if not row or row.user_id != user.id or row.revoked_at is not None:
        raise HTTPException(404, "Token not found")
    row.revoked_at = datetime.now(timezone.utc)
    db.commit()


SCOPE_WORDS = {"read": "read scenarios and runs", "edit": "create, change or delete scenarios",
               "run": "start runs, draft scenarios with AI or test writes", "export": "write into databases"}


def token_user(scope: str):
    """A dependency for /api/v1 routes: the account of a valid bearer token that has `scope`."""
    if scope not in SCOPES:
        raise ValueError(scope)

    def dependency(request: Request, db: Session = Depends(get_db)) -> User:
        header = request.headers.get("authorization", "")
        kind, _, token = header.partition(" ")
        token = token.strip()
        if kind.lower() != "bearer" or not token.startswith(TOKEN_PREFIX):
            raise HTTPException(401, "Send a Studio API token: Authorization: Bearer syda_pat_…. Create one under Connections → API tokens.",
                                headers={"WWW-Authenticate": "Bearer"})
        row = db.query(ApiToken).filter(ApiToken.token_hash == hash_token(token)).first()
        now = datetime.now(timezone.utc)
        if not row or row.revoked_at is not None or (row.expires_at and _aware(row.expires_at) <= now):
            raise HTTPException(401, "This token is not valid: it was revoked, it expired, or it was never issued.",
                                headers={"WWW-Authenticate": "Bearer"})
        user = db.get(User, row.user_id)
        if not user or not user.is_active:
            raise HTTPException(401, "This token's account is not active.", headers={"WWW-Authenticate": "Bearer"})
        if scope not in (row.scopes or []):
            raise HTTPException(403, f"This token can't {SCOPE_WORDS[scope]}. Create a token with {scope} access.")
        if not row.last_used_at or now - _aware(row.last_used_at) >= LAST_USED_RESOLUTION:
            row.last_used_at = now
            db.commit()
        request.state.current_user = user
        request.state.token_scopes = list(row.scopes or [])
        return user

    return dependency
