"""Sign-up policy: open, invite-only, or closed (SYDA_REGISTRATION_MODE)."""

import hashlib
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import or_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from .models.entities import InviteCode

logger = logging.getLogger(__name__)
MODES = ("open", "invite", "closed")


def registration_mode() -> str:
    mode = os.getenv("SYDA_REGISTRATION_MODE", "open").strip().lower()
    if mode not in MODES:
        logger.warning("Unknown SYDA_REGISTRATION_MODE; sign-up is closed until it is open, invite or closed.")
        return "closed"
    return mode


def hash_code(code: str) -> str:
    return hashlib.sha256(code.strip().encode()).hexdigest()


def create_invite(db: Session, uses: int = 1, expires_days: float | None = None, note: str = "") -> tuple[InviteCode, str]:
    """Store a new invite and return it with its plaintext code, which is never stored."""
    if uses < 1:
        raise ValueError("An invite needs at least one use.")
    code = secrets.token_urlsafe(18)
    invite = InviteCode(
        code_hash=hash_code(code),
        max_uses=uses,
        expires_at=datetime.now(timezone.utc) + timedelta(days=expires_days) if expires_days else None,
        note=note[:200],
    )
    db.add(invite)
    db.commit()
    db.refresh(invite)
    return invite, code


async def consume_invite(session: AsyncSession, code: str) -> bool:
    """Use up one use of ``code`` inside the caller's open transaction.

    A single conditional UPDATE checks and increments together, so concurrent
    sign-ups can't overuse a code. Nothing is committed here: the caller
    commits with the new account, or rolls back and the use is returned.
    """
    result = await session.execute(
        update(InviteCode)
        .where(
            InviteCode.code_hash == hash_code(code),
            InviteCode.revoked.is_(False),
            InviteCode.uses < InviteCode.max_uses,
            or_(InviteCode.expires_at.is_(None), InviteCode.expires_at > datetime.now(timezone.utc)),
        )
        .values(uses=InviteCode.uses + 1)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount == 1
