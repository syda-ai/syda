"""Chats may share a name; these tell them apart by when each was started."""
from __future__ import annotations

from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session

from .models.entities import ChatConversation, utc_iso


def started_when_shared(db: Session, user_id: Any) -> dict[str, str | None]:
    """Start time of each of the user's chats whose name another of their chats also has."""
    name = func.lower(ChatConversation.title)
    shared = db.query(name).filter(ChatConversation.user_id == user_id).group_by(name).having(func.count() > 1)
    rows = db.query(ChatConversation.id, ChatConversation.created_at).filter(
        ChatConversation.user_id == user_id, name.in_(shared.scalar_subquery())
    ).all()
    return {chat_id: utc_iso(created_at) for chat_id, created_at in rows}
