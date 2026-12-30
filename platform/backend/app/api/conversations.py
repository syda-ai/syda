"""Per-user conversation history for AI-assisted scenario design."""

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from .agent import is_answering
from .auth import require_authenticated
from .. import chat_drafts, chat_names
from ..database import get_db
from ..models.entities import ChatConversation, utcnow
from ..models.scenario import ScenarioConfiguration
from ..models.user import User

router = APIRouter(prefix="/conversations", tags=["Conversations"])

# During a deploy the old API process can still be finishing a reply that this one doesn't
# know about, so a chat changed this recently still counts as being answered.
ANSWERING_ELSEWHERE_FOR = timedelta(minutes=5)


class ConversationCreate(BaseModel):
    title: str = Field(min_length=1, max_length=160)


MAX_SCHEMA_SOURCE_BYTES = 2_000_000


class SchemaSource(BaseModel):
    """Table structure attached in the chat box (a saved connection or pasted DDL)."""

    name: str = Field(min_length=1, max_length=160)
    schemas: dict[str, dict[str, Any]] = Field(max_length=200)
    # The saved connection the tables came from; absent for pasted DDL and older chats.
    profile_id: str | None = Field(default=None, alias="profileId", max_length=64)

    model_config = {"populate_by_name": True}


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=160)
    messages: list[dict[str, Any]] | None = None
    runs: list[dict[str, Any]] | None = None
    scenario_draft: ScenarioConfiguration | None = Field(default=None, alias="scenarioDraft")
    # Sent as null to detach the tables; left out to keep them.
    schema_source: SchemaSource | None = Field(default=None, alias="schemaSource")


def _owned_conversation(db: Session, conversation_id: str, user: User) -> ChatConversation:
    conversation = (
        db.query(ChatConversation)
        .filter(
            ChatConversation.id == conversation_id,
            ChatConversation.user_id == user.id,
        )
        .first()
    )
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@router.get("")
def list_conversations(
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
    limit: int = Query(50, ge=1, le=100),
):
    conversations = (
        db.query(ChatConversation)
        .filter(ChatConversation.user_id == user.id)
        .order_by(ChatConversation.updated_at.desc())
        .limit(limit)
        .all()
    )
    started = chat_names.started_when_shared(db, user.id)
    return [
        {**conversation.to_dict(include_content=False), "startedAt": started.get(conversation.id)}
        for conversation in conversations
    ]


@router.post("", status_code=201)
def create_conversation(
    request: ConversationCreate,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    conversation = ChatConversation(
        id=str(uuid.uuid4()),
        user_id=user.id,
        title=request.title.strip() or "New conversation",
        messages=[],
        runs=[],
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation.to_dict()


@router.get("/{conversation_id}")
def get_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    record = _owned_conversation(db, conversation_id, user)
    conversation = record.to_dict()
    # Whether a reply to the last message may still come: this process is writing one, or the
    # chat changed so recently that another process (an older version mid-deploy) may be.
    updated = record.updated_at.replace(tzinfo=None) if record.updated_at else None
    recent = updated is not None and utcnow().replace(tzinfo=None) - updated < ANSWERING_ELSEWHERE_FOR
    conversation["answering"] = is_answering(conversation_id) or recent
    return conversation


@router.put("/{conversation_id}")
def update_conversation(
    conversation_id: str,
    request: ConversationUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    conversation = _owned_conversation(db, conversation_id, user)
    if request.title is not None:
        conversation.title = request.title.strip() or conversation.title
    if request.messages is not None:
        conversation.messages = request.messages
    if request.runs is not None:
        conversation.runs = request.runs
    if "scenario_draft" in request.model_fields_set and request.scenario_draft is not None:
        draft = request.scenario_draft.model_dump(by_alias=True)
        if conversation.scenario_draft != draft:
            conversation.scenario_draft = draft
            conversation.draft_version = (conversation.draft_version or 0) + 1
    if "schema_source" in request.model_fields_set:
        source = request.schema_source.model_dump(by_alias=True, exclude_none=True) if request.schema_source else None
        if source and len(json.dumps(source)) > MAX_SCHEMA_SOURCE_BYTES:
            raise HTTPException(status_code=413, detail="These tables are too large to keep with the chat. Attach fewer tables.")
        conversation.schema_source = source
    if request.model_fields_set <= {"title"}:
        # A rename is no activity: keep the time (and so the place in the list), past the column's onupdate.
        flag_modified(conversation, "updated_at")
    else:
        conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conversation)
    return conversation.to_dict(include_content=False)


@router.put("/{conversation_id}/drafts/{draft_id}")
def replace_draft(
    conversation_id: str,
    draft_id: str,
    scenario: ScenarioConfiguration,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Replace one of the chat's scenarios, e.g. to undo the evaluation changes the agent made."""
    conversation = _owned_conversation(db, conversation_id, user)
    if not any(entry["draftId"] == draft_id for entry in chat_drafts.stored(conversation)):
        raise HTTPException(status_code=404, detail="This chat has no such scenario")
    chat_drafts.save(db, conversation, draft_id, scenario.model_dump(by_alias=True))
    conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"draftId": draft_id, "scenario": scenario.model_dump(by_alias=True)}


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    conversation = _owned_conversation(db, conversation_id, user)
    db.delete(conversation)
    db.commit()
