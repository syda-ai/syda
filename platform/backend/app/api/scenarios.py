import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, load_only

from .auth import require_authenticated
from .. import chat_drafts
from ..database import get_db
from ..models.entities import ChatConversation, ScenarioRecord
from ..models.scenario import ScenarioConfiguration
from ..models.user import User

router = APIRouter(prefix="/scenarios", tags=["Scenarios"])


def _apply_configuration(record: ScenarioRecord, scenario: ScenarioConfiguration) -> None:
    configuration = scenario.model_dump(by_alias=True)
    record.title = scenario.title
    record.description = scenario.description
    record.record_count = scenario.record_count
    record.secondary_metric = scenario.secondary_metric.model_dump()
    record.workflow = scenario.workflow
    record.rules = scenario.rules
    record.configuration = configuration


def _sync_conversations(
    db: Session, user: User, record: ScenarioRecord, conversation_id: str | None, draft_id: str | None = None,
) -> None:
    """Link the chat (and its draft) that saved this scenario, and give every linked chat the saved version.

    The chat agent then continues from edits made in the scenario editor instead of its own older draft.
    A chat can hold several scenarios: draft_id says which of them this saved scenario is.
    """
    if conversation_id:
        conversation = db.query(ChatConversation).filter(
            ChatConversation.id == conversation_id, ChatConversation.user_id == user.id
        ).first()
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        if draft_id and draft_id != chat_drafts.MAIN:
            chat_drafts.upsert(conversation, draft_id, record.configuration, scenario_id=record.id)
        else:
            conversation.scenario_id = record.id
            if conversation.scenario_drafts:
                chat_drafts.upsert(conversation, chat_drafts.MAIN, record.configuration, scenario_id=record.id)
        db.flush()
    # Chats with several scenarios: update the draft linked to this saved scenario.
    with_drafts = db.query(ChatConversation).options(
        load_only(ChatConversation.id, ChatConversation.scenario_drafts, ChatConversation.scenario_draft, ChatConversation.draft_version)
    ).filter(ChatConversation.user_id == user.id, ChatConversation.scenario_drafts.isnot(None)).all()
    for conversation in with_drafts:
        chat_drafts.update_linked(conversation, record.id, record.configuration)
    # Chats from before several scenarios link one scenario directly.
    linked = db.query(ChatConversation).filter(
        ChatConversation.scenario_id == record.id, ChatConversation.user_id == user.id
    ).all()
    for conversation in linked:
        if not conversation.scenario_drafts and conversation.scenario_draft != record.configuration:
            conversation.scenario_draft = record.configuration
            conversation.draft_version = (conversation.draft_version or 0) + 1


@router.get("")
def list_scenarios(db: Session = Depends(get_db), user: User = Depends(require_authenticated), limit: int = Query(100, ge=1, le=500)):
    records = db.query(ScenarioRecord).filter(ScenarioRecord.user_id == user.id).order_by(ScenarioRecord.updated_at.desc()).limit(limit).all()
    return [record.to_dict() for record in records]


@router.post("", status_code=201)
def create_scenario(
    scenario: ScenarioConfiguration,
    conversation_id: str | None = Query(None, alias="conversationId"),
    draft_id: str | None = Query(None, alias="draftId", max_length=40, pattern=r"^[A-Za-z0-9_-]+$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    record = ScenarioRecord(id=str(uuid.uuid4()), user_id=user.id)
    _apply_configuration(record, scenario)
    db.add(record)
    db.flush()
    _sync_conversations(db, user, record, conversation_id, draft_id)
    db.commit()
    db.refresh(record)
    return record.to_dict()


@router.get("/{scenario_id}")
def get_scenario(scenario_id: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    record = db.query(ScenarioRecord).filter(ScenarioRecord.id == scenario_id, ScenarioRecord.user_id == user.id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Scenario not found")
    return record.to_dict()


@router.put("/{scenario_id}")
def update_scenario(
    scenario_id: str,
    scenario: ScenarioConfiguration,
    conversation_id: str | None = Query(None, alias="conversationId"),
    draft_id: str | None = Query(None, alias="draftId", max_length=40, pattern=r"^[A-Za-z0-9_-]+$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    record = db.query(ScenarioRecord).filter(ScenarioRecord.id == scenario_id, ScenarioRecord.user_id == user.id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Scenario not found")
    _apply_configuration(record, scenario)
    _sync_conversations(db, user, record, conversation_id, draft_id)
    db.commit()
    db.refresh(record)
    return record.to_dict()


@router.delete("/{scenario_id}", status_code=204)
def delete_scenario(scenario_id: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    record = db.query(ScenarioRecord).filter(ScenarioRecord.id == scenario_id, ScenarioRecord.user_id == user.id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Scenario not found")
    db.delete(record)
    db.commit()
