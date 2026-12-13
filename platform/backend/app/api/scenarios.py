import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from .auth import require_authenticated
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


def _sync_conversations(db: Session, user: User, record: ScenarioRecord, conversation_id: str | None) -> None:
    """Link the chat that saved this scenario, and give every linked chat the saved version.

    The chat agent then continues from edits made in the scenario editor instead of its own older draft.
    """
    if conversation_id:
        conversation = db.query(ChatConversation).filter(
            ChatConversation.id == conversation_id, ChatConversation.user_id == user.id
        ).first()
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        conversation.scenario_id = record.id
        db.flush()
    linked = db.query(ChatConversation).filter(
        ChatConversation.scenario_id == record.id, ChatConversation.user_id == user.id
    ).all()
    for conversation in linked:
        if conversation.scenario_draft != record.configuration:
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
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    record = ScenarioRecord(id=str(uuid.uuid4()), user_id=user.id)
    _apply_configuration(record, scenario)
    db.add(record)
    db.flush()
    _sync_conversations(db, user, record, conversation_id)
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
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    record = db.query(ScenarioRecord).filter(ScenarioRecord.id == scenario_id, ScenarioRecord.user_id == user.id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Scenario not found")
    _apply_configuration(record, scenario)
    _sync_conversations(db, user, record, conversation_id)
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
