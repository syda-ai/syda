import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, load_only

from .auth import require_authenticated
from .. import chat_drafts, chat_names
from ..database import get_db
from ..models.entities import ChatConversation, JobRecord, ScenarioRecord, utc_iso
from ..models.scenario import ScenarioConfiguration
from ..models.user import User

router = APIRouter(prefix="/scenarios", tags=["Scenarios"])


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
        record.conversation_id = record.conversation_id or conversation.id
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
    runs = _run_summaries(db, user)
    chat_ids = {record.conversation_id for record in records} - {None}
    chats = dict(db.query(ChatConversation.id, ChatConversation.title).filter(
        ChatConversation.user_id == user.id, ChatConversation.id.in_(chat_ids)
    ).all()) if chat_ids else {}
    started = chat_names.started_when_shared(db, user.id) if chats else {}
    return [{
        **record.to_dict(),
        "chat": {
            "id": record.conversation_id, "title": chats[record.conversation_id], "startedAt": started.get(record.conversation_id),
        } if record.conversation_id in chats else None,
        **runs.get(record.id, {"runCount": 0, "lastRun": None}),
    } for record in records]


def _run_summaries(db: Session, user: User) -> dict[str, dict[str, Any]]:
    """Per saved scenario: how many runs it has and the latest one, with just enough of its result for a status."""
    rows = db.query(JobRecord.id, JobRecord.scenario_id, JobRecord.status, JobRecord.progress, JobRecord.created_at).filter(
        JobRecord.user_id == user.id, JobRecord.preview.is_(False), JobRecord.scenario_id.isnot(None)
    ).order_by(JobRecord.created_at.desc()).all()
    summaries: dict[str, dict[str, Any]] = {}
    for row in rows:
        summary = summaries.setdefault(row.scenario_id, {"runCount": 0, "lastRun": {
            "jobId": row.id, "status": row.status, "progress": row.progress, "stats": None,
            "createdAt": utc_iso(row.created_at),
        }})
        summary["runCount"] += 1
    latest = {summary["lastRun"]["jobId"]: summary["lastRun"] for summary in summaries.values()}
    if latest:
        for job_id, stats in db.query(JobRecord.id, JobRecord.stats).filter(JobRecord.id.in_(latest)).all():
            if isinstance(stats, dict):
                latest[job_id]["stats"] = {
                    "evaluationResult": stats.get("evaluationResult"),
                    "evaluationMetrics": [
                        {"status": metric.get("status"), "mustPass": metric.get("mustPass")}
                        for metric in stats.get("evaluationMetrics") or []
                    ],
                }
    return summaries


@router.post("", status_code=201)
def create_scenario(
    scenario: ScenarioConfiguration,
    conversation_id: str | None = Query(None, alias="conversationId"),
    draft_id: str | None = Query(None, alias="draftId", max_length=40, pattern=r"^[A-Za-z0-9_-]+$"),
    job_id: Annotated[str | None, Query(alias="jobId", max_length=36)] = None,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Save a scenario. A chat's draft that is already saved is updated, not copied.

    ``jobId``: the run this scenario is saved from, which then belongs to it.
    """
    record = None
    if conversation_id:
        conversation = db.query(ChatConversation).filter(
            ChatConversation.id == conversation_id, ChatConversation.user_id == user.id
        ).first()
        if conversation is not None:
            _, record = chat_drafts.linked_scenario(db, conversation, draft_id or chat_drafts.MAIN)
    job = None
    if job_id:
        job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
    record = record or ScenarioRecord(id=str(uuid.uuid4()), user_id=user.id)
    if job is not None:
        job.scenario_id = record.id
    record.apply(scenario.model_dump(by_alias=True))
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
    record.apply(scenario.model_dump(by_alias=True))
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
