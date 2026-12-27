import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, TypeGuard

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from .auth import require_authenticated
from .. import chat_drafts, chat_uploads
from ..limits import check_chat_rate
from ..database import SessionLocal, get_db
from ..job_queue import DATA_DIR, output_directory
from ..models.entities import ChatConversation, JobRecord
from ..models.scenario import ChatRequest, ChatResponse, ScenarioConfiguration
from ..models.user import User
from ..agents.scenario_agent import compile_scenario_agent, draft_check
from ..provider_settings import resolve_provider
from ..template_import import MAX_UPLOAD_BYTES, TemplateImportError, save_form
from .settings import vetted_provider_endpoint

router = APIRouter(prefix="/agent", tags=["Agent"])
logger = logging.getLogger(__name__)
CHAT_HEARTBEAT_SECONDS = 15
# Keep background work alive after its HTTP stream disconnects. Tasks are removed
# on completion; navigating away must not cancel draft persistence.
_compilation_tasks: set[asyncio.Task] = set()
# Chats this process is writing a reply for, by conversation id. After a restart it is
# empty, so a chat whose last message got no reply can say so instead of waiting forever.
_answering: dict[str, int] = {}


def is_answering(conversation_id: str) -> bool:
    return _answering.get(conversation_id, 0) > 0


def _compilation_finished(task: asyncio.Task) -> None:
    _compilation_tasks.discard(task)
    conversation_id = getattr(task, "conversation_id", None)
    if conversation_id and _answering.get(conversation_id, 0) > 1:
        _answering[conversation_id] -= 1
    elif conversation_id:
        _answering.pop(conversation_id, None)
    if not task.cancelled() and task.exception() is not None:
        logger.error("Background scenario compilation failed", exc_info=task.exception())

def chat_rate_limit(user: User = Depends(require_authenticated)) -> None:
    """Per-user rate limit for model-backed chat requests."""
    check_chat_rate(user.id)


class ChatStreamRequest(BaseModel):
    """The AI SDK UIMessage request shape sent by useChat or standard chat clients."""

    messages: list[dict[str, Any]] = Field(default_factory=list)
    prompt: str | None = None
    message: str | dict[str, Any] | None = None
    id: str | None = None
    chatId: str | None = None
    conversationId: str | None = None


def _message_text(message: dict[str, Any]) -> str:
    # 1. Check parts (UIMessage format)
    parts = message.get("parts", [])
    if isinstance(parts, list):
        parts_text = "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
        if parts_text.strip():
            return str(parts_text.strip())

    # 2. Check content (string or list of dicts)
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    elif isinstance(content, list):
        list_text = "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        )
        if list_text.strip():
            return str(list_text.strip())

    # 3. Check direct text field
    text = message.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()

    # 4. Check prompt, value, or message field inside message
    for key in ("value", "prompt", "message"):
        val = message.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    return ""


def _latest_scenario(messages: list[dict[str, Any]]) -> ScenarioConfiguration | None:
    for message in reversed(messages):
        for part in reversed(message.get("parts", [])):
            if isinstance(part, dict) and part.get("type") == "data-scenario" and isinstance(part.get("data"), dict):
                try:
                    scenario = ScenarioConfiguration.model_validate(part["data"])
                    # Old chat turns may contain an incomplete artifact (for
                    # example, one created in response to "hello"). Never
                    # let that become the active draft for future turns.
                    if (
                        len(scenario.workflow) >= 2
                        and bool(scenario.rules)
                        and bool(scenario.schemas)
                        and all(isinstance(table, dict) and bool(table) for table in scenario.schemas.values())
                    ):
                        return scenario
                except Exception:
                    pass
        for key in ("scenario", "data"):
            data = message.get(key)
            if isinstance(data, dict):
                try:
                    scenario = ScenarioConfiguration.model_validate(data)
                    if (
                        len(scenario.workflow) >= 2
                        and bool(scenario.rules)
                        and bool(scenario.schemas)
                        and all(isinstance(table, dict) and bool(table) for table in scenario.schemas.values())
                    ):
                        return scenario
                except Exception:
                    pass
    return None


def _scenario_is_valid_draft(scenario: ScenarioConfiguration | None) -> TypeGuard[ScenarioConfiguration]:
    return bool(
        scenario
        and len(scenario.workflow) >= 2
        and scenario.rules
        and scenario.schemas
        and all(isinstance(table, dict) and table for table in scenario.schemas.values())
    )


def _latest_job(db: Session, conversation: ChatConversation, user_id: Any) -> JobRecord | None:
    """The conversation's newest completed run that still has its files."""
    for run in reversed(conversation.runs or []):
        job_id = run.get("jobId") if isinstance(run, dict) else None
        if not isinstance(job_id, str):
            continue
        job = (
            db.query(JobRecord)
            .filter(JobRecord.id == job_id, JobRecord.user_id == user_id, JobRecord.status == "complete")
            .first()
        )
        if job and any(output_directory(job, DATA_DIR).glob("*.csv")):
            return job
    return None


def _export_tester(conversation: ChatConversation, user_id: Any) -> tuple[str, Any] | None:
    """(database name, test function) when the chat has a saved connection and a finished run.

    The function test-writes the newest run into that connection inside a
    transaction and rolls it back: the database's own rules are checked and
    nothing changes. On failure it adds the current rules of the tables the
    database named, read from the database, so the scenario can be fixed.
    """
    import re
    from types import SimpleNamespace
    from sqlalchemy import inspect as sa_inspect
    from . import connections

    source = conversation.schema_source or {}
    profile_id = source.get("profileId") if isinstance(source, dict) else None
    if not profile_id:
        return None
    try:
        profile_uuid = uuid.UUID(str(profile_id))
    except ValueError:
        return None
    owner = SimpleNamespace(id=user_id)
    conversation_id = conversation.id
    # Only the tables the database has: helper tables of the scenario stay out.
    database_tables = list((source.get("schemas") or {}).keys())

    def test_export(mode: str) -> dict[str, Any]:
        with SessionLocal() as session:
            chat = session.get(ChatConversation, conversation_id)
            job = _latest_job(session, chat, user_id) if chat else None
            if job is None:
                return {"ok": False, "reason": "This chat has no finished run with files to test."}
            try:
                target = connections.saved_target(session, owner, profile_uuid)
                data = connections.run_tables(job, database_tables or None)
            except HTTPException as error:
                return {"ok": False, "reason": error.detail}
        try:
            result = connections.write_run(target, data, mode, dry_run=True)
            left_out = sorted(set(connections.run_tables(job)) - set(data)) if database_tables else []
            return {"ok": True, "runId": job.id, "tables": result["tablesExported"], "rows": result["totalRows"],
                    "notTested": result["notTested"], "leftOut": left_out,
                    "changed": "nothing: the test write was rolled back"}
        except HTTPException as error:
            reason = str(error.detail)
            named = [t for t in re.findall(r'(?:table|relation) "([^"]+)"', reason) if t in data]
            rules: dict[str, Any] = {}
            if named:
                engine = None
                try:
                    engine = connections.connection_engine(target)
                    tables = sorted(set(named))
                    rules = connections.DatabaseSchemaLoader(engine).load_schemas(tables)
                    # CHECK rules as the database states them: Syda turns only lists and
                    # ranges into field rules, so patterns and formulas show up here.
                    inspector = sa_inspect(engine)
                    for table in tables:
                        checks = [{"name": c.get("name"), "rule": c.get("sqltext")} for c in inspector.get_check_constraints(table)]
                        if checks:
                            rules.setdefault(table, {})["__check_rules__"] = checks
                except Exception:
                    rules = {}
                finally:
                    if engine is not None:
                        engine.dispose()
            return {"ok": False, "runId": job.id, "reason": reason, "databaseRules": rules}

    return str(source.get("name") or "the attached database"), test_export


def _latest_dataset_dir(db: Session, conversation: ChatConversation, user_id: Any) -> str | None:
    """Output folder of the conversation's newest completed run, for dataset Q&A."""
    for run in reversed(conversation.runs or []):
        job_id = run.get("jobId") if isinstance(run, dict) else None
        if not isinstance(job_id, str):
            continue
        job = (
            db.query(JobRecord)
            .filter(JobRecord.id == job_id, JobRecord.user_id == user_id, JobRecord.status == "complete")
            .first()
        )
        if job:
            directory = output_directory(job, DATA_DIR)
            if any(directory.glob("*.csv")):
                return str(directory)
    return None


def _shown_drafts(response: Any, active_draft_id: str | None) -> list[tuple[str, ScenarioConfiguration]]:
    """The drafts a reply shows, by draft id: those created or changed this turn, or the re-shown active one."""
    if response.scenarios:
        return [(draft.draft_id, draft.scenario) for draft in response.scenarios]
    if response.scenario is not None:
        # A reply without tool changes (or without an AI model) shows or replaces the active draft.
        return [(active_draft_id or chat_drafts.new_draft_id(), response.scenario)]
    return []


def _scenario_links(saved: dict[str, str]) -> dict[str, Any]:
    """Message metadata naming each draft's saved scenario, in the shape the chat page stores."""
    links: dict[str, Any] = {"scenarioIds": saved}
    if chat_drafts.MAIN in saved:
        links["scenarioId"] = saved[chat_drafts.MAIN]
    return links


def _scenario_parts(response: Any, active_draft_id: str | None) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    changed = getattr(response, "evaluation_changes", None) or {}
    for draft_id, scenario in _shown_drafts(response, active_draft_id):
        parts.append({"type": "data-scenario", "id": chat_drafts.part_id(draft_id), "data": scenario.model_dump(by_alias=True)})
        if draft_id in changed:
            # What the turn changed in the scenario's evaluations, and how to undo it.
            parts.append({
                "type": "data-evaluation-changes",
                "id": f"evaluation-changes-{draft_id}",
                "data": {"draftId": draft_id, **changed[draft_id]},
            })
    if response.shortlist:
        parts.append({
            "type": "data-shortlist",
            "id": "shortlist",
            "data": {"ideas": [idea.model_dump() for idea in response.shortlist]},
        })
    return parts


def _sse(chunk: dict[str, Any]) -> str:
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


@router.post("/uploads", dependencies=[Depends(chat_rate_limit)])
async def upload_template(
    file: UploadFile = File(..., description="A sample document: PDF (flat or fillable form), JPEG/PNG photo, Word .docx or HTML"),
    user: User = Depends(require_authenticated),
):
    """Keep a document template attached to a chat message, for the chat's AI to use."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        return await run_in_threadpool(chat_uploads.save, user.id, data, file.filename or "template")
    except TemplateImportError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


@router.get("/uploads/{upload_id}")
def download_template(upload_id: str, user: User = Depends(require_authenticated)):
    found = chat_uploads.load(user.id, upload_id)
    if found is None:
        raise HTTPException(status_code=404, detail="This attachment is no longer kept.")
    # Served as a download only: an uploaded HTML file must not run on Studio's origin.
    return Response(found[1], media_type="application/octet-stream", headers={
        "Content-Disposition": f'attachment; filename="{upload_id}"',
        "X-Content-Type-Options": "nosniff",
    })


@router.post("/chat", dependencies=[Depends(chat_rate_limit)])
async def chat_with_agent(
    req: ChatStreamRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Stream typed UIMessage chunks that AI SDK's useChat can consume."""
    messages = list(req.messages)

    if not messages:
        if req.prompt:
            messages = [{"role": "user", "content": req.prompt}]
        elif req.message:
            if isinstance(req.message, str):
                messages = [{"role": "user", "content": req.message}]
            elif isinstance(req.message, dict):
                messages = [req.message]

    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        if messages:
            user_messages = [messages[-1]]
        else:
            raise HTTPException(status_code=400, detail="A user message is required.")

    prompt = _message_text(user_messages[-1]).strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="The latest user message has no text.")

    history = [
        {"role": message.get("role"), "content": _message_text(message)}
        for message in messages[:-1]
        if _message_text(message)
    ]
    provider_selection = resolve_provider(db, user.id)
    await vetted_provider_endpoint(provider_selection, db)
    conversation = None
    if req.conversationId:
        conversation = (
            db.query(ChatConversation)
            .filter(
                ChatConversation.id == req.conversationId,
                ChatConversation.user_id == user.id,
            )
            .first()
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        # Persist the user message right away so it is immediately visible in history
        conversation.messages = messages
        conversation.updated_at = datetime.now(timezone.utc)
        db.commit()

    # Every scenario in the chat, most recently changed last (the last one is the active draft).
    drafts = chat_drafts.load(conversation, messages[:-1])
    if not drafts:
        legacy = _latest_scenario(messages[:-1])
        if legacy is not None:
            drafts = {chat_drafts.MAIN: legacy}
    active_draft_id = next(reversed(drafts), None) if drafts else None

    conv_id = conversation.id if conversation else None
    user_id = user.id
    dataset_dir = _latest_dataset_dir(db, conversation, user.id) if conversation else None
    export_tester = _export_tester(conversation, user.id) if conversation and dataset_dir else None
    # Sync tools run in a worker thread, so hand status updates back to this loop.
    loop = asyncio.get_running_loop()
    status_queue: asyncio.Queue[str] = asyncio.Queue()

    def report_status(text: str) -> None:
        loop.call_soon_threadsafe(status_queue.put_nowait, text)

    # Saved scenario of each draft this turn shows, so the page knows it is already in Scenarios.
    saved_scenarios: dict[str, str] = {}

    # Templates attached in this chat that this account still has.
    uploads = [item for item in chat_uploads.in_messages(messages) if chat_uploads.load(user_id, item["id"])]

    async def run_compilation_and_persist():
        response = await compile_scenario_agent(
            prompt=prompt,
            current_scenario=drafts[active_draft_id] if active_draft_id else None,
            history=history,
            provider_selection=provider_selection,
            dataset_dir=dataset_dir,
            export_tester=export_tester,
            on_status=report_status,
            drafts=drafts,
            uploads=uploads,
            read_upload=lambda upload_id: chat_uploads.read(user_id, upload_id),
            store_form=lambda pdf: save_form(user_id, pdf),
        )
        if conv_id:
            try:
                with SessionLocal() as session:
                    target_conv = (
                        session.query(ChatConversation)
                        .filter(
                            ChatConversation.id == conv_id,
                            ChatConversation.user_id == user_id,
                        )
                        .first()
                    )
                    if target_conv:
                        saved: dict[str, str] = {}
                        for draft_id, scenario in _shown_drafts(response, active_draft_id):
                            if scenario and _scenario_is_valid_draft(scenario):
                                saved_id = chat_drafts.save(session, target_conv, draft_id, scenario.model_dump(by_alias=True))
                                if saved_id:
                                    saved[draft_id] = saved_id

                        assistant_parts: list[dict[str, Any]] = [
                            {"type": "text", "text": response.message, "state": "done"},
                            *_scenario_parts(response, active_draft_id),
                        ]
                        assistant_msg = {
                            "id": f"asst-{uuid.uuid4().hex[:12]}",
                            "role": "assistant",
                            "parts": assistant_parts,
                        }
                        if saved:
                            assistant_msg["metadata"] = _scenario_links(saved)
                        cur_messages = list(target_conv.messages or messages)
                        already_present = any(
                            m.get("role") == "assistant"
                            and any(
                                p.get("text") == response.message
                                for p in m.get("parts", [])
                                if isinstance(p, dict) and p.get("type") == "text"
                            )
                            for m in cur_messages
                        )
                        if not already_present:
                            cur_messages.append(assistant_msg)
                        target_conv.messages = cur_messages
                        target_conv.updated_at = datetime.now(timezone.utc)
                        session.commit()
                        saved_scenarios.update(saved)
            except Exception as persist_err:
                logger.error("Failed to persist assistant turn for %s: %s", conv_id, persist_err)
        return response

    # Launch background compilation so it completes and persists even if client navigates away
    compilation_task = asyncio.create_task(run_compilation_and_persist())
    _compilation_tasks.add(compilation_task)
    if conv_id:
        compilation_task.conversation_id = conv_id  # type: ignore[attr-defined]
        _answering[conv_id] = _answering.get(conv_id, 0) + 1
    compilation_task.add_done_callback(_compilation_finished)

    async def stream():
        try:
            # Flush the response immediately, then keep it active while the model
            # works. SSE comments are ignored by the AI SDK's event parser.
            yield ": keep-alive\n\n"
            while not compilation_task.done():
                if await request.is_disconnected():
                    return
                next_status = asyncio.ensure_future(status_queue.get())
                try:
                    done, _ = await asyncio.wait(
                        {compilation_task, next_status},
                        timeout=CHAT_HEARTBEAT_SECONDS,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not next_status.done():
                        next_status.cancel()
                if next_status in done:
                    # Transient: shown live by useChat's onData, never saved to the transcript.
                    yield _sse({"type": "data-status", "data": {"message": next_status.result()}, "transient": True})
                elif not done:
                    yield ": keep-alive\n\n"
            if await request.is_disconnected():
                return
            response = compilation_task.result()
            text_id = "scenario-response"
            yield _sse({"type": "start"})
            yield _sse({"type": "text-start", "id": text_id})
            yield _sse({"type": "text-delta", "id": text_id, "delta": response.message})
            yield _sse({"type": "text-end", "id": text_id})
            for part in _scenario_parts(response, active_draft_id):
                yield _sse(part)
            if saved_scenarios:
                yield _sse({"type": "message-metadata", "messageMetadata": _scenario_links(saved_scenarios)})
            yield _sse({"type": "finish", "finishReason": "stop"})
        except Exception as error:
            yield _sse({"type": "error", "errorText": str(error)})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "x-vercel-ai-ui-message-stream": "v1",
        },
    )


@router.post("/chat/complete", response_model=ChatResponse, dependencies=[Depends(chat_rate_limit)])
async def complete_chat(
    req: ChatRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Non-streaming compatibility endpoint for direct API consumers."""
    provider_selection = resolve_provider(db, user.id)
    await vetted_provider_endpoint(provider_selection, db)
    try:
        response = await compile_scenario_agent(
            prompt=req.prompt,
            current_scenario=req.current_scenario,
            history=req.history,
            provider_selection=provider_selection,
        )
        return response
    except Exception as e:
        from ..user_errors import unexpected
        raise HTTPException(status_code=500, detail=unexpected("drafting the scenario", e, logger)) from None


class DraftCheckRequest(BaseModel):
    scenario: ScenarioConfiguration
    text: str = Field(min_length=3, max_length=500)


@router.post("/evaluations/draft-check", dependencies=[Depends(chat_rate_limit)])
async def draft_check_from_words(
    req: DraftCheckRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Turn a rule written in words into a check (one model call). Nothing is saved."""
    provider = resolve_provider(db, user.id)
    if not provider.get("agent_model"):
        raise HTTPException(
            status_code=409,
            detail="Describing a check in words needs an AI model. Connect one in Connections, or build the check step by step.",
        )
    await vetted_provider_endpoint(provider, db)
    try:
        drafted = await draft_check(req.text, req.scenario, provider)
    except Exception as error:
        logger.warning("Could not draft a check (%s)", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail="The AI model couldn't turn that into a check. Try rewording it, or build it step by step.",
        ) from None
    return drafted
