import io
import json
import html
import uuid
import logging
import zipfile
from datetime import datetime, timedelta
from math import isfinite
from urllib.parse import quote
from pathlib import Path
from typing import Dict, Any, Literal, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, Query
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, ValidationError
from fastapi.responses import StreamingResponse, FileResponse, HTMLResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, load_only

from syda.generate import _CODEGEN_COLUMNS
from syda.schemas import validate_schema
from syda.scenarios import ScenarioEngine
from syda.scenarios._utils import _foreign_keys, _schema_fields
from syda.scenarios.engine import _CONTEXT_RECORD_FIELDS, _MODEL_ROWS_PER_CODE_TABLE, _request_rows

from .auth import require_authenticated
from .. import chat_names, extensions
from .settings import vetted_provider_endpoint
from ..database import get_db
from ..models.entities import ChatConversation, JobRecord, ScenarioRecord
from ..provider_settings import resolve_provider
from ..evaluation_changes import find_conflicts
from ..job_queue import DATA_DIR, publish_job, output_directory, cancel_job
from ..limits import admission_lock, admit_job, check_rows_per_job, limit
from ..services.saved_tables import read_saved_table
from ..services.generation import (
    _synthesize_relational_tables, _LocalTableGenerator, _scenario_schemas,
    _referential_integrity, _constraint_compliance, _temporal_consistency,
    _evaluation_metrics, _privacy_leakage_metric, retest_saved_dataset, try_checks_on_saved_dataset,
)
from ..scenario_definition import (
    scenario_definition as _scenario_definition,
    scenario_validation_message,
)
from ..models.user import User
from ..models.scenario import (
    GenerateRequest,
    JobStatusResponse,
    JobStats,
    ScenarioConfiguration,
    CostEstimate,
    EvaluationSetting,
    ViolationRecord,
)

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Generation"])
# Instances in a preview run from the scenario editor.
PREVIEW_INSTANCES = 5
# A preview makes at most this many rows of each shared table, however big the catalog.
PREVIEW_SHARED_ROWS = 20

DATA_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/generate", response_model=JobStatusResponse)
async def start_generation(
    req: GenerateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """
    Accepts scenario configuration with validated syda schemas,
    persists the initial job, and dispatches generation.
    """
    job_id = str(uuid.uuid4())
    if req.preview:
        # Same scenario, just a few instances, so the user can look at real rows before the full run.
        req = req.model_copy(update={"scenario": req.scenario.model_copy(update={
            "record_count": min(PREVIEW_INSTANCES, req.scenario.record_count),
            "shared_tables": {
                table: min(rows, PREVIEW_SHARED_ROWS) for table, rows in req.scenario.shared_tables.items()
            },
        })})
    if req.scenario_id and not db.query(ScenarioRecord).filter(ScenarioRecord.id == req.scenario_id, ScenarioRecord.user_id == user.id).first():
        raise HTTPException(status_code=404, detail="Scenario not found")

    try:
        schemas = _scenario_schemas(req.scenario)
        definition = _scenario_definition(req.scenario, schemas)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=scenario_validation_message(error)) from error
    total_rows = None
    if limit("SYDA_MAX_ROWS_PER_JOB"):
        summary = ScenarioEngine.summarize(definition, req.scenario.record_count)
        total_rows = sum(summary.table_row_counts.values())
        check_rows_per_job(total_rows)
    try:
        selected = resolve_provider(db, user.id)
        await vetted_provider_endpoint(selected, db)
        # Secrets (key, headers) stay out of the job record; the worker loads them.
        snapshot = {key: selected.get(key) for key in ("id", "model", "base_url", "options")}
        snapshot["reference_data"] = req.reference_data
        new_job = JobRecord(
            id=job_id,
            user_id=user.id,
            status="queued",
            progress=0,
            current_stage="Waiting for a generation worker",
            scenario=req.scenario.model_dump(by_alias=True),
            scenario_id=req.scenario_id,
            provider_snapshot=snapshot,
            preview=req.preview,
        )
        with admission_lock:
            admit_job(db, user)
            # Extensions may refuse the run (for example a custom usage rule) by raising.
            extensions.emit("job.before_create", db=db, user=user, scenario=req.scenario, total_rows=total_rows)
            db.add(new_job)
            if req.scenario_id and not req.preview:
                _show_run_in_linked_chats(db, user, req, job_id)
            db.commit()
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Could not persist generation job %s", job_id)
        raise HTTPException(
            status_code=503,
            detail="The generation database is unavailable. Restart the backend or check DATABASE_URL.",
        ) from error

    # Commit before publishing. The dispatcher recovers unpublished jobs.
    publish_job(job_id, db=db)

    return JobStatusResponse(
        job_id=job_id,
        status="queued",
        progress=0,
        current_stage="Waiting for a generation worker",
    )


def _show_run_in_linked_chats(db: Session, user: User, req: GenerateRequest, job_id: str) -> None:
    """List a run started from the scenario editor in the chats that design that scenario."""
    linked = db.query(ChatConversation).filter(
        ChatConversation.scenario_id == req.scenario_id, ChatConversation.user_id == user.id
    ).all()
    for conversation in linked:
        runs = list(conversation.runs or [])
        reply = next((m for m in reversed(conversation.messages or []) if m.get("role") == "assistant"), None)
        if reply is None or any(run.get("jobId") == job_id for run in runs):
            continue
        runs.append({
            "messageId": reply.get("id"),
            "jobId": job_id,
            "scenarioId": req.scenario_id,
            "scenario": req.scenario.model_dump(by_alias=True),
        })
        conversation.runs = runs


@router.post("/estimate", response_model=CostEstimate)
async def estimate_generation(req: GenerateRequest, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Estimate model usage before generation using schema size and generation mode."""
    schemas = _scenario_schemas(req.scenario)
    try:
        definition = _scenario_definition(req.scenario, schemas)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=scenario_validation_message(error)) from error
    summary = ScenarioEngine.summarize(definition, req.scenario.record_count)
    estimated_input_tokens, estimated_output_tokens = _estimated_tokens(req.scenario, definition, summary)

    selection = resolve_provider(db, user.id)
    if selection["id"] == "offline":
        return CostEstimate(
            provider="Offline",
            model="Local schema synthesizer",
            estimatedInputTokens=0,
            estimatedOutputTokens=0,
            estimatedCostUsd=0.0,
            note="Local generation selected; no model API calls are estimated.",
            tableRowCounts=summary.table_row_counts,
        )
    provider, model = selection["name"], selection["model"]

    try:
        from syda.run_report import _estimate_cost

        cost = round(_estimate_cost(model, estimated_input_tokens, estimated_output_tokens), 6)
    except Exception:
        cost = 0.0

    return CostEstimate(
        provider=provider,
        model=model,
        estimatedInputTokens=estimated_input_tokens,
        estimatedOutputTokens=estimated_output_tokens,
        estimatedCostUsd=cost if cost > 0 else None,
        note="Estimate only; actual usage depends on model output and retries.",
        tableRowCounts=summary.table_row_counts,
    )


def _estimated_tokens(scenario, definition, summary) -> tuple[int, int]:
    """Model tokens in and out for a run, following how the engine splits the work.

    A table written row by row costs one request per batch (its schema and the
    scenario prompt) plus each row's context: the fields shown of the records it
    follows and the shared rows they pick. A table made with code costs the
    requests that write its functions, plus free text for a limited number of rows.
    """
    chosen = scenario.generation
    method = chosen.method if chosen else "auto"
    threshold = chosen.codegen_threshold if chosen else 500
    rows_per_call = chosen.rows_per_call if chosen else None
    shown = {
        table: min(len(_schema_fields(schema)), _CONTEXT_RECORD_FIELDS)
        for table, schema in definition.schemas.items()
    }
    catalogs = set(definition.catalog_tables())
    order = [*definition.catalog_tables(), *(step.table for step in definition.steps)]
    input_tokens = output_tokens = 0
    for index, table in enumerate(order):
        fields = summary.enrichment_fields.get(table) or []
        rows = summary.table_row_counts.get(table, 0)
        if not fields or not rows:
            continue
        earlier = [name for name in order[: index] if name not in catalogs] if table not in catalogs else []
        linked = {
            parent for name in [*earlier, table]
            for parent, _ in _foreign_keys(definition.schemas[name]).values() if parent in catalogs
        }
        context = 12 * sum(shown[name] for name in [*earlier, *linked]) + 40
        prompt = len(json.dumps(definition.schemas[table])) // 4 + 300
        if method == "codegen" or (method == "auto" and rows > threshold):
            parts = -(-len(fields) // _CODEGEN_COLUMNS)
            input_tokens += prompt + parts * (context * 2 + 600)
            output_tokens += len(fields) * 180
            # Which columns code can't write is only known once the model answers; about one in
            # ten is free text, written by the model for a limited number of rows and reused.
            text_rows = min(rows, _MODEL_ROWS_PER_CODE_TABLE)
            text_fields = max(1, len(fields) // 10)
            input_tokens += -(-text_rows // _request_rows({}, rows_per_call)) * 600 + text_rows * context
            output_tokens += text_rows * text_fields * 25
        else:
            batch = _request_rows({field: "text" for field in fields}, rows_per_call)
            input_tokens += -(-rows // batch) * prompt + rows * context
            output_tokens += rows * max(4, len(fields)) * 6
    return input_tokens, output_tokens


@router.get("/status/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Poll status and measured metrics for an active or completed generation job."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    stats = JobStats.model_validate(job.stats) if job.stats else None

    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        progress=job.progress,
        current_stage=job.current_stage,
        stats=stats,
        download_url=job.download_url,
    )


@router.get("/jobs")
async def list_jobs(
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
    limit: int = 50,
    scenario_id: Optional[str] = Query(None, alias="scenarioId", description="Only this saved scenario's runs"),
):
    """Return the persisted history of synthetic generation jobs, newest first."""
    query = db.query(JobRecord).filter(JobRecord.user_id == user.id, JobRecord.preview.is_(False))
    if scenario_id:
        query = query.filter(JobRecord.scenario_id == scenario_id)
    jobs = query.order_by(JobRecord.created_at.desc()).limit(limit).all()
    chats = _chats_by_job(db, user, since=min((job.created_at for job in jobs), default=None))
    saved = _saved_scenario_ids(db, user, {job.scenario_id for job in jobs})
    return [{**_list_item(_job_payload(job, saved)), "chat": chats.get(job.id)} for job in jobs]


def _list_item(payload: Dict[str, Any]) -> Dict[str, Any]:
    """A run as lists show it: without its flagged rows and table schemas.

    Those can be megabytes for a run of wide tables, and lists are polled; the
    run itself (GET /jobs/{id}) still has them.
    """
    if isinstance(payload.get("stats"), dict) and "violations" in payload["stats"]:
        payload["stats"] = {**payload["stats"], "violations": []}
    if isinstance(payload.get("scenario"), dict) and "schemas" in payload["scenario"]:
        payload["scenario"] = {key: value for key, value in payload["scenario"].items() if key != "schemas"}
    return payload


def _saved_scenario_ids(db: Session, user: User, ids: set[Optional[str]]) -> set[str]:
    """Which of these scenarios still exist; a run outlives its deleted scenario."""
    wanted = ids - {None}
    return {row.id for row in db.query(ScenarioRecord.id).filter(
        ScenarioRecord.user_id == user.id, ScenarioRecord.id.in_(wanted)
    )} if wanted else set()


def _chats_by_job(db: Session, user: User, since: Optional[datetime]) -> Dict[str, Dict[str, Optional[str]]]:
    """The chat each run was started from ({id, title, startedAt}), so history can group a brainstorm's runs together.

    ``since`` is when the oldest listed run was created (None: no runs). Adding a run updates its chat,
    so chats last changed before that can't hold a listed run, and their saved runs aren't read.
    """
    if since is None:
        return {}
    conversations = db.query(ChatConversation).options(
        load_only(ChatConversation.id, ChatConversation.title, ChatConversation.runs)
    ).filter(
        ChatConversation.user_id == user.id,
        # A minute of slack: the run and its chat can be saved together, in either order.
        ChatConversation.updated_at >= since - timedelta(minutes=1),
    ).all()
    started = chat_names.started_when_shared(db, user.id)
    chats: Dict[str, Dict[str, Optional[str]]] = {}
    for conversation in conversations:
        for run in conversation.runs or []:
            job_id = run.get("jobId") if isinstance(run, dict) else None
            if isinstance(job_id, str):
                chats[job_id] = {"id": conversation.id, "title": conversation.title, "startedAt": started.get(conversation.id)}
    return chats


def _job_payload(job: JobRecord, saved_scenarios: set[str]) -> Dict[str, Any]:
    payload = job.to_dict()
    if job.scenario_id not in saved_scenarios:
        payload["scenarioId"] = None  # deleted: nothing to link to
    job_dir = output_directory(job, DATA_DIR)
    payload["filesAvailable"] = job.status == "complete" and job_dir.exists() and any(job_dir.glob("*.csv"))
    return payload


def _documents(job_dir: Path) -> list[Path]:
    """Linked documents rendered under <job_dir>/<table>/, in document order."""
    files = [path for path in job_dir.glob("*/document_*") if path.suffix in (".pdf", ".html")]
    return sorted(files, key=lambda path: (path.parent.name, len(path.name), path.name))


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(require_authenticated)):
    """Return one persisted run with its scenario snapshot and results."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_payload(job, _saved_scenario_ids(db, user, {job.scenario_id}))


class RetestRequest(BaseModel):
    """The tests to run: a scenario's current checks and evaluation settings."""

    checks: list[dict[str, Any]] = Field(default_factory=list)
    evaluations: Dict[str, EvaluationSetting] = Field(default_factory=dict)


MAX_RETEST_ROWS = 500_000


@router.post("/jobs/{job_id}/retest")
async def retest_job(
    job_id: str,
    request: RetestRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Run the given checks and evaluation settings on a finished run's saved files. Nothing is generated."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job_dir = output_directory(job, DATA_DIR)
    if job.status != "complete" or not job.stats or not job_dir.exists() or not any(job_dir.glob("*.csv")):
        raise HTTPException(status_code=409, detail="Only a finished run with its files can be re-tested")
    if (job.stats.get("recordsGenerated") or 0) > MAX_RETEST_ROWS:
        raise HTTPException(status_code=413, detail=f"Runs over {MAX_RETEST_ROWS:,} rows can't be re-tested here; generate again instead")
    try:
        scenario = ScenarioConfiguration.model_validate({
            **job.scenario,
            "checks": request.checks,
            "evaluations": {key: value.model_dump(by_alias=True, exclude_none=True) for key, value in request.evaluations.items()},
        })
        schemas = {table: validate_schema(schema) for table, schema in _scenario_schemas(scenario).items()}
        for check in scenario.checks:
            check.validate_references(schemas)
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"These tests don't fit this run's tables: {error}") from None
    reference_data = (job.provider_snapshot or {}).get("reference_data") or {}
    stats, stage = await run_in_threadpool(retest_saved_dataset, job_dir, scenario, job.stats, reference_data)
    job.scenario = scenario.model_dump(by_alias=True)
    job.stats = stats.model_dump(by_alias=True)
    job.current_stage = stage
    db.commit()
    return _job_payload(job, _saved_scenario_ids(db, user, {job.scenario_id}))


class TryChecksRequest(BaseModel):
    checks: list[dict[str, Any]] = Field(default_factory=list, max_length=50)


@router.post("/jobs/{job_id}/try-checks")
async def try_checks_on_run(
    job_id: str,
    request: TryChecksRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """How a finished run's saved rows do against checks that aren't saved yet. Nothing changes."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job_dir = output_directory(job, DATA_DIR)
    if job.status != "complete" or not job_dir.exists() or not any(job_dir.glob("*.csv")):
        raise HTTPException(status_code=409, detail="Only a finished run with its files can be tried")
    if ((job.stats or {}).get("recordsGenerated") or 0) > MAX_RETEST_ROWS:
        raise HTTPException(status_code=413, detail=f"Runs over {MAX_RETEST_ROWS:,} rows can't be tried here")
    try:
        scenario = ScenarioConfiguration.model_validate({**job.scenario, "checks": request.checks})
        schemas = {table: validate_schema(schema) for table, schema in _scenario_schemas(scenario).items()}
        for check in scenario.checks:
            check.validate_references(schemas)
    except Exception as error:
        raise HTTPException(status_code=422, detail=f"These checks don't fit this run's tables: {error}") from None
    return await run_in_threadpool(try_checks_on_saved_dataset, job_dir, scenario)


@router.post("/jobs/{job_id}/cancel")
def cancel_generation_job(
    job_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Cancel an active or queued generation run."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status in ("complete", "failed", "cancelled"):
        raise HTTPException(status_code=400, detail=f"Cannot cancel job with status '{job.status}'")
    cancelled = cancel_job(job_id, user_id=user.id)
    if not cancelled:
        raise HTTPException(status_code=400, detail="Could not cancel job")
    return {"jobId": job_id, "status": "cancelled", "message": "Generation cancelled successfully"}


@router.get("/preview/{job_id}")
async def preview_generated_dataset(
    job_id: str,
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
    table: Optional[str] = Query(None, description="Return only this table"),
    column: Optional[str] = Query(None, description="With value: keep rows where column equals value"),
    value: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Return one page of every generated table, or of one table filtered by column = value."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "complete":
        raise HTTPException(status_code=409, detail="Dataset preview is not ready")

    job_dir = output_directory(job, DATA_DIR)
    csv_files = sorted(job_dir.glob("*.csv")) if job_dir.exists() else []
    if not csv_files:
        raise HTTPException(status_code=404, detail="Generated dataset files are unavailable")

    stats = JobStats.model_validate(job.stats) if job.stats else None
    row_counts_by_name = {
        name.lower(): count for name, count in (stats.table_row_counts.items() if stats else [])
    }
    if table is not None:
        csv_files = [path for path in csv_files if path.stem.lower() == table.lower()]
        if not csv_files:
            raise HTTPException(status_code=404, detail=f"Table '{table}' was not generated")
    filtering = table is not None and column is not None and value is not None
    schemas = (job.scenario or {}).get("schemas")
    tables = {}
    for path in csv_files:
        row_count = row_counts_by_name.get(path.stem.lower(), 0)
        if filtering:
            # ponytail: reads the whole table to filter; index the CSVs if tables outgrow memory.
            full = read_saved_table(path, schemas, dtype={column: str})
            if column not in full.columns:
                raise HTTPException(status_code=400, detail=f"Unknown column '{column}'")
            matches = full[full[column] == value]
            row_count = len(matches)
            raw_frame = matches.iloc[offset:offset + limit]
        else:
            raw_frame = read_saved_table(path, schemas, skiprows=range(1, offset + 1), nrows=limit)
        frame = raw_frame.astype(object).where(pd.notna(raw_frame), None)
        tables[path.stem] = {
            "columns": frame.columns.tolist(),
            "rows": frame.to_dict(orient="records"),
            "rowCount": row_count,
        }
    documents = [
        {"table": path.parent.name, "name": path.name,
         "url": f"/api/documents/{job_id}/{path.parent.name}/{path.name}"}
        for path in _documents(job_dir)
    ]
    return {"jobId": job_id, "tables": tables, "documents": documents}


@router.get("/documents/{job_id}/{table}/{name}")
async def get_document(
    job_id: str,
    table: str,
    name: str,
    download: bool = False,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Serve one linked document inline for preview, or as an attachment."""
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job or job.status != "complete":
        raise HTTPException(status_code=404, detail="Document not found")
    path = output_directory(job, DATA_DIR) / table / name
    if path not in _documents(output_directory(job, DATA_DIR)):
        raise HTTPException(status_code=404, detail="Document not found")
    headers = {"X-Content-Type-Options": "nosniff"}
    if path.suffix == ".html":
        # Rendered from user/LLM content: never run it with the app's origin.
        headers["Content-Security-Policy"] = "sandbox"
    return FileResponse(
        path,
        media_type="application/pdf" if path.suffix == ".pdf" else "text/html",
        filename=f"{table}_{name}",
        content_disposition_type="attachment" if download else "inline",
        headers=headers,
    )


def _completed_evaluation_stats(job_id: str, db: Session, user: User) -> JobStats:
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in {"complete", "failed"} or not job.stats:
        raise HTTPException(status_code=409, detail="Evaluation report is not ready")
    return JobStats.model_validate(job.stats)


def _evaluation_report_payload(job_id: str, stats: JobStats) -> Dict[str, Any]:
    return {
        "schemaVersion": "1.0",
        "jobId": job_id,
        "result": stats.evaluation_result,
        "recordsGenerated": stats.records_generated,
        "pathCounts": stats.path_counts,
        "pathCoverage": [item.model_dump(by_alias=True) for item in stats.path_coverage],
        "metrics": [json.loads(metric.model_dump_json(by_alias=True, exclude_none=True)) for metric in stats.evaluation_metrics],
        "violations": [violation.model_dump(by_alias=True) for violation in stats.violations],
    }


def _format_report_number(value: Optional[float]) -> str:
    return "—" if value is None or not isfinite(value) else f"{value:.6g}"


def _evaluation_report_html(
    job_id: str,
    stats: JobStats,
    theme: Literal["light", "dark"] = "light",
) -> str:
    scorecards = "".join(
        f'<article class="card"><h3>{html.escape(metric.label)}</h3>'
        + ('<small>Must pass: the run is marked Failed if it fails</small> ' if metric.must_pass else '')
        + f'<span class="badge {metric.status}">{html.escape(metric.status.replace("_", " ").title())}</span>'
        f'<strong>{html.escape(metric.value)}</strong><p>{html.escape(metric.detail)}</p>'
        f'<small>{metric.violations:,} violations'
        + (f' ({metric.omitted_violations:,} details omitted)' if metric.omitted_violations else '')
        + '</small></article>'
        for metric in stats.evaluation_metrics
    )
    status_counts = {
        status: sum(metric.status == status for metric in stats.evaluation_metrics)
        for status in ("pass", "fail", "not_evaluated")
    }
    chart = "".join(
        f'<div class="chart"><span>{html.escape(status.replace("_", " ").title())}</span>'
        f'<progress class="{status}" max="{max(1, len(stats.evaluation_metrics))}" value="{count}"></progress><strong>{count}</strong></div>'
        for status, count in status_counts.items()
    )
    statistical = next((metric for metric in stats.evaluation_metrics if metric.key == "statistical_similarity"), None)
    field_rows = ""
    if statistical and statistical.field_results:
        field_rows = "".join(
            "<tr>"
            f"<td>{html.escape(field.table)}</td><td>{html.escape(field.column)}</td><td>{html.escape(field.kind)}</td>"
            f"<td>{_format_report_number(field.score)}</td><td>{_format_report_number(field.ks_statistic)}</td>"
            f"<td>{_format_report_number(field.wasserstein_distance)}</td>"
            f"<td>{_format_report_number(field.chi_square_statistic)}</td></tr>"
            for field in statistical.field_results
        )
    if statistical is not None and statistical.field_results is None:
        statistical_section = '<p>Per-field statistical details were not recorded for this run.</p>'
    elif field_rows:
        statistical_section = (
            '<table><thead><tr><th>Table</th><th>Field</th><th>Type</th><th>Similarity score</th>'
            '<th>KS statistic</th><th>Wasserstein distance</th><th>Chi-squared statistic</th></tr></thead>'
            f'<tbody>{field_rows}</tbody></table>'
        )
    else:
        statistical_section = '<p>No comparable numeric or categorical fields were evaluated.</p>'
    path_rows = "".join(
        "<tr>"
        f"<td>{html.escape(path.path)}</td><td>{path.expected_instances}</td>"
        f"<td>{path.actual_instances}</td><td>{html.escape(path.status.title())}</td>"
        f"<td>{html.escape(path.detail)}</td></tr>"
        for path in stats.path_coverage
    )
    path_section = (
        '<section><h2>Scenario path coverage</h2><table><thead><tr><th>Path</th>'
        '<th>Expected instances</th><th>Actual instances</th><th>Status</th>'
        f'<th>Detail</th></tr></thead><tbody>{path_rows}</tbody></table></section>'
        if path_rows else ''
    )
    violation_rows = "".join(
        "<tr>"
        f"<td>{html.escape(item.table)}</td><td>{html.escape(str(item.row))}</td>"
        f"<td>{html.escape(item.rule)}</td><td>{html.escape(item.error)}</td></tr>"
        for item in stats.violations
    )
    violation_section = (
        '<table><thead><tr><th>Table</th><th>Row</th><th>Rule</th><th>Error</th></tr></thead>'
        f'<tbody>{violation_rows}</tbody></table>'
        if violation_rows else '<p>No causal or semantic rule violations detected.</p>'
    )
    return f'''<!doctype html><html lang="en" data-theme="{theme}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Syda evaluation {html.escape(job_id)}</title>
<style>
:root{{color-scheme:light;--page:#f8fafc;--surface:#fff;--surface-muted:#f1f5f9;--text:#172033;--muted:#526078;--border:#dbe3ee;--pass:#15803d;--pass-bg:rgba(34,197,94,.12);--pass-border:rgba(21,128,61,.35);--fail:#b91c1c;--fail-bg:rgba(239,68,68,.12);--fail-border:rgba(185,28,28,.35);--warning:#b45309;--warning-bg:rgba(245,158,11,.14);--warning-border:rgba(180,83,9,.35);--neutral:#526078;--neutral-bg:rgba(100,116,139,.12);--neutral-border:rgba(82,96,120,.3)}}
:root[data-theme="dark"]{{color-scheme:dark;--page:#0b1117;--surface:#121a22;--surface-muted:#1b2530;--text:#e5edf5;--muted:#a7b4c4;--border:#2d3a48;--pass:#4ade80;--pass-bg:rgba(74,222,128,.13);--pass-border:rgba(74,222,128,.35);--fail:#f87171;--fail-bg:rgba(248,113,113,.13);--fail-border:rgba(248,113,113,.35);--warning:#fbbf24;--warning-bg:rgba(251,191,36,.14);--warning-border:rgba(251,191,36,.35);--neutral:#a7b4c4;--neutral-bg:rgba(167,180,196,.12);--neutral-border:rgba(167,180,196,.3)}}
*{{box-sizing:border-box}}body{{font:14px system-ui;margin:0;background:var(--page);color:var(--text)}}main{{max-width:1100px;margin:auto;padding:32px}}section,header,.card{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:20px}}section{{margin-top:18px}}p,small{{color:var(--muted)}}.report-brand{{display:flex;min-width:0;align-items:center;gap:12px}}.brand-mark{{display:inline-flex;flex:0 0 40px;width:40px;height:40px;align-items:center;justify-content:center;border:1px solid var(--border);background:var(--surface);color:var(--text);box-shadow:0 1px 2px rgba(15,23,42,.08)}}.brand-mark svg{{width:20px;height:20px}}.report-copy{{min-width:0}}.report-title{{margin:0;font-size:2em;line-height:1.15}}.report-meta{{margin:8px 0 0;overflow-wrap:anywhere}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}}.card h3{{margin:0 0 8px}}.card strong{{display:block;font-size:1.4rem;margin:12px 0}}.badge{{float:right;display:inline-flex;width:max-content;align-items:center;justify-content:center;padding:3px 8px;border:1px solid var(--neutral-border);border-radius:999px;background:var(--neutral-bg);color:var(--neutral);line-height:1.2;white-space:nowrap}}.badge.pass{{border-color:var(--pass-border);background:var(--pass-bg);color:var(--pass)}}.badge.fail{{border-color:var(--fail-border);background:var(--fail-bg);color:var(--fail)}}.badge.warning{{border-color:var(--warning-border);background:var(--warning-bg);color:var(--warning)}}.badge.not_evaluated{{border-color:var(--neutral-border);background:var(--neutral-bg);color:var(--neutral)}}.chart{{display:grid;grid-template-columns:140px 1fr 40px;gap:12px;margin:10px 0}}progress{{width:100%;accent-color:var(--neutral)}}progress.pass{{accent-color:var(--pass)}}progress.fail{{accent-color:var(--fail)}}progress.not_evaluated{{accent-color:var(--neutral)}}table{{border-collapse:collapse;width:100%;overflow:auto}}th,td{{border:1px solid var(--border);padding:8px;text-align:left}}th{{background:var(--surface-muted)}}@media(max-width:640px){{main{{padding:16px}}.chart{{grid-template-columns:1fr 36px}}.chart progress{{grid-column:1/-1}}}}
</style></head>
<body><main><header><div class="report-brand"><span class="brand-mark" aria-hidden="true"><svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" fill="none"><path d="M15 2L15.5387 4.39157C15.9957 6.42015 17.5798 8.00431 19.6084 8.46127L22 9L19.6084 9.53873C17.5798 9.99569 15.9957 11.5798 15.5387 13.6084L15 16L14.4613 13.6084C14.0043 11.5798 12.4202 9.99569 10.3916 9.53873L8 9L10.3916 8.46127C12.4201 8.00431 14.0043 6.42015 14.4613 4.39158L15 2Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/><path d="M7 12L7.38481 13.7083C7.71121 15.1572 8.84275 16.2888 10.2917 16.6152L12 17L10.2917 17.3848C8.84275 17.7112 7.71121 18.8427 7.38481 20.2917L7 22L6.61519 20.2917C6.28879 18.8427 5.15725 17.7112 3.70827 17.3848L2 17L3.70827 16.6152C5.15725 16.2888 6.28879 15.1573 6.61519 13.7083L7 12Z" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg></span><div class="report-copy"><h1 class="report-title">Syda evaluation report</h1><p class="report-meta">Job {html.escape(job_id)} · Result: {html.escape(stats.evaluation_result.upper())}</p></div></div></header>
<section><h2>Metric scorecards</h2><div class="cards">{scorecards}</div></section>
<section><h2>Quality status chart</h2>{chart}</section>
<section><h2>Statistical similarity details</h2>{statistical_section}</section>
{path_section}
<section><h2>Causal &amp; Semantic Rule Violations ({len(stats.violations)})</h2>{violation_section}</section>
</main></body></html>'''


@router.get("/jobs/{job_id}/evaluation")
async def get_evaluation_report_json(
    job_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    stats = _completed_evaluation_stats(job_id, db, user)
    return JSONResponse(_evaluation_report_payload(job_id, stats))


@router.get("/jobs/{job_id}/evaluation-report")
async def view_evaluation_report_html(
    job_id: str,
    theme: Literal["light", "dark"] = Query("light"),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    stats = _completed_evaluation_stats(job_id, db, user)
    return HTMLResponse(
        _evaluation_report_html(job_id, stats, theme),
        headers={"Content-Disposition": f'inline; filename="evaluation_{job_id}.html"'},
    )


@router.get("/evaluation/{job_id}/report")
async def download_evaluation_report(
    job_id: str,
    format: str = Query("json", pattern="^(json|html)$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """Download the structured evaluation report as JSON or HTML."""
    stats = _completed_evaluation_stats(job_id, db, user)
    report = _evaluation_report_payload(job_id, stats)
    if format == "json":
        return JSONResponse(
            report,
            headers={"Content-Disposition": f'attachment; filename="evaluation_{job_id}.json"'},
        )
    return HTMLResponse(
        _evaluation_report_html(job_id, stats),
        headers={"Content-Disposition": f'attachment; filename="evaluation_{job_id}.html"'},
    )


# Not async: zipping large tables and documents runs in a thread, so other requests keep being answered.
@router.get("/download/{job_id}")
def download_generated_dataset(
    job_id: str,
    table: Optional[str] = Query(None, description="Optional specific table name to download"),
    format: str = Query("csv", pattern="^(csv|json)$"),
    db: Session = Depends(get_db),
    user: User = Depends(require_authenticated),
):
    """
    Streams generated dataset(s). If multiple relational tables were generated,
    returns a zip archive containing all tables, or single table CSV if specified.
    """
    job = db.query(JobRecord).filter(JobRecord.id == job_id, JobRecord.user_id == user.id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "complete":
        raise HTTPException(status_code=409, detail="Dataset is not ready for download")

    job_dir = output_directory(job, DATA_DIR)
    scenario = ScenarioConfiguration.model_validate(job.scenario)
    title_slug = scenario.title.lower().replace(" ", "_")

    csv_files = list(job_dir.glob("*.csv")) if job_dir.exists() else []
    documents = _documents(job_dir)

    # If specific table requested or only 1 table generated
    if table:
        if Path(table).name != table:
            raise HTTPException(status_code=400, detail="Invalid table name")
        target_file = next(
            (path for path in csv_files if path.stem.lower() == table.lower()),
            None,
        )
        if target_file is not None and format == "csv":
            return FileResponse(
                target_file,
                media_type="text/csv",
                filename=f"{table.lower()}_{job_id}.csv",
            )
        if target_file is not None:
            raw_frame = read_saved_table(target_file, scenario.schemas)
            records = raw_frame.astype(object).where(pd.notna(raw_frame), None).to_dict(orient="records")
            return JSONResponse(
                records,
                headers={"Content-Disposition": f'attachment; filename="{table.lower()}_{job_id}.json"'},
            )
        raise HTTPException(status_code=404, detail=f"Table '{table}' was not generated")

    if len(csv_files) == 1 and format == "csv" and not documents:
        return FileResponse(
            csv_files[0],
            media_type="text/csv",
            filename=f"{csv_files[0].stem}_{job_id}.csv",
        )

    if csv_files and format == "json":
        if len(csv_files) == 1 and not documents:
            raw_frame = read_saved_table(csv_files[0], scenario.schemas)
            records = raw_frame.astype(object).where(pd.notna(raw_frame), None).to_dict(orient="records")
            return JSONResponse(
                records,
                headers={"Content-Disposition": f'attachment; filename="{csv_files[0].stem}_{job_id}.json"'},
            )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in csv_files:
                raw_frame = read_saved_table(path, scenario.schemas)
                records = raw_frame.astype(object).where(pd.notna(raw_frame), None).to_dict(orient="records")
                zf.writestr(f"{path.stem}.json", json.dumps(records, default=str))
            for path in documents:
                zf.write(path, arcname=f"{path.parent.name}/{path.name}")
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(f'{title_slug}_{job_id}_json.zip', safe='')}"},
        )

    if len(csv_files) > 1 or documents:
        # Stream zip archive with all tables
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in csv_files:
                zf.write(f, arcname=f.name)
            for path in documents:
                zf.write(path, arcname=f"{path.parent.name}/{path.name}")
        buf.seek(0)

        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="application/zip",
            headers={"Content-Disposition": f"attachment; filename*=utf-8''{quote(f'{title_slug}_{job_id}.zip', safe='')}"},
        )

    raise HTTPException(status_code=404, detail="Generated dataset files are unavailable")


_SCHEMA_PROBLEM_PREFIXES = ("Schema '", "Foreign key", "Document table", "Timestamp field", "Table '")


def _problem_tab(message: str, loc: tuple = ()) -> str:
    """The editor tab where a scenario problem is fixed: schema, workflow or evaluations."""
    if (loc and loc[0] == "checks") or message.startswith("Check '") or " checks require" in message:
        return "evaluations"
    if (loc and loc[0] == "schemas") or message.startswith(_SCHEMA_PROBLEM_PREFIXES):
        return "schema"
    return "workflow"


def _definition_problems(error: Exception) -> list[dict[str, str]]:
    if isinstance(error, ValidationError):
        return [
            {"tab": _problem_tab(item["msg"].removeprefix("Value error, "), tuple(item.get("loc") or ())),
             "severity": "error", "message": item["msg"].removeprefix("Value error, ")}
            for item in error.errors()
        ]
    return [{"tab": _problem_tab(str(error)), "severity": "error", "message": str(error)}]


def _short_list_warnings(schemas: dict) -> list[dict[str, str]]:
    """Fields a ready-made generator could fill, left to the AI in a big run."""
    from syda.ready_made import label, suggest

    found = []
    for table, schema in schemas.items():
        for name, definition in (schema or {}).items():
            spec = None if name.startswith("__") else suggest(name)
            if not spec:
                continue
            if isinstance(definition, dict) and (
                    definition.get("generator") or (definition.get("constraints") or {}).get("enum")):
                continue
            found.append({"tab": "schema", "severity": "warning", "message": (
                f"{table}.{name}: in big runs the AI repeats a few values here. "
                f"Choose the ready-made \"{label(spec)}\" for it in Schema."
            )})
    return found


@router.get("/ready-made")
def list_ready_made():
    """Ready-made generators a field can name (``"generator": "us_address.city"``)."""
    from syda.ready_made import catalog

    return {"generators": catalog()}


@router.post("/validate")
async def validate_scenario(req: GenerateRequest):
    """
    Validates scenario constraints and field definitions using syda.schemas.validate_schema.
    """
    scenario = req.scenario
    warnings = []
    schema_errors = []
    # The same findings, each tied to the editor tab where it is fixed.
    problems: list[dict[str, str]] = []
    evaluated_tables = 0

    if scenario.record_count < 10:
        warnings.append("Scenario instance count is unusually low for statistical validation.")
        problems.append({"tab": "overview", "severity": "warning",
                         "message": "Fewer than 10 instances: test results and path shares are rough on so few."})
    if len(scenario.workflow) < 2:
        warnings.append("Workflow should contain at least two sequential steps for causal ordering.")
        problems.append({"tab": "workflow", "severity": "warning",
                         "message": "The workflow has one step, so there is no order between tables to keep."})

    # Validate each table schema using syda's native schema validator
    if scenario.schemas:
        for table_name, schema_dict in scenario.schemas.items():
            evaluated_tables += 1
            try:
                validate_schema(schema_dict)
            except Exception as e:
                schema_errors.append(f"Table '{table_name}': {str(e)}")
                problems.append({"tab": "schema", "severity": "error", "message": f"Table '{table_name}': {e}"})

        not_tables = [step for step in scenario.workflow if step not in scenario.schemas]
        problems.extend(
            {"tab": "workflow", "severity": "error",
             "message": f"Step '{step}' isn't one of your tables. Rename it to a table from Schema, or remove it."}
            for step in not_tables
        )
        try:
            _scenario_definition(scenario, scenario.schemas)
        except Exception as error:
            schema_errors.append(f"Scenario workflow: {scenario_validation_message(error)}")
            if not not_tables:
                problems.extend(_definition_problems(error))

    if scenario.schemas and scenario.record_count >= 1000:
        problems.extend(_short_list_warnings(scenario.schemas))

    conflicts = find_conflicts(scenario.model_dump(by_alias=True))
    problems.extend({"tab": "evaluations", "severity": "warning", "message": conflict["message"]} for conflict in conflicts)

    return {
        "valid": len(schema_errors) == 0,
        "executable_checks_count": len(scenario.checks),
        "guidance_rules_count": len(scenario.rules),
        "workflow_steps_count": len(scenario.workflow),
        "evaluated_tables_count": evaluated_tables,
        "warnings": warnings,
        "schema_errors": schema_errors,
        # Checks that can't all pass; a warning, not an error.
        "conflicts": conflicts,
        "problems": problems,
    }
