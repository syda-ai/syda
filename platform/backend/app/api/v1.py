"""The Studio API, version 1: a small, stable API for scripts, CI jobs and AI tools.

Authenticated with a personal access token (`Authorization: Bearer syda_pat_...`,
see tokens.py), never the session cookie, so no request can ride on a
signed-in browser. Each route needs one of the token's scopes:

- read: list and read scenarios, runs, evaluation results and connections; download data
- run: start and cancel runs of saved scenarios; test-write a run into a database (rolled back)
- export: write a run into a database for real

Fields here are kept stable within v1: new fields may be added, none renamed or
removed. The handlers reuse the app's own code paths, so a run started here is
the same as one started in the app (same limits, provider and evaluation).
"""

import uuid
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session

from . import connections, generation
from .tokens import token_user
from ..database import get_db
from ..models.entities import ConnectionProfile, JobRecord, ScenarioRecord, utc_iso
from ..models.scenario import GenerateRequest, JobStats, ScenarioConfiguration
from ..models.user import User

router = APIRouter(prefix="/v1", tags=["Studio API v1"])

read = token_user("read")
run = token_user("run")
export = token_user("export")

FINISHED = ("complete", "failed", "cancelled")


class _Body(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class RunRequest(_Body):
    record_count: Optional[int] = Field(default=None, alias="recordCount", ge=1,
                                        description="Instances to make this time, instead of the scenario's saved count.")


class ExportRequest(_Body):
    connection_id: uuid.UUID = Field(alias="connectionId", description="A saved connection (GET /api/v1/connections).")
    mode: Literal["append", "replace"] = Field(
        default="append", description="append adds rows; replace deletes the rows already in those tables first (tables and constraints stay).")
    dry_run: bool = Field(
        default=True, alias="dryRun",
        description="true (the default) writes inside a transaction and rolls it back: the database checks every key, rule, length and right, and nothing changes. false writes for real and needs a token with export access.")
    tables: Optional[list[str]] = Field(default=None, description="Only these tables of the run.")


def _owned_job(db: Session, user: User, run_id: str) -> JobRecord:
    job = db.query(JobRecord).filter(JobRecord.id == run_id, JobRecord.user_id == user.id, JobRecord.preview.is_(False)).first()
    if not job:
        raise HTTPException(404, "Run not found")
    return job


def _owned_scenario(db: Session, user: User, scenario_id: str) -> ScenarioRecord:
    row = db.query(ScenarioRecord).filter(ScenarioRecord.id == scenario_id, ScenarioRecord.user_id == user.id).first()
    if not row:
        raise HTTPException(404, "Scenario not found")
    return row


def _scenario_summary(row: ScenarioRecord) -> dict[str, Any]:
    configuration = row.to_dict()["configuration"] or {}
    return {
        "id": row.id, "title": row.title, "description": row.description, "recordCount": row.record_count,
        "tables": list((configuration.get("schemas") or {}).keys()),
        "createdAt": utc_iso(row.created_at), "updatedAt": utc_iso(row.updated_at),
    }


def _run(job: JobRecord, full: bool = False) -> dict[str, Any]:
    stats = job.stats or {}
    item = {
        "id": job.id, "scenarioId": job.scenario_id, "title": (job.scenario or {}).get("title"),
        "status": job.status, "progress": job.progress, "stage": job.current_stage,
        "result": stats.get("evaluationResult") if job.status in ("complete", "failed") else None,
        "tableRowCounts": stats.get("tableRowCounts") or {},
        "createdAt": utc_iso(job.created_at), "updatedAt": utc_iso(job.updated_at),
    }
    if full:
        payload = generation._job_payload(job, {job.scenario_id} if job.scenario_id else set())
        item["filesAvailable"] = payload["filesAvailable"]
        item["tables"] = list(((job.scenario or {}).get("schemas") or {}).keys())
        item["metrics"] = [
            {key: metric.get(key) for key in ("key", "label", "status", "value", "detail") if metric.get(key) is not None}
            for metric in stats.get("evaluationMetrics") or []
        ]
        item["flaggedRecords"] = stats.get("flaggedRecords")
    return item


@router.get("/me", summary="The token's account and access")
def me(request: Request, user: User = Depends(read)):
    return {"id": str(user.id), "email": user.email, "displayName": getattr(user, "display_name", ""),
            "scopes": request.state.token_scopes}


@router.get("/scenarios", summary="Your saved scenarios, newest first")
def list_scenarios(db: Session = Depends(get_db), user: User = Depends(read)):
    rows = db.query(ScenarioRecord).filter(ScenarioRecord.user_id == user.id).order_by(ScenarioRecord.updated_at.desc()).all()
    return [_scenario_summary(row) for row in rows]


@router.get("/scenarios/{scenario_id}", summary="One saved scenario, with its full definition")
def get_scenario(scenario_id: str, db: Session = Depends(get_db), user: User = Depends(read)):
    row = _owned_scenario(db, user, scenario_id)
    return {**_scenario_summary(row), "definition": row.to_dict()["configuration"]}


@router.post("/scenarios/{scenario_id}/runs", status_code=202, summary="Start a run of a saved scenario")
async def start_run(scenario_id: str, body: RunRequest | None = None, db: Session = Depends(get_db), user: User = Depends(run)):
    row = _owned_scenario(db, user, scenario_id)
    configuration = dict(row.to_dict()["configuration"] or {})
    if body and body.record_count:
        configuration["recordCount"] = body.record_count
    try:
        scenario = ScenarioConfiguration.model_validate(configuration)
    except ValidationError as error:
        raise HTTPException(422, "This saved scenario can't run as it is. Open it in Studio and fix it first.") from error
    started = await generation.start_generation(GenerateRequest(scenario=scenario, scenarioId=row.id), db=db, user=user)
    return {"id": started.job_id, "scenarioId": row.id, "status": started.status, "progress": 0, "stage": started.current_stage}


@router.get("/runs", summary="Your runs, newest first")
def list_runs(
    db: Session = Depends(get_db), user: User = Depends(read),
    scenario_id: Optional[str] = Query(None, alias="scenarioId"),
    limit: int = Query(50, ge=1, le=200),
):
    query = db.query(JobRecord).filter(JobRecord.user_id == user.id, JobRecord.preview.is_(False))
    if scenario_id:
        query = query.filter(JobRecord.scenario_id == scenario_id)
    return [_run(job) for job in query.order_by(JobRecord.created_at.desc()).limit(limit).all()]


@router.get("/runs/{run_id}", summary="One run: status, progress and results")
def get_run(run_id: str, db: Session = Depends(get_db), user: User = Depends(read)):
    return _run(_owned_job(db, user, run_id), full=True)


@router.post("/runs/{run_id}/cancel", summary="Cancel a queued or running run")
def cancel_run(run_id: str, db: Session = Depends(get_db), user: User = Depends(run)):
    job = _owned_job(db, user, run_id)
    generation.cancel_generation_job(job.id, db=db, user=user)
    return {"id": job.id, "status": "cancelled"}


@router.get("/runs/{run_id}/evaluation", summary="The evaluation report of a finished run")
def get_evaluation(run_id: str, db: Session = Depends(get_db), user: User = Depends(read)):
    job = _owned_job(db, user, run_id)
    stats = generation._completed_evaluation_stats(job.id, db, user)
    return generation._evaluation_report_payload(job.id, stats)


@router.get("/runs/{run_id}/download", summary="Download a finished run's data (zip, or one table)")
def download_run(
    run_id: str, db: Session = Depends(get_db), user: User = Depends(read),
    table: Optional[str] = Query(None, description="One table only"),
    format: Literal["csv", "json"] = Query("csv"),
):
    job = _owned_job(db, user, run_id)
    return generation.download_generated_dataset(job.id, table=table, format=format, db=db, user=user)


@router.get("/connections", summary="Your saved database connections (never their passwords)")
def list_connections(db: Session = Depends(get_db), user: User = Depends(read)):
    rows = db.query(ConnectionProfile).filter(ConnectionProfile.user_id == user.id).order_by(ConnectionProfile.created_at).all()
    return [{key: value for key, value in row.to_dict().items() if key != "exampleValues"} for row in rows]


@router.post("/runs/{run_id}/export", summary="Write a finished run into a saved database, or test the write")
def export_run(run_id: str, body: ExportRequest, request: Request, db: Session = Depends(get_db), user: User = Depends(run)):
    # A test write needs run access; a real write needs export access too.
    if not body.dry_run and "export" not in request.state.token_scopes:
        raise HTTPException(403, "This token can't write into databases. Create a token with export access, or send dryRun: true to test the write.")
    job = _owned_job(db, user, run_id)
    return _export(job, body, db, user)


def _export(job: JobRecord, body: ExportRequest, db: Session, user: User) -> dict[str, Any]:
    if job.status != "complete":
        raise HTTPException(409, "This run hasn't finished, so there is nothing to export yet.")
    target = connections.saved_target(db, user, body.connection_id)
    data = connections.run_tables(job, body.tables)
    if not data:
        raise HTTPException(422, "None of those tables are in this run.")
    result = connections.write_run(target, data, body.mode, body.dry_run)
    return {"runId": job.id, "connectionId": str(body.connection_id), "mode": body.mode, **result}


def openapi_document(app) -> dict[str, Any]:
    """The OpenAPI document of /api/v1 alone, for client generators and AI tools."""
    full = app.openapi()
    paths = {path: item for path, item in full.get("paths", {}).items() if path.startswith("/api/v1/")}
    schemas = full.get("components", {}).get("schemas", {})
    # Only the schemas those paths use, followed through nested references.
    wanted, queue = set(), [paths]
    while queue:
        node = queue.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[1]
                if name not in wanted and name in schemas:
                    wanted.add(name)
                    queue.append(schemas[name])
            queue.extend(node.values())
        elif isinstance(node, list):
            queue.extend(node)
    return {
        "openapi": full.get("openapi", "3.1.0"),
        "info": {"title": "Syda Studio API", "version": "1",
                 "description": "Authenticate with a personal access token: Authorization: Bearer syda_pat_…. Create one in Studio under Connections → API tokens."},
        "paths": paths,
        "components": {"schemas": {name: schemas[name] for name in sorted(wanted)},
                       "securitySchemes": {"token": {"type": "http", "scheme": "bearer"}}},
        "security": [{"token": []}],
    }
