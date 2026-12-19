"""Studio extensions: loading, routes, events, feature flags and migrations."""

import shutil
import uuid
from pathlib import Path

import pytest
from fastapi import APIRouter, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import database, extensions, job_runner, limits
from app.api import generation
from app.api.auth import require_authenticated
from app.main import app
from app.models.entities import JobRecord
from app.models.user import User

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "extensions" / "hello" / "backend"
ALICE = User(id=uuid.uuid4(), email="alice-ext@example.com", hashed_password="x", is_active=True,
             is_superuser=False, is_verified=True, display_name="Alice")


def _write_extension(root: Path, name: str, body: str) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "__init__.py").write_text(body)


@pytest.fixture
def installed(tmp_path):
    """The example extension installed in a fresh folder, as install-extension.sh would."""
    root = tmp_path / "extensions"
    shutil.copytree(EXAMPLE, root / "hello")
    return root


@pytest.fixture
def client(monkeypatch, tmp_path, installed):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))
    monkeypatch.setattr(generation, "DATA_DIR", tmp_path / "jobs")
    monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: None)
    previous = extensions.registry()
    loaded = extensions.load(installed)
    extensions.use(loaded)
    routes = list(app.router.routes)
    extensions.include_routers(app, require_authenticated)
    app.dependency_overrides.clear()
    app.dependency_overrides[require_authenticated] = lambda: ALICE
    limits.chat_window.reset()
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        app.router.routes[:] = routes
        extensions.use(previous)


def test_studio_runs_without_extensions(tmp_path):
    loaded = extensions.load(tmp_path / "missing")
    assert loaded.names == [] and loaded.routers == [] and loaded.migrations == []


def test_example_extension_adds_route_feature_table_and_events(client):
    assert client.get("/api/features").json() == {"features": ["hello"], "extensions": ["hello"]}

    # Its migrations ran after Studio's, with their own version table.
    tables = set(inspect(database.engine).get_table_names())
    assert {"hello_events", "alembic_version_hello", "alembic_version"} <= tables

    assert client.get("/api/hello").json() == {"message": f"Hello, {ALICE.email}", "finishedRuns": 0}
    extensions.emit("job.finished", job_id="j1", user_id=ALICE.id, status="complete")
    extensions.emit("user.registered", user=ALICE)
    assert client.get("/api/hello").json()["finishedRuns"] == 1


def test_extension_routes_require_sign_in_by_default(client):
    app.dependency_overrides.clear()
    assert client.get("/api/hello").status_code == 401


def test_before_create_handler_can_refuse_a_run(client):
    def paused(db, user, scenario, total_rows):
        assert user is ALICE and scenario.title == "Ext"
        raise HTTPException(status_code=403, detail="New runs are paused for this workspace.")

    extensions.registry().handlers["job.before_create"].append(paused)
    scenario = {
        "title": "Ext", "description": "One table", "recordCount": 5,
        "secondaryMetric": {"label": "Tables", "value": "1"}, "workflow": ["People"], "rules": [],
        "schemas": {"People": {"person_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"}},
    }
    response = client.post("/api/generate", json={"scenario": scenario})
    assert response.status_code == 403
    assert response.json()["detail"] == "New runs are paused for this workspace."
    with database.SessionLocal() as db:
        assert db.query(JobRecord).count() == 0


def test_failing_notification_handler_does_not_break_the_action(tmp_path):
    seen = []
    registry = extensions.Registry()
    registry.handlers["job.finished"] += [lambda **kw: 1 / 0, lambda **kw: seen.append(kw["status"])]
    previous = extensions.registry()
    extensions.use(registry)
    try:
        extensions.emit("job.finished", job_id="j", user_id="u", status="failed")
    finally:
        extensions.use(previous)
    assert seen == ["failed"]


def test_job_finished_is_announced_once_and_not_for_retries(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    database.Base.metadata.create_all(engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))
    seen = []
    registry = extensions.Registry()
    registry.handlers["job.finished"].append(lambda **kw: seen.append((kw["job_id"], kw["status"])))
    previous = extensions.registry()
    extensions.use(registry)
    try:
        with database.SessionLocal() as db:
            db.add_all([
                JobRecord(id="done", status="complete", progress=100, current_stage="", scenario={}, output_attempt="t1"),
                JobRecord(id="retry", status="queued", progress=0, current_stage="", scenario={}),
                JobRecord(id="failed", status="failed", progress=0, current_stage="", scenario={}),
            ])
            db.commit()
        for job_id in ("done", "retry", "failed"):
            job_runner._announce_if_finished(job_id, "t1", "u1")
    finally:
        extensions.use(previous)
    assert seen == [("done", "complete"), ("failed", "failed")]


@pytest.mark.parametrize("body, message", [
    ("raise RuntimeError('boom')", "failed to import: boom"),
    ("", r"has no register\(studio\) function"),
    ("def register(studio):\n    studio.on('job.started', print)", "unknown event 'job.started'"),
    ("def register(studio):\n    raise ValueError('bad config')", "failed to register: bad config"),
])
def test_broken_extensions_stop_startup_with_a_clear_message(tmp_path, body, message):
    _write_extension(tmp_path, "broken", body)
    with pytest.raises(extensions.ExtensionError, match=message):
        extensions.load(tmp_path)


def test_extension_names_are_checked(tmp_path):
    _write_extension(tmp_path, "Bad-Name", "def register(studio):\n    pass")
    with pytest.raises(extensions.ExtensionError, match="must be lowercase"):
        extensions.load(tmp_path)


def test_unauthenticated_routes_are_opt_in(tmp_path):
    registry = extensions.Registry()
    studio = extensions.Studio("open", registry)
    router = APIRouter(prefix="/open")
    router.get("")(lambda: {"ok": True})
    studio.add_router(router, authenticated=False)
    previous = extensions.registry()
    extensions.use(registry)
    routes = list(app.router.routes)
    try:
        extensions.include_routers(app, require_authenticated)
        app.dependency_overrides.clear()
        assert TestClient(app).get("/api/open").json() == {"ok": True}
    finally:
        app.router.routes[:] = routes
        extensions.use(previous)
