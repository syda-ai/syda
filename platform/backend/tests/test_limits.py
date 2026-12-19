"""Per-user job and chat limits."""

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import database, limits
from app.api import agent, generation
from app.api.auth import require_authenticated
from app.main import app
from app.models.entities import JobRecord
from app.models.scenario import ChatResponse
from app.models.user import User

ALICE = User(id=uuid.uuid4(), email="alice-limits@example.com", hashed_password="x", is_active=True,
             is_superuser=False, is_verified=True, display_name="Alice")
BOB = User(id=uuid.uuid4(), email="bob-limits@example.com", hashed_password="x", is_active=True,
           is_superuser=False, is_verified=True, display_name="Bob")


def _scenario(record_count=11):
    return {
        "title": "Limits", "description": "Parent and child", "recordCount": record_count,
        "secondaryMetric": {"label": "Tables", "value": "2"}, "workflow": ["Parent", "Child"],
        "rules": ["Every child references a parent"],
        "schemas": {
            "Parent": {"parent_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"},
            "Child": {
                "child_id": {"type": "integer", "constraints": {"primary_key": True}},
                "parent_id": "foreign_key", "__foreign_keys__": {"parent_id": "Parent.parent_id"},
            },
        },
    }


@pytest.fixture
def client(monkeypatch, tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))
    monkeypatch.setattr(generation, "DATA_DIR", tmp_path / "jobs")
    # Jobs stay queued: limits are about admission, not execution.
    monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: None)
    current = {"user": ALICE}
    app.dependency_overrides.clear()
    app.dependency_overrides[require_authenticated] = lambda: current["user"]
    limits.chat_window.reset()
    with TestClient(app) as test_client:
        test_client.current = current
        yield test_client
    app.dependency_overrides.clear()
    limits.chat_window.reset()


def _generate(client, record_count=11):
    return client.post("/api/generate", json={"scenario": _scenario(record_count)})


def test_concurrent_active_jobs_are_capped_per_user(client, monkeypatch):
    monkeypatch.setenv("SYDA_MAX_ACTIVE_JOBS_PER_USER", "2")
    first, second = _generate(client), _generate(client)
    assert first.status_code == second.status_code == 200
    third = _generate(client)
    assert third.status_code == 429
    assert "2 runs in progress" in third.json()["detail"]

    # Another user's quota is separate.
    client.current["user"] = BOB
    assert _generate(client).status_code == 200

    # Finishing (here: cancelling) a run frees a slot.
    client.current["user"] = ALICE
    assert client.post(f"/api/jobs/{first.json()['jobId']}/cancel").status_code == 200
    assert _generate(client).status_code == 200


def test_jobs_per_rolling_day_are_capped(client, monkeypatch):
    monkeypatch.setenv("SYDA_MAX_ACTIVE_JOBS_PER_USER", "0")
    monkeypatch.setenv("SYDA_MAX_JOBS_PER_DAY", "3")
    with database.SessionLocal() as db:
        # A run from two days ago does not count toward today's limit.
        db.add(JobRecord(id=str(uuid.uuid4()), user_id=ALICE.id, status="complete", scenario={},
                         created_at=datetime.now(timezone.utc) - timedelta(days=2)))
        db.commit()
    for _ in range(3):
        assert _generate(client).status_code == 200
    blocked = _generate(client)
    assert blocked.status_code == 429
    assert "last 24 hours" in blocked.json()["detail"]


def test_zero_means_unlimited(client, monkeypatch):
    monkeypatch.setenv("SYDA_MAX_ACTIVE_JOBS_PER_USER", "0")
    monkeypatch.setenv("SYDA_MAX_JOBS_PER_DAY", "0")
    for _ in range(5):
        assert _generate(client).status_code == 200


def test_rows_per_job_are_capped(client, monkeypatch):
    monkeypatch.setenv("SYDA_MAX_ROWS_PER_JOB", "20")
    blocked = _generate(client, record_count=11)  # 11 parents + 11 children
    assert blocked.status_code == 429
    assert "22 rows" in blocked.json()["detail"] and "20" in blocked.json()["detail"]
    assert _generate(client, record_count=10).status_code == 200
    monkeypatch.setenv("SYDA_MAX_ROWS_PER_JOB", "0")
    assert _generate(client, record_count=11).status_code == 200


def test_default_row_cap_allows_the_default_scenario_size(client, monkeypatch):
    for name in ("SYDA_MAX_ROWS_PER_JOB", "SYDA_MAX_ACTIVE_JOBS_PER_USER", "SYDA_MAX_JOBS_PER_DAY"):
        monkeypatch.delenv(name, raising=False)
    assert _generate(client, record_count=10_000).status_code == 200


def test_chat_requests_are_rate_limited_per_user(client, monkeypatch):
    monkeypatch.setenv("SYDA_CHAT_REQUESTS_PER_MINUTE", "2")

    async def reply(**kwargs):
        return ChatResponse(message="ok")

    monkeypatch.setattr(agent, "compile_scenario_agent", reply)
    for _ in range(2):
        assert client.post("/api/agent/chat/complete", json={"prompt": "hi"}).status_code == 200
    blocked = client.post("/api/agent/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert blocked.status_code == 429
    assert "a minute" in blocked.json()["detail"]
    assert int(blocked.headers["Retry-After"]) >= 1

    client.current["user"] = BOB
    assert client.post("/api/agent/chat/complete", json={"prompt": "hi"}).status_code == 200

    monkeypatch.setenv("SYDA_CHAT_REQUESTS_PER_MINUTE", "0")
    client.current["user"] = ALICE
    assert client.post("/api/agent/chat/complete", json={"prompt": "hi"}).status_code == 200


def test_invalid_limit_value_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("SYDA_MAX_JOBS_PER_DAY", "lots")
    assert limits.limit("SYDA_MAX_JOBS_PER_DAY") == 100
