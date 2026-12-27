"""The Studio API (/api/v1) and personal access tokens.

Real cookie sign-in for the token pages; bearer tokens for /api/v1. Covers what a
token may do (scopes), that tokens and cookies don't stand in for each other,
that one account's token never reaches another's data, and the export test write.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app import database
from app.api import connections, generation, tokens
from app.models.entities import ApiToken, JobRecord

PASSWORD = "correct-horse-battery"
SCENARIO = {
    "title": "Shop", "description": "A small shop", "recordCount": 3,
    "secondaryMetric": {"label": "Tables", "value": "2"}, "workflow": ["Customer", "Order"],
    "rules": ["Orders belong to customers"],
    "schemas": {
        "Customer": {"customer_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"},
        "Order": {
            "order_id": {"type": "integer", "constraints": {"primary_key": True}},
            "customer_id": "foreign_key", "__foreign_keys__": {"customer_id": "Customer.customer_id"},
        },
    },
}
STATS = {
    "causalIntegrity": "100%", "referentialIntegrity": "100%", "compliance": "100%",
    "recordsGenerated": 2, "flaggedRecords": 0, "durationSeconds": 1.0,
    "tableRowCounts": {"Customer": 1, "Order": 1}, "evaluationResult": "pass",
    "evaluationMetrics": [{"key": "semantic_correctness", "label": "Semantic", "status": "pass", "value": "1", "detail": "ok"}],
}


def _login(client: TestClient, email: str) -> uuid.UUID:
    registered = client.post("/api/auth/register", json={"email": email, "password": PASSWORD, "display_name": email})
    assert registered.status_code == 201
    assert client.post("/api/auth/cookie/login", data={"username": email, "password": PASSWORD}).status_code == 204
    return uuid.UUID(registered.json()["id"])


def _token(client: TestClient, scopes=("read", "run"), **extra) -> str:
    made = client.post("/api/settings/tokens", json={"name": "CI", "scopes": list(scopes), **extra})
    assert made.status_code == 201, made.text
    return made.json()["token"]


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def world(real_auth_app, tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: None)
    monkeypatch.setattr(generation, "resolve_provider", lambda _db, _user: {"id": "openai", "model": "gpt-test", "base_url": None, "options": {}})

    async def vetted(*_args, **_kwargs):
        return None
    monkeypatch.setattr(generation, "vetted_provider_endpoint", vetted)
    monkeypatch.setattr(connections, "DATA_DIR", tmp_path / "jobs")
    with TestClient(real_auth_app) as alice, TestClient(real_auth_app) as bob, TestClient(real_auth_app) as api:
        alice_id = _login(alice, "alice@example.com")
        _login(bob, "bob@example.com")
        scenario_id = alice.post("/api/scenarios", json=SCENARIO).json()["id"]
        run_id = str(uuid.uuid4())
        with database.SessionLocal() as db:
            db.add(JobRecord(id=run_id, user_id=alice_id, status="complete", progress=100, current_stage="Done",
                             scenario=SCENARIO, scenario_id=scenario_id, stats=STATS))
            db.commit()
        job_dir = tmp_path / "jobs" / run_id
        job_dir.mkdir(parents=True)
        (job_dir / "Customer.csv").write_text("customer_id,name\n1,Ada\n")
        (job_dir / "Order.csv").write_text("order_id,customer_id\n1,1\n")
        profile_id = str(uuid.uuid4())
        assert alice.put(f"/api/connections/profiles/{profile_id}", json={
            "name": "Warehouse", "dialect": "PostgreSQL", "host": "127.0.0.1", "port": 5432,
            "database": "warehouse", "username": "alice",
        }).status_code == 200
        yield {"alice": alice, "bob": bob, "api": api, "alice_id": alice_id, "scenario": scenario_id,
               "run": run_id, "profile": profile_id, "tmp": tmp_path}


def test_a_token_is_shown_once_and_only_its_hash_is_stored(world):
    made = world["alice"].post("/api/settings/tokens", json={"name": "CI"}).json()
    assert made["token"].startswith("syda_pat_") and made["prefix"] == made["token"][:13]
    assert made["scopes"] == ["read", "run"]  # the default
    listed = world["alice"].get("/api/settings/tokens").json()
    assert [row["id"] for row in listed] == [made["id"]] and "token" not in listed[0]
    with database.SessionLocal() as db:
        row = db.get(ApiToken, made["id"])
        assert row.token_hash == tokens.hash_token(made["token"]) and made["token"] not in str(row.__dict__)


def test_read_access_always_comes_with_other_access(world):
    made = world["alice"].post("/api/settings/tokens", json={"name": "Exporter", "scopes": ["export"]}).json()
    assert made["scopes"] == ["read", "export"]


def test_the_api_takes_tokens_and_the_app_takes_cookies(world):
    token = _token(world["alice"])
    api, alice = world["api"], world["alice"]
    assert api.get("/api/v1/me", headers=bearer(token)).json()["email"] == "alice@example.com"
    # No token, a wrong one, or the cookie: refused.
    assert api.get("/api/v1/me").status_code == 401
    assert api.get("/api/v1/me", headers=bearer("syda_pat_not-a-real-token")).status_code == 401
    assert alice.get("/api/v1/me").status_code == 401
    # A token doesn't open the app's own endpoints, nor make more tokens.
    assert api.get("/api/scenarios", headers=bearer(token)).status_code == 401
    assert api.post("/api/settings/tokens", headers=bearer(token), json={"name": "x"}).status_code == 401
    assert api.get("/api/settings/tokens", headers=bearer(token)).status_code == 401


def test_revoked_and_expired_tokens_stop_working(world):
    alice, api = world["alice"], world["api"]
    token = _token(alice)
    token_id = alice.get("/api/settings/tokens").json()[0]["id"]
    assert alice.delete(f"/api/settings/tokens/{token_id}").status_code == 204
    assert api.get("/api/v1/me", headers=bearer(token)).status_code == 401
    assert alice.get("/api/settings/tokens").json() == []

    old = _token(alice, expiresInDays=1)
    with database.SessionLocal() as db:
        row = db.query(ApiToken).filter(ApiToken.token_hash == tokens.hash_token(old)).one()
        row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert api.get("/api/v1/me", headers=bearer(old)).status_code == 401


def test_another_account_can_not_revoke_or_see_your_tokens(world):
    _token(world["alice"])
    token_id = world["alice"].get("/api/settings/tokens").json()[0]["id"]
    assert world["bob"].get("/api/settings/tokens").json() == []
    assert world["bob"].delete(f"/api/settings/tokens/{token_id}").status_code == 404


def test_read_scenarios_runs_results_and_data(world):
    api, token = world["api"], _token(world["alice"], scopes=["read"])
    h = bearer(token)
    scenarios = api.get("/api/v1/scenarios", headers=h).json()
    assert [(s["id"], s["tables"]) for s in scenarios] == [(world["scenario"], ["Customer", "Order"])]
    assert api.get(f"/api/v1/scenarios/{world['scenario']}", headers=h).json()["definition"]["schemas"]["Order"]
    runs = api.get("/api/v1/runs", headers=h).json()
    assert [(r["id"], r["status"], r["result"]) for r in runs] == [(world["run"], "complete", "pass")]
    one = api.get(f"/api/v1/runs/{world['run']}", headers=h).json()
    assert one["filesAvailable"] is True and one["tableRowCounts"] == {"Customer": 1, "Order": 1}
    assert one["metrics"][0]["key"] == "semantic_correctness"
    assert api.get(f"/api/v1/runs/{world['run']}/evaluation", headers=h).json()["result"] == "pass"
    table = api.get(f"/api/v1/runs/{world['run']}/download", params={"table": "Customer"}, headers=h)
    assert table.status_code == 200 and "Ada" in table.text
    whole = api.get(f"/api/v1/runs/{world['run']}/download", headers=h)
    assert whole.status_code == 200 and whole.content[:2] == b"PK"
    connections_ = api.get("/api/v1/connections", headers=h).json()
    assert connections_[0]["id"] == world["profile"] and "password" not in str(connections_).lower().replace("haspassword", "")


def test_a_read_only_token_can_not_start_runs_or_test_writes(world):
    api, h = world["api"], bearer(_token(world["alice"], scopes=["read"]))
    started = api.post(f"/api/v1/scenarios/{world['scenario']}/runs", headers=h)
    assert started.status_code == 403 and "run access" in started.json()["detail"]
    assert api.post(f"/api/v1/runs/{world['run']}/export", headers=h, json={"connectionId": world["profile"]}).status_code == 403


def test_start_a_run_of_a_saved_scenario(world):
    api, h = world["api"], bearer(_token(world["alice"]))
    started = api.post(f"/api/v1/scenarios/{world['scenario']}/runs", headers=h, json={"recordCount": 2})
    assert started.status_code == 202, started.text
    body = started.json()
    assert body["status"] == "queued" and body["scenarioId"] == world["scenario"]
    with database.SessionLocal() as db:
        job = db.get(JobRecord, body["id"])
        assert job.user_id == world["alice_id"] and job.scenario["recordCount"] == 2 and job.scenario_id == world["scenario"]
    assert api.get(f"/api/v1/runs/{body['id']}", headers=h).json()["status"] == "queued"
    assert api.post(f"/api/v1/runs/{body['id']}/cancel", headers=h).json()["status"] == "cancelled"


def test_another_accounts_token_finds_nothing(world):
    api, h = world["api"], bearer(_token(world["bob"], scopes=["read", "run", "export"]))
    assert api.get("/api/v1/scenarios", headers=h).json() == []
    assert api.get("/api/v1/runs", headers=h).json() == []
    assert api.get("/api/v1/connections", headers=h).json() == []
    for response in (
        api.get(f"/api/v1/scenarios/{world['scenario']}", headers=h),
        api.post(f"/api/v1/scenarios/{world['scenario']}/runs", headers=h),
        api.get(f"/api/v1/runs/{world['run']}", headers=h),
        api.get(f"/api/v1/runs/{world['run']}/evaluation", headers=h),
        api.get(f"/api/v1/runs/{world['run']}/download", headers=h),
        api.post(f"/api/v1/runs/{world['run']}/cancel", headers=h),
        api.post(f"/api/v1/runs/{world['run']}/export", headers=h, json={"connectionId": world["profile"], "dryRun": False}),
    ):
        assert response.status_code == 404, response.request.url
        assert "Ada" not in response.text


def _destination(world, monkeypatch):
    engine = create_engine(f"sqlite:///{world['tmp'] / 'warehouse.db'}")
    with engine.begin() as conn:
        conn.exec_driver_sql('CREATE TABLE "Customer" (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL)')
        conn.exec_driver_sql('CREATE TABLE "Order" (order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES "Customer"(customer_id))')
    monkeypatch.setattr(connections, "connection_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(connections, "saved_target", lambda db, user, profile_id: connections._profile_request(
        connections._owned_profile(db, user, profile_id), connections.SecretStr("test-only")))
    return engine


def _rows(engine):
    with engine.connect() as conn:
        return conn.exec_driver_sql('SELECT count(*) FROM "Customer"').scalar()


def test_export_is_a_test_write_unless_asked_and_allowed(world, monkeypatch):
    engine = _destination(world, monkeypatch)
    api, alice = world["api"], world["alice"]
    runner = bearer(_token(alice))
    tested = api.post(f"/api/v1/runs/{world['run']}/export", headers=runner, json={"connectionId": world["profile"]})
    assert tested.status_code == 200, tested.text
    assert tested.json()["dryRun"] is True and tested.json()["totalRows"] == 2 and _rows(engine) == 0
    refused = api.post(f"/api/v1/runs/{world['run']}/export", headers=runner, json={"connectionId": world["profile"], "dryRun": False})
    assert refused.status_code == 403 and "export access" in refused.json()["detail"] and _rows(engine) == 0

    exporter = bearer(_token(alice, scopes=["read", "run", "export"]))
    written = api.post(f"/api/v1/runs/{world['run']}/export", headers=exporter,
                       json={"connectionId": world["profile"], "dryRun": False, "tables": ["Customer"]})
    assert written.status_code == 200 and written.json()["tablesExported"] == ["Customer"] and _rows(engine) == 1


def test_the_api_describes_itself(world):
    document = world["api"].get("/api/v1/openapi.json").json()
    assert set(document["paths"]) >= {"/api/v1/runs/{run_id}/export", "/api/v1/scenarios/{scenario_id}/runs"}
    assert all(path.startswith("/api/v1/") for path in document["paths"])
    assert document["components"]["securitySchemes"]["token"]["scheme"] == "bearer"
