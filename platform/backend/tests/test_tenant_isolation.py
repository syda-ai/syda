"""Each account is its own tenant: one user can never read, change, delete or
download another user's data, and nothing user-owned is served without a login.

Uses real cookie authentication (no dependency overrides for the current user).
When you add a route, add it to ROUTES below; test_every_api_route_is_covered
fails until you do.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from app import chat_uploads, database
from app.api import generation
from app.models.entities import ChatConversation, ConnectionProfile, JobRecord, ScenarioRecord
from app.provider_settings import provider_key, save_provider_key
from app.models.entities import UserPreference

PASSWORD = "correct-horse-battery"
SECRET = "ALICE-PRIVATE-7f3a"  # appears in everything Alice owns

SCENARIO = {
    "title": f"Claims {SECRET}", "description": f"Owned by {SECRET}", "recordCount": 3,
    "secondaryMetric": {"label": "Tables", "value": "2"}, "workflow": ["Parent", "Child"],
    "rules": [f"rule {SECRET}"],
    "schemas": {
        "Parent": {"parent_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"},
        "Child": {
            "child_id": {"type": "integer", "constraints": {"primary_key": True}},
            "parent_id": "foreign_key", "__foreign_keys__": {"parent_id": "Parent.parent_id"},
        },
    },
}
STATS = {
    "causalIntegrity": "100%", "referentialIntegrity": "100%", "compliance": "100%",
    "recordsGenerated": 2, "flaggedRecords": 0, "durationSeconds": 1.0,
    "tableRowCounts": {"Parent": 1, "Child": 1}, "evaluationResult": "pass",
    "evaluationMetrics": [{"key": "semantic_correctness", "label": SECRET, "status": "pass", "value": "1", "detail": SECRET}],
}

# Every /api route, with the method(s) this suite exercises. Public routes are
# listed separately. The cross-user checks are in the tests below.
ROUTES = {
    ("GET", "/api/scenarios"), ("POST", "/api/scenarios"),
    ("GET", "/api/scenarios/{scenario_id}"), ("PUT", "/api/scenarios/{scenario_id}"), ("DELETE", "/api/scenarios/{scenario_id}"),
    ("GET", "/api/conversations"), ("POST", "/api/conversations"),
    ("GET", "/api/conversations/{conversation_id}"), ("PUT", "/api/conversations/{conversation_id}"),
    ("DELETE", "/api/conversations/{conversation_id}"), ("PUT", "/api/conversations/{conversation_id}/drafts/{draft_id}"),
    ("POST", "/api/jobs/{job_id}/retest"), ("POST", "/api/jobs/{job_id}/try-checks"),
    ("POST", "/api/agent/evaluations/draft-check"),
    ("POST", "/api/agent/chat"), ("POST", "/api/agent/chat/complete"),
    ("POST", "/api/agent/uploads"), ("GET", "/api/agent/uploads/{upload_id}"),
    ("POST", "/api/generate"), ("POST", "/api/estimate"), ("POST", "/api/validate"),
    ("GET", "/api/status/{job_id}"), ("GET", "/api/jobs"), ("GET", "/api/jobs/{job_id}"),
    ("POST", "/api/jobs/{job_id}/cancel"), ("GET", "/api/preview/{job_id}"),
    ("GET", "/api/documents/{job_id}/{table}/{name}"), ("GET", "/api/jobs/{job_id}/evaluation"),
    ("GET", "/api/jobs/{job_id}/evaluation-report"), ("GET", "/api/evaluation/{job_id}/report"),
    ("GET", "/api/download/{job_id}"),
    ("GET", "/api/connections/profiles"), ("PUT", "/api/connections/profiles/{profile_id}"),
    ("DELETE", "/api/connections/profiles/{profile_id}"), ("POST", "/api/connections/profiles/{profile_id}/schema"),
    ("POST", "/api/connections/inspect"),
    ("POST", "/api/connections/ddl"), ("POST", "/api/connections/export"),
    ("GET", "/api/settings"), ("PUT", "/api/settings"), ("POST", "/api/settings/detect"),
    ("POST", "/api/settings/credentials"), ("DELETE", "/api/settings/credentials/{provider}"),
    ("GET", "/api/settings/models/{provider}"), ("PUT", "/api/settings/models/{provider}"),
    ("PUT", "/api/settings/connection/{provider}"),
    ("GET", "/api/auth/me"), ("POST", "/api/auth/cookie/logout"),
    # Stateless: the catalog and the builder read nothing a user owns.
    ("GET", "/api/document-templates"), ("POST", "/api/document-templates/build"), ("GET", "/api/ready-made"),
    ("POST", "/api/document-templates/preview"),
    # Stores an uploaded form under the uploader's own folder; see test_template_import.
    ("POST", "/api/document-templates/import"),
    # Lists installed extensions; the same for every user.
    ("GET", "/api/features"),
    # Personal access tokens and the token-only Studio API: cross-account checks in test_api_v1.
    ("GET", "/api/settings/tokens"), ("POST", "/api/settings/tokens"), ("DELETE", "/api/settings/tokens/{token_id}"),
    ("GET", "/api/v1/me"), ("GET", "/api/v1/scenarios"), ("GET", "/api/v1/scenarios/{scenario_id}"),
    ("POST", "/api/v1/scenarios/{scenario_id}/runs"), ("GET", "/api/v1/runs"), ("GET", "/api/v1/runs/{run_id}"),
    ("POST", "/api/v1/runs/{run_id}/cancel"), ("GET", "/api/v1/runs/{run_id}/evaluation"),
    ("GET", "/api/v1/runs/{run_id}/download"), ("GET", "/api/v1/connections"), ("POST", "/api/v1/runs/{run_id}/export"),
    ("POST", "/api/v1/scenarios"), ("PUT", "/api/v1/scenarios/{scenario_id}"), ("DELETE", "/api/v1/scenarios/{scenario_id}"),
    ("POST", "/api/v1/scenarios/validate"), ("POST", "/api/v1/scenarios/estimate"), ("POST", "/api/v1/scenarios/draft"),
    ("POST", "/api/v1/runs/{run_id}/retest"), ("GET", "/api/v1/runs/{run_id}/rows"),
    ("GET", "/api/v1/runs/{run_id}/documents/{table}/{name}"), ("GET", "/api/v1/connections/{connection_id}/tables"),
    ("GET", "/api/v1/ready-made"),
}
PUBLIC = {
    ("GET", "/api/health"), ("POST", "/api/auth/register"), ("POST", "/api/auth/cookie/login"),
    ("GET", "/api/auth/registration"), ("POST", "/api/auth/email-code/request"), ("POST", "/api/auth/email-code/verify"),
}


def _login(client: TestClient, email: str) -> uuid.UUID:
    registered = client.post("/api/auth/register", json={"email": email, "password": PASSWORD, "display_name": email})
    assert registered.status_code == 201
    assert client.post("/api/auth/cookie/login", data={"username": email, "password": PASSWORD}).status_code == 204
    return uuid.UUID(registered.json()["id"])


@pytest.fixture
def tenants(real_auth_app, tmp_path, monkeypatch):
    # Jobs stay where the test puts them; no worker runs.
    monkeypatch.setattr(generation, "publish_job", lambda job_id, **kw: None)
    monkeypatch.setattr(chat_uploads, "UPLOAD_DIR", tmp_path / "chat-uploads")
    with TestClient(real_auth_app) as alice, TestClient(real_auth_app) as bob, TestClient(real_auth_app) as anonymous:
        alice_id = _login(alice, "alice@example.com")
        _login(bob, "bob@example.com")

        scenario_id = alice.post("/api/scenarios", json=SCENARIO).json()["id"]
        conversation_id = alice.post("/api/conversations", json={"title": f"Chat {SECRET}"}).json()["id"]

        complete_id, queued_id = str(uuid.uuid4()), str(uuid.uuid4())
        with database.SessionLocal() as db:
            db.add(JobRecord(id=complete_id, user_id=alice_id, status="complete", progress=100, current_stage="Done",
                             scenario=SCENARIO, scenario_id=scenario_id, stats=STATS, download_url=f"/api/download/{complete_id}"))
            db.add(JobRecord(id=queued_id, user_id=alice_id, status="queued", progress=0, current_stage="Waiting",
                             scenario=SCENARIO, provider_snapshot={"id": "offline"}))
            save_provider_key(db, alice_id, "openai", f"sk-proj-{SECRET}")
            db.add(UserPreference(user_id=alice_id, key="endpoint:openai_compatible", value=f"https://{SECRET.lower()}.example/v1"))
            db.commit()
        job_dir = tmp_path / "jobs" / complete_id
        (job_dir / "Parent").mkdir(parents=True)
        (job_dir / "Parent.csv").write_text(f"parent_id,name\n1,{SECRET}\n")
        (job_dir / "Child.csv").write_text("child_id,parent_id\n1,1\n")
        (job_dir / "Parent" / "document_1.html").write_text(f"<p>{SECRET}</p>")

        assert alice.put(f"/api/conversations/{conversation_id}", json={
            "messages": [{"role": "user", "content": f"hello {SECRET}"}], "runs": [{"jobId": complete_id}],
        }).status_code == 200
        profile_id = str(uuid.uuid4())
        assert alice.put(f"/api/connections/profiles/{profile_id}", json={
            "name": f"Warehouse {SECRET}", "dialect": "PostgreSQL", "host": "127.0.0.1", "port": 5432,
            "database": "warehouse", "username": "alice",
        }).status_code == 200

        upload = alice.post("/api/agent/uploads", files={"file": ("receipt.html", f"<p>{SECRET}</p>".encode())})
        assert upload.status_code == 200, upload.text
        upload_id = upload.json()["id"]

        # Alice can reach all of it; that's the baseline for "Bob can't".
        assert alice.get(f"/api/agent/uploads/{upload_id}").status_code == 200
        assert alice.get(f"/api/preview/{complete_id}").status_code == 200
        assert alice.get(f"/api/documents/{complete_id}/Parent/document_1.html").status_code == 200
        assert alice.get(f"/api/download/{complete_id}").status_code == 200

        yield {
            "alice": alice, "bob": bob, "anonymous": anonymous, "alice_id": alice_id,
            "scenario": scenario_id, "conversation": conversation_id, "complete": complete_id,
            "queued": queued_id, "profile": profile_id, "upload": upload_id,
        }


def _never_leaks(response):
    assert SECRET not in response.text and SECRET.lower() not in response.text, response.request.url


def test_every_api_route_is_covered(real_auth_app):
    routes = {
        (method.upper(), path)
        for path, operations in real_auth_app.openapi()["paths"].items() if path.startswith("/api/")
        for method in operations
    }
    assert routes - ROUTES - PUBLIC == set(), "Add new routes to the isolation suite"


def test_other_users_records_are_not_found(tenants):
    bob, t = tenants["bob"], tenants
    not_found = [
        bob.get(f"/api/scenarios/{t['scenario']}"),
        bob.put(f"/api/scenarios/{t['scenario']}", json={**SCENARIO, "title": "Taken over"}),
        bob.delete(f"/api/scenarios/{t['scenario']}"),
        bob.get(f"/api/conversations/{t['conversation']}"),
        bob.put(f"/api/conversations/{t['conversation']}", json={"title": "Taken over", "messages": []}),
        bob.put(f"/api/conversations/{t['conversation']}/drafts/main", json=SCENARIO),
        bob.delete(f"/api/conversations/{t['conversation']}"),
        bob.post("/api/agent/chat", json={"conversationId": t["conversation"], "messages": [{"role": "user", "content": "hi"}]}),
        bob.get(f"/api/agent/uploads/{t['upload']}"),
        bob.post("/api/generate", json={"scenario": SCENARIO, "scenarioId": t["scenario"]}),
        bob.get(f"/api/status/{t['complete']}"),
        bob.get(f"/api/jobs/{t['complete']}"),
        bob.post(f"/api/jobs/{t['queued']}/cancel"),
        bob.post(f"/api/jobs/{t['complete']}/retest", json={}),
        bob.post(f"/api/jobs/{t['complete']}/try-checks", json={}),
        bob.get(f"/api/preview/{t['complete']}"),
        bob.get(f"/api/preview/{t['complete']}?table=Parent&column=name&value={SECRET}"),
        bob.get(f"/api/documents/{t['complete']}/Parent/document_1.html"),
        bob.get(f"/api/documents/{t['complete']}/Parent/document_1.html?download=true"),
        bob.get(f"/api/jobs/{t['complete']}/evaluation"),
        bob.get(f"/api/jobs/{t['complete']}/evaluation-report"),
        bob.get(f"/api/evaluation/{t['complete']}/report"),
        bob.get(f"/api/evaluation/{t['complete']}/report?format=html"),
        bob.get(f"/api/download/{t['complete']}"),
        bob.get(f"/api/download/{t['complete']}?table=Parent"),
        bob.get(f"/api/download/{t['complete']}?format=json"),
        bob.put(f"/api/connections/profiles/{t['profile']}", json={
            "name": "Taken over", "dialect": "PostgreSQL", "host": "127.0.0.1", "port": 5432, "database": "d", "username": "bob",
        }),
        bob.delete(f"/api/connections/profiles/{t['profile']}"),
        bob.post(f"/api/connections/profiles/{t['profile']}/schema"),
        bob.post("/api/connections/export", json={
            "jobId": t["complete"], "dialect": "PostgreSQL", "host": "127.0.0.1", "port": 5432,
            "database": "d", "username": "bob", "password": "pw",
        }),
        bob.delete("/api/settings/credentials/openai"),
        bob.get("/api/settings/models/openai"),
        bob.put("/api/settings/models/openai", json={"model": "gpt-4o-mini"}),
        bob.get("/api/settings/models/openai_compatible"),
        bob.put("/api/settings/connection/openai", json={"timeout": 30}),
    ]
    for response in not_found:
        assert response.status_code == 404, (response.request.method, response.request.url, response.text)
        _never_leaks(response)

    # The same holds on the unprefixed REST routes.
    for path in (f"/scenarios/{t['scenario']}", f"/conversations/{t['conversation']}", f"/jobs/{t['complete']}",
                 f"/download/{t['complete']}", f"/status/{t['complete']}"):
        response = bob.get(path)
        assert response.status_code == 404, path
        _never_leaks(response)


def test_lists_and_settings_show_only_your_own_data(tenants):
    bob = tenants["bob"]
    for path in ("/api/scenarios", "/api/conversations", "/api/jobs", "/api/connections/profiles"):
        response = bob.get(path)
        assert response.status_code == 200 and response.json() == [], path
    settings = bob.get("/api/settings")
    assert settings.status_code == 200
    _never_leaks(settings)
    assert not any(provider["configured"] for provider in settings.json()["providers"])
    assert all(provider["baseUrl"] is None for provider in settings.json()["providers"])
    me = bob.get("/api/auth/me").json()
    assert me["email"] == "bob@example.com"


def test_other_users_data_is_unchanged_afterwards(tenants):
    test_other_users_records_are_not_found(tenants)
    alice, t = tenants["alice"], tenants
    assert alice.get(f"/api/scenarios/{t['scenario']}").json()["title"] == SCENARIO["title"]
    conversation = alice.get(f"/api/conversations/{t['conversation']}").json()
    assert conversation["title"] == f"Chat {SECRET}" and conversation["messages"]
    assert alice.get(f"/api/jobs/{t['queued']}").json()["status"] == "queued"
    profiles = alice.get("/api/connections/profiles").json()
    assert [profile["name"] for profile in profiles] == [f"Warehouse {SECRET}"]
    with database.SessionLocal() as db:
        assert provider_key("openai", t["alice_id"], db) == f"sk-proj-{SECRET}"
        assert db.query(ScenarioRecord).count() == 1
        assert db.query(ChatConversation).count() == 1
        assert db.query(ConnectionProfile).count() == 1
        assert db.query(JobRecord).filter(JobRecord.user_id == t["alice_id"]).count() == 2


def test_bobs_own_records_stay_out_of_alices_view(tenants):
    alice, bob = tenants["alice"], tenants["bob"]
    bob_scenario = bob.post("/api/scenarios", json={**SCENARIO, "title": "Bob's"}).json()["id"]
    bob_chat = bob.post("/api/conversations", json={"title": "Bob's chat"}).json()["id"]
    assert alice.get(f"/api/scenarios/{bob_scenario}").status_code == 404
    assert alice.get(f"/api/conversations/{bob_chat}").status_code == 404
    assert [scenario["title"] for scenario in alice.get("/api/scenarios").json()] == [SCENARIO["title"]]


def test_anonymous_requests_are_refused(tenants):
    anonymous, t = tenants["anonymous"], tenants
    ids = {
        "scenario_id": t["scenario"], "conversation_id": t["conversation"], "job_id": t["complete"],
        "profile_id": t["profile"], "provider": "openai", "table": "Parent", "name": "document_1.html", "draft_id": "main",
        "upload_id": t["upload"], "token_id": str(uuid.uuid4()), "run_id": t["complete"], "connection_id": t["profile"],
    }
    for method, path in sorted(ROUTES):
        url = path.format(**ids)
        response = anonymous.request(method, url, json={})
        assert response.status_code == 401, (method, url, response.status_code)
        _never_leaks(response)
        # Newer routes (connections, features, extensions) are served under /api only.
        if not url.startswith(("/api/connections", "/api/auth", "/api/features", "/api/settings/tokens", "/api/v1/")):
            unprefixed = anonymous.request(method, url.removeprefix("/api"), json={})
            assert unprefixed.status_code == 401, (method, url)


def test_tampered_session_cookie_is_refused(tenants):
    anonymous = tenants["anonymous"]
    anonymous.cookies.set("syda_session", "not-a-real-token")
    assert anonymous.get("/api/scenarios").status_code == 401
    assert anonymous.get(f"/api/download/{tenants['complete']}").status_code == 401
