"""A template attached in the chat becomes a document table through the chat's AI."""
import asyncio
import uuid
from pathlib import Path

import pytest

from app import chat_uploads, template_import
from app.agents.scenario_agent import DOMAIN_TEMPLATES, compile_scenario_agent
from app.api.auth import require_authenticated
from app.main import app
from app.models.scenario import ScenarioConfiguration
from pydantic_ai.models.test import TestModel
from test_generation_api import _client
from test_scenario_agent_mocked import _ScenarioToolTestModel, _fake_llm

CLAIM_FORM = (Path(__file__).parent / "fixtures" / "claim_form.pdf").read_bytes()
PROVIDER = {"agent_model": True, "id": "gemini", "model": "mock", "key": "test"}
USER = uuid.uuid4()


@pytest.fixture(autouse=True)
def folders(monkeypatch, tmp_path):
    monkeypatch.setattr(chat_uploads, "UPLOAD_DIR", tmp_path / "chat-uploads")
    monkeypatch.setattr(template_import, "FORM_DIR", tmp_path / "templates")

    async def no_model(*args, **kwargs):  # the form's labels then come from its own field names
        raise RuntimeError("no model in tests")

    monkeypatch.setattr(template_import, "_agent", lambda *args: None)
    monkeypatch.setattr(template_import, "_run_model", no_model)


def claims():
    return ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])


def ask(monkeypatch, args, *, uploads, drafts=None, message="I added the claim form."):
    _fake_llm(monkeypatch, _ScenarioToolTestModel(tool_name="add_document_from_template", tool_args=args, final_message=message))
    return asyncio.run(compile_scenario_agent(
        prompt="Use this as the claim form, one per claim",
        provider_selection=PROVIDER,
        drafts={"a1": claims()} if drafts is None else drafts,
        uploads=uploads,
        read_upload=lambda upload_id: chat_uploads.read(USER, upload_id),
        store_form=lambda pdf: template_import.save_form(USER, pdf),
    ))


def test_an_attached_form_becomes_a_document_of_the_named_table(monkeypatch):
    saved = chat_uploads.save(USER, CLAIM_FORM, "claim_form.pdf")
    response = ask(monkeypatch, {"upload_id": saved["id"], "attach_to": "claims"}, uploads=[saved])
    assert [draft.draft_id for draft in response.scenarios] == ["a1"]
    scenario = response.scenarios[0].scenario
    added = [table for table in scenario.schemas if table not in claims().schemas]
    assert len(added) == 1
    document = scenario.schemas[added[0]]
    assert document["__document_type__"] == "pdf_form"
    assert any(link.startswith("Claim.") for link in document["__foreign_keys__"].values())
    assert scenario.workflow.index(added[0]) > scenario.workflow.index("Claim")
    assert set(claims().schemas) <= set(scenario.schemas)


def test_an_unknown_table_or_upload_changes_nothing(monkeypatch):
    saved = chat_uploads.save(USER, CLAIM_FORM, "claim_form.pdf")
    assert ask(monkeypatch, {"upload_id": saved["id"], "attach_to": "Invoice"}, uploads=[saved]).scenarios == []
    other = uuid.uuid4().hex
    assert ask(monkeypatch, {"upload_id": other, "attach_to": "Claim"}, uploads=[saved]).scenarios == []


def test_with_several_scenarios_the_tool_needs_to_know_which(monkeypatch):
    saved = chat_uploads.save(USER, CLAIM_FORM, "claim_form.pdf")
    drafts = {"a1": claims(), "b2": claims()}
    assert ask(monkeypatch, {"upload_id": saved["id"], "attach_to": "Claim"}, uploads=[saved], drafts=drafts).scenarios == []
    response = ask(monkeypatch, {"upload_id": saved["id"], "attach_to": "Claim", "scenario_id": "b2"}, uploads=[saved], drafts=drafts)
    assert [draft.draft_id for draft in response.scenarios] == ["b2"]


def test_uploads_are_kept_per_account_and_found_in_messages():
    saved = chat_uploads.save(USER, CLAIM_FORM, "../claim form.pdf")
    assert saved["filename"] == "claim form.pdf" and saved["kind"] == "form"
    assert chat_uploads.load(USER, saved["id"])[1] == CLAIM_FORM
    assert chat_uploads.load(uuid.uuid4(), saved["id"]) is None
    assert chat_uploads.load(USER, "../" + saved["id"]) is None
    messages = [
        {"role": "user", "parts": [{"type": "text", "text": "hi"}, {"type": "file", "url": saved["url"], "filename": "claim form.pdf"}]},
        {"role": "assistant", "parts": [{"type": "file", "url": f"/api/agent/uploads/{uuid.uuid4().hex}"}]},
        {"role": "user", "parts": [{"type": "file", "url": "https://example.com/x.pdf"}]},
    ]
    assert chat_uploads.in_messages(messages) == [{"id": saved["id"], "filename": "claim form.pdf"}]


def test_upload_endpoint_checks_the_file_and_serves_it_only_as_a_download(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        refused = client.post("/api/agent/uploads", files={"file": ("notes.txt", b"just text")})
        assert refused.status_code == 422
        kept = client.post("/api/agent/uploads", files={"file": ("claim_form.pdf", CLAIM_FORM)})
        assert kept.status_code == 200, kept.text
        body = kept.json()
        assert body["kind"] == "form" and body["url"] == f"/api/agent/uploads/{body['id']}"
        served = client.get(body["url"])
        assert served.status_code == 200 and served.content == CLAIM_FORM
        assert served.headers["content-type"] == "application/octet-stream"
        assert served.headers["content-disposition"].startswith("attachment")
        app.dependency_overrides[require_authenticated] = lambda: type("U", (), {"id": uuid.uuid4()})()
        assert client.get(body["url"]).status_code == 404


def test_a_question_about_which_table_reaches_the_user(monkeypatch):
    saved = chat_uploads.save(USER, CLAIM_FORM, "claim_form.pdf")
    question = "Which table should get this form: one per Claim or one per Payment?"
    _fake_llm(monkeypatch, TestModel(call_tools=[], custom_output_args={"message": question}))
    response = asyncio.run(compile_scenario_agent(
        prompt="Add this template as a document.", provider_selection=PROVIDER, drafts={"a1": claims()},
        uploads=[saved], read_upload=lambda upload_id: chat_uploads.read(USER, upload_id),
    ))
    assert response.message == question and response.scenarios == []
