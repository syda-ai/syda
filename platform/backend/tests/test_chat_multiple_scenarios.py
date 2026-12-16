"""A chat can hold several scenarios: the agent adds, targets and brainstorms them; saves link back per draft."""

import asyncio
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import chat_drafts, database
from app.agents.scenario_agent import DOMAIN_TEMPLATES, compile_scenario_agent
from app.api import agent, scenarios as scenarios_api
from app.models.entities import ChatConversation, ScenarioRecord
from app.models.scenario import ChatDraft, ChatResponse, ScenarioConfiguration, ScenarioIdea
from app.models.user import User
from test_chat_stream import RequestConnection, decode_events
from test_scenario_agent_mocked import _ScenarioToolTestModel, _fake_llm

PROVIDER = {"agent_model": True, "id": "gemini", "model": "mock", "key": "test"}


def claims():
    return ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])


def other():
    return ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[1])


# --- The agent -------------------------------------------------------------

def test_update_changes_only_the_named_scenario(monkeypatch):
    model = _ScenarioToolTestModel(
        tool_name="update_scenario_draft",
        tool_args={"scenario_id": "a1", "recordCount": 77},
        final_message="I set the claims scenario to 77 instances.",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="Set the claims scenario to 77 instances",
        provider_selection=PROVIDER,
        drafts={"a1": claims(), "b2": other()},
    ))
    assert [draft.draft_id for draft in response.scenarios] == ["a1"]
    assert response.scenarios[0].scenario.record_count == 77
    assert response.scenarios[0].scenario.schemas == claims().schemas


def test_update_without_a_scenario_id_is_refused_when_the_chat_has_several(monkeypatch):
    model = _ScenarioToolTestModel(
        tool_name="update_scenario_draft",
        tool_args={"recordCount": 77},
        final_message="Which scenario do you mean?",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="Set it to 77 instances",
        provider_selection=PROVIDER,
        drafts={"a1": claims(), "b2": other()},
    ))
    assert response.scenarios == []


def test_create_adds_a_new_scenario_next_to_the_others(monkeypatch):
    candidate = claims().model_copy(update={"record_count": 30})
    model = _ScenarioToolTestModel(
        tool_name="create_scenario_draft",
        tool_args=candidate.model_dump(by_alias=True),
        final_message="I added a second scenario.",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="Also create a claims scenario with 30 instances",
        provider_selection=PROVIDER,
        drafts={"a1": other()},
    ))
    assert len(response.scenarios) == 1
    new_id = response.scenarios[0].draft_id
    assert new_id != "a1" and len(new_id) == 8
    assert response.scenarios[0].scenario.record_count == 30


def test_brainstorm_shows_a_shortlist_and_creates_nothing(monkeypatch):
    ideas = [
        {"title": "Claims adjudication", "description": "Claims approved or denied", "outcomes": ["approved 70%", "denied 30%"], "tables": ["Claim"]},
        {"title": "Member enrollment", "description": "New members join a plan", "outcomes": [], "tables": ["Member", "Plan"]},
    ]
    model = _ScenarioToolTestModel(
        tool_name="propose_scenarios",
        tool_args={"ideas": ideas},
        final_message="Here are two scenarios to consider. Which should I create?",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="What scenarios should I create for health insurance claims?",
        provider_selection=PROVIDER,
    ))
    assert [idea.title for idea in response.shortlist] == ["Claims adjudication", "Member enrollment"]
    assert response.scenario is None and response.scenarios == []


# --- Draft bookkeeping ------------------------------------------------------

def test_transcript_drafts_by_id_most_recent_last():
    first, second = claims().model_dump(by_alias=True), other().model_dump(by_alias=True)
    messages = [
        {"role": "assistant", "parts": [{"type": "data-scenario", "id": "scenario", "data": first}]},
        {"role": "assistant", "parts": [
            {"type": "data-scenario", "id": "scenario-b2", "data": second},
            {"type": "data-scenario", "id": "scenario-c3", "data": second},
        ]},
        {"role": "assistant", "parts": [{"type": "data-scenario", "id": "scenario", "data": {**first, "recordCount": 5}}]},
    ]
    drafts = chat_drafts.from_transcript(messages)
    assert list(drafts) == ["b2", "c3", "main"]
    assert drafts["main"].record_count == 5


def test_saved_drafts_win_and_keep_their_link():
    conversation = ChatConversation(messages=[], runs=[])
    chat_drafts.upsert(conversation, "a1", claims().model_dump(by_alias=True), scenario_id="s-1")
    chat_drafts.upsert(conversation, "b2", other().model_dump(by_alias=True))
    chat_drafts.upsert(conversation, "a1", {**claims().model_dump(by_alias=True), "recordCount": 9})
    assert [entry["draftId"] for entry in conversation.scenario_drafts] == ["b2", "a1"]
    assert conversation.scenario_drafts[-1]["scenarioId"] == "s-1"
    assert conversation.scenario_draft["recordCount"] == 9
    transcript = [{"role": "assistant", "parts": [{"type": "data-scenario", "id": "scenario-a1", "data": claims().model_dump(by_alias=True)}]}]
    assert chat_drafts.load(conversation, transcript)["a1"].record_count == 9


# --- Endpoints ---------------------------------------------------------------

@pytest.fixture
def chat_db(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'chat.db'}")
    database.Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    user = User(id=uuid.uuid4(), email="multi@example.com", hashed_password="test-only",
                is_active=True, is_superuser=False, is_verified=True, display_name="Multi")
    conversation_id = str(uuid.uuid4())
    with factory() as db:
        db.add(user)
        conversation = ChatConversation(id=conversation_id, user_id=user.id, title="Multi", messages=[], runs=[])
        chat_drafts.upsert(conversation, "a1", claims().model_dump(by_alias=True))
        db.add(conversation)
        db.commit()
    monkeypatch.setattr(agent, "SessionLocal", factory)
    monkeypatch.setattr(agent, "resolve_provider", lambda *_: {"id": "test"})
    monkeypatch.setattr(agent, "CHAT_HEARTBEAT_SECONDS", 0.01)
    yield factory, user, conversation_id
    engine.dispose()


def test_chat_turn_streams_and_saves_each_draft_and_the_shortlist(monkeypatch, chat_db):
    factory, user, conversation_id = chat_db
    seen = {}

    async def compile_two(**kwargs):
        seen.update(kwargs)
        return ChatResponse(
            message="Added enrollment and changed claims.",
            scenario=other(),
            scenarios=[ChatDraft(draft_id="a1", scenario=claims().model_copy(update={"record_count": 12})),
                       ChatDraft(draft_id="n9", scenario=other())],
            shortlist=[ScenarioIdea(title="Fraud review")],
        )

    monkeypatch.setattr(agent, "compile_scenario_agent", compile_two)
    request = agent.ChatStreamRequest(conversationId=conversation_id,
                                      messages=[{"role": "user", "parts": [{"type": "text", "text": "Add enrollment"}]}])

    async def exercise():
        with factory() as db:
            response = await agent.chat_with_agent(request, RequestConnection(), db, user)
            return [chunk async for chunk in response.body_iterator]

    events = decode_events(asyncio.run(exercise()))
    assert list(seen["drafts"]) == ["a1"]
    assert [e["id"] for e in events if e["type"] == "data-scenario"] == ["scenario-a1", "scenario-n9"]
    assert next(e for e in events if e["type"] == "data-shortlist")["data"]["ideas"][0]["title"] == "Fraud review"
    with factory() as db:
        conversation = db.get(ChatConversation, conversation_id)
        assert [entry["draftId"] for entry in conversation.scenario_drafts] == ["a1", "n9"]
        assert conversation.scenario_drafts[0]["scenario"]["recordCount"] == 12
        part_ids = [part.get("id") for part in conversation.messages[-1]["parts"]]
        assert part_ids[1:] == ["scenario-a1", "scenario-n9", "shortlist"]


def test_saving_a_scenario_links_its_draft_and_editor_changes_flow_back(chat_db):
    factory, user, conversation_id = chat_db
    with factory() as db:
        chat_drafts.upsert(db.get(ChatConversation, conversation_id), "b2", other().model_dump(by_alias=True))
        db.commit()
        saved = scenarios_api.create_scenario(claims(), conversation_id=conversation_id, draft_id="a1", db=db, user=user)
        conversation = db.get(ChatConversation, conversation_id)
        assert {entry["draftId"]: entry["scenarioId"] for entry in conversation.scenario_drafts} == {"b2": None, "a1": saved["id"]}
        assert conversation.scenario_id is None  # only chats from before several scenarios link one directly
        # The editor saves without the chat: the linked draft follows, the other stays.
        scenarios_api.update_scenario(saved["id"], claims().model_copy(update={"record_count": 41}),
                                      conversation_id=None, draft_id=None, db=db, user=user)
        db.expire_all()
        conversation = db.get(ChatConversation, conversation_id)
        by_id = {entry["draftId"]: entry["scenario"] for entry in conversation.scenario_drafts}
        assert by_id["a1"]["recordCount"] == 41
        assert by_id["b2"] == other().model_dump(by_alias=True)
        assert db.get(ScenarioRecord, saved["id"]).configuration["recordCount"] == 41


def test_history_names_the_chat_each_run_came_from(chat_db):
    from app.api import generation
    factory, user, conversation_id = chat_db
    with factory() as db:
        conversation = db.get(ChatConversation, conversation_id)
        conversation.runs = [{"jobId": "job-1", "messageId": "m1", "draftId": "a1"}]
        db.commit()
        saved = conversation.updated_at
        chats = generation._chats_by_job(db, user, since=saved)
        # The listed runs are all newer than this chat's last change, so it isn't read.
        assert generation._chats_by_job(db, user, since=saved + timedelta(hours=1)) == {}
        assert generation._chats_by_job(db, user, since=None) == {}
    assert chats == {"job-1": {"id": conversation_id, "title": "Multi"}}
