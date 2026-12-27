"""The chat agent adds, changes and removes a scenario's evaluations; the chat shows what changed and can undo it."""

import asyncio
import copy
import json

import pytest
from fastapi import HTTPException

from app import chat_drafts
from app.agents.scenario_agent import DOMAIN_TEMPLATES, compile_scenario_agent
from app.api import agent, conversations
from app.evaluation_changes import CheckToAdd, SettingChange, apply_changes, describe_check, summary
from app.models.entities import ChatConversation
from app.models.scenario import ChatDraft, ChatResponse, ScenarioConfiguration
from test_chat_multiple_scenarios import PROVIDER, chat_db  # noqa: F401  (fixture)
from test_chat_stream import RequestConnection, decode_events
from test_scenario_agent_mocked import _ScenarioToolTestModel, _fake_llm

AGE_CHECK = {"name": "adult_patients", "kind": "custom_rule", "table": "Patient", "expression": "dob is not None"}


def claims() -> dict:
    return ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]).model_dump(by_alias=True)


def test_adding_a_check_keeps_its_meaning_and_must_pass():
    updated, changes, errors = apply_changes(
        claims(), add=[CheckToAdd(check=AGE_CHECK, meaning="Every patient has a date of birth", mode="must_pass")],
    )
    assert errors == []
    assert updated["checks"][-1] == AGE_CHECK
    assert updated["evaluations"]["check:adult_patients"] == {"description": "Every patient has a date of birth", "mustPass": True}
    assert changes == [{"action": "added", "label": "Every patient has a date of birth", "mode": "Must pass"}]
    assert summary(updated)["checks"][-1] == {"name": "adult_patients", "meaning": "Every patient has a date of birth", "mode": "must_pass"}


def test_switching_built_ins_and_removing_a_check():
    updated, changes, errors = apply_changes(
        claims(),
        remove=["claim_status_values"],
        settings=[SettingChange(target="privacy_leakage", mode="off"),
                  SettingChange(target="referential_integrity", mode="report"),
                  SettingChange(target="claim_before_payment", mode="must_pass"),
                  SettingChange(target="scenario_coverage", mode="must_pass")],  # already so: no change listed
    )
    assert errors == []
    assert "claim_status_values" not in {check["name"] for check in updated["checks"]}
    assert updated["evaluations"] == {
        "privacy_leakage": {"enabled": False},
        "referential_integrity": {"mustPass": False},
        "check:claim_before_payment": {"mustPass": True},
    }
    assert [change["action"] for change in changes] == ["removed", "setting", "setting", "setting"]
    assert changes[1] == {"action": "setting", "label": "No copied real rows", "mode": "Off"}
    assert changes[0]["label"].startswith("Claim.status is one of")


def test_turning_an_evaluation_back_on_drops_the_setting():
    scenario = {**claims(), "evaluations": {"privacy_leakage": {"enabled": False}}}
    updated, changes, _ = apply_changes(scenario, settings=[SettingChange(target="privacy_leakage", mode="report")])
    assert updated["evaluations"] == {}
    assert changes[0]["mode"] == "Report only"


@pytest.mark.parametrize("kwargs,message", [
    ({"remove": ["no_such_check"]}, "no check named"),
    ({"settings": [SettingChange(target="tone", mode="off")]}, "Unknown evaluation"),
    ({"settings": [SettingChange(target="claim_before_payment", mode="off")]}, "can't be switched off"),
])
def test_mistakes_change_nothing(kwargs, message):
    scenario = claims()
    updated, changes, errors = apply_changes(scenario, **kwargs)
    assert updated is scenario and changes == []
    assert message in errors[0]


def test_sentences_match_studio():
    assert describe_check({"kind": "temporal_order", "before": "Claim.claim_date", "after": "Payment.payment_date"}) \
        == "Claim.claim_date comes before Payment.payment_date"


def test_agent_changes_evaluations_and_returns_what_to_undo(monkeypatch):
    model = _ScenarioToolTestModel(
        tool_name="change_evaluations",
        tool_args={"change": {
            "add_checks": [{"check": AGE_CHECK, "meaning": "Every patient has a date of birth"}],
            "settings": [{"target": "privacy_leakage", "mode": "off"}],
        }},
        final_message="Added the check and switched off the privacy test.",
    )
    _fake_llm(monkeypatch, model)
    base = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])
    response = asyncio.run(compile_scenario_agent(
        prompt="add a check that every patient has a date of birth and turn off privacy",
        provider_selection=PROVIDER, drafts={"a1": base},
    ))
    assert [draft.draft_id for draft in response.scenarios] == ["a1"]
    changed = response.scenarios[0].scenario
    assert changed.checks[-1].name == "adult_patients"
    assert changed.evaluations["privacy_leakage"].enabled is False
    assert changed.schemas == base.schemas
    entry = response.evaluation_changes["a1"]
    assert [change["action"] for change in entry["changes"]] == ["added", "setting"]
    assert entry["before"]["evaluations"] == {}
    assert len(entry["before"]["checks"]) == len(base.checks)


def test_agent_rejects_a_check_on_a_missing_column(monkeypatch):
    model = _ScenarioToolTestModel(
        tool_name="change_evaluations",
        tool_args={"change": {"add_checks": [{"check": {**AGE_CHECK, "expression": "shoe_size > 3"}, "meaning": "Shoe size"}]}},
        final_message="I couldn't add that.",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="add a check that shoe size is over 3", provider_selection=PROVIDER,
        drafts={"a1": ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])},
    ))
    assert response.scenarios == [] and response.evaluation_changes == {}


def test_chat_streams_the_changes_after_the_card_and_undo_restores_the_draft(monkeypatch, chat_db):  # noqa: F811
    factory, user, conversation_id = chat_db
    before = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])
    after = before.model_copy(update={"evaluations": {"privacy_leakage": {"enabled": False}}})

    async def compile_change(**_kwargs):
        return ChatResponse(
            message="Switched off the privacy test.",
            scenarios=[ChatDraft(draft_id="a1", scenario=after)],
            evaluation_changes={"a1": {"changes": [{"action": "setting", "label": "No copied real rows", "mode": "Off"}],
                                       "before": {"checks": [], "evaluations": {}}}},
        )

    monkeypatch.setattr(agent, "compile_scenario_agent", compile_change)
    request = agent.ChatStreamRequest(conversationId=conversation_id,
                                      messages=[{"role": "user", "parts": [{"type": "text", "text": "turn off privacy"}]}])

    async def exercise():
        with factory() as db:
            response = await agent.chat_with_agent(request, RequestConnection(), db, user)
            return [chunk async for chunk in response.body_iterator]

    events = decode_events(asyncio.run(exercise()))
    ids = [e["id"] for e in events if e["type"] in ("data-scenario", "data-evaluation-changes")]
    assert ids == ["scenario-a1", "evaluation-changes-a1"]
    with factory() as db:
        assert chat_drafts.load(db.get(ChatConversation, conversation_id), [])["a1"].evaluations["privacy_leakage"].enabled is False
        conversations.replace_draft(conversation_id, "a1", before, db=db, user=user)
        assert chat_drafts.load(db.get(ChatConversation, conversation_id), [])["a1"].evaluations == {}
        with pytest.raises(HTTPException) as missing:
            conversations.replace_draft(conversation_id, "zz", before, db=db, user=user)
        assert missing.value.status_code == 404


def test_conflicts_between_checks_and_with_paths():
    from app.evaluation_changes import find_conflicts

    scenario = claims()
    only = lambda values: {"name": f"status_{values[0]}", "kind": "allowed_values", "table": "Claim", "field": "status", "values": values}
    scenario["checks"] = [only(["approved"]), only(["denied"])]
    messages = [conflict["message"] for conflict in find_conflicts(scenario)]
    assert any("allow no value in common for Claim.status" in m for m in messages)
    # The claims starter has a denied path, which the approved-only check forbids.
    assert any("doesn't allow denied, but the" in m for m in messages)

    looped = claims()
    looped["checks"] = [
        {"name": "a", "kind": "temporal_order", "before": "Claim.claim_date", "after": "Payment.payment_date"},
        {"name": "b", "kind": "temporal_order", "before": "Payment.payment_date", "after": "Claim.claim_date"},
    ]
    circles = [c for c in find_conflicts(looped) if "go in a circle" in c["message"]]
    assert len(circles) == 1 and circles[0]["checks"] == ["a", "b"]

    assert [c for c in find_conflicts(claims()) if "circle" in c["message"] or "in common" in c["message"]] == []


def test_conflicts_read_a_list_override_as_one_of_its_values():
    from app.evaluation_changes import find_conflicts

    scenario = claims()
    denied = next(path for path in scenario["paths"] if path["overrides"].get("Claim", {}).get("status") == "denied")
    denied["overrides"]["Claim"]["status"] = ["denied", "pending"]
    scenario["checks"] = [{"name": "decided", "kind": "allowed_values", "table": "Claim", "field": "status",
                           "values": ["approved", "denied"]}]
    messages = [conflict["message"] for conflict in find_conflicts(scenario)]
    assert any("doesn't allow pending, but the" in m for m in messages)
    assert not any("doesn't allow denied" in m for m in messages)


def test_agent_reports_a_conflict_but_still_adds_the_check(monkeypatch):
    model = _ScenarioToolTestModel(
        tool_name="change_evaluations",
        tool_args={"change": {"add_checks": [{"check": {"name": "only_paid", "kind": "allowed_values", "table": "Claim",
                                                        "field": "status", "values": ["paid"]}, "meaning": "Claims are only paid"}]}},
        final_message="Added, but it conflicts with the existing status check.",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="add a check that claims are only paid", provider_selection=PROVIDER,
        drafts={"a1": ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])},
    ))
    assert response.scenarios[0].scenario.checks[-1].name == "only_paid"
    assert any("Claims are only paid" in message for message in response.evaluation_changes["a1"]["conflicts"])


def test_a_test_change_is_kept_when_the_agent_runs_out_of_requests(monkeypatch):
    import pydantic_ai

    real_limits = pydantic_ai.UsageLimits
    monkeypatch.setattr(pydantic_ai, "UsageLimits", lambda **_: real_limits(request_limit=1))
    model = _ScenarioToolTestModel(
        tool_name="change_evaluations",
        tool_args={"change": {"settings": [{"target": "privacy_leakage", "mode": "off"}]}},
        final_message="unused",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="turn off the privacy test", provider_selection=PROVIDER,
        drafts={"a1": ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])},
    ))
    assert response.message == "I changed the tests of Insurance claims: No copied real rows (Off)."
    assert response.scenarios[0].scenario.evaluations["privacy_leakage"].enabled is False


def test_other_tools_refuse_after_a_test_change(monkeypatch):
    from app.agents.scenario_agent import TESTS_CHANGED

    model = _ScenarioToolTestModel(
        tool_name="change_evaluations",
        tool_args={"change": {"settings": [{"target": "privacy_leakage", "mode": "off"}]}},
        final_message="Done.",
    )
    model.call_tools = ["change_evaluations", "propose_scenarios"]
    _fake_llm(monkeypatch, model)
    seen = []
    original = model.gen_tool_args
    model.gen_tool_args = lambda tool_def: seen.append(tool_def.name) or original(tool_def)
    response = asyncio.run(compile_scenario_agent(
        prompt="turn off the privacy test", provider_selection=PROVIDER,
        drafts={"a1": ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])},
    ))
    assert response.shortlist is None
    assert "Don't call more tools" in TESTS_CHANGED


def _fake_drafter(monkeypatch, output):
    import syda.llm
    from pydantic_ai import Agent
    from pydantic_ai.models.test import TestModel

    class FakeLLMClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def create_agent(self, output_type, system_prompt="", retries=3):
            return Agent(TestModel(custom_output_args=output), output_type=output_type, system_prompt=system_prompt, retries=retries)

    monkeypatch.setattr(syda.llm, "LLMClient", FakeLLMClient)


def test_a_rule_in_words_becomes_a_validated_check(monkeypatch):
    from app.agents.scenario_agent import draft_check

    check = {"name": "paid_after_claim", "kind": "temporal_order", "before": "Claim.claim_date", "after": "Payment.payment_date"}
    _fake_drafter(monkeypatch, {"status": "check", "meaning": "Payment comes after the claim", "check_json": json.dumps(check)})
    drafted = asyncio.run(draft_check("payments come after claims", ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]), PROVIDER))
    assert drafted["status"] == "check" and drafted["meaning"] == "Payment comes after the claim"
    assert drafted["check"] == check


def test_a_check_on_a_missing_column_is_not_returned(monkeypatch):
    from app.agents.scenario_agent import draft_check

    _fake_drafter(monkeypatch, {"status": "check", "meaning": "x", "check_json": json.dumps({
        "name": "shoe", "kind": "custom_rule", "table": "Claim", "expression": "shoe_size > 3"})})
    with pytest.raises(Exception):
        asyncio.run(draft_check("shoes", ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]), PROVIDER))


def test_a_total_that_adds_up_reads_as_a_sentence_and_goes_with_its_table():
    from app.agents.scenario_agent import SYSTEM_PROMPT

    assert describe_check({"kind": "sum_matches", "total": "Claim.total_billed", "parts": "ClaimLine.billed_amount"}) \
        == "Claim.total_billed is the sum of ClaimLine.billed_amount over its ClaimLine rows"
    assert "kind='sum_matches'" in SYSTEM_PROMPT


def test_the_chat_ai_is_told_when_a_path_sets_a_value_the_column_does_not_allow():
    from app.agents.scenario_agent import _validate_scenario_candidate

    template = copy.deepcopy(DOMAIN_TEMPLATES[0])
    template["schemas"]["Claim"]["status"] = {"type": "text", "enum": ["approved", "denied", "pending"], "max_length": 20}
    scenario = ScenarioConfiguration.model_validate(template)
    good = scenario.model_copy(deep=True)
    good.paths[0].overrides["Claim"]["status"] = ["approved", "pending"]
    accepted, errors = _validate_scenario_candidate(good)
    assert errors == [] and accepted is not None

    bad = scenario.model_copy(deep=True)
    bad.paths[0].overrides["Claim"]["status"] = ["approved", "settled"]
    rejected, errors = _validate_scenario_candidate(bad)
    assert rejected is None
    assert "sets 'Claim.status' to a value that doesn't fit the column: 'settled' is not one of the allowed values" in errors[0]
