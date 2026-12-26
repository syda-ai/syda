"""The scenarios a chat holds. A chat can hold several; each has a draft id.

Chats from before this had one scenario; it keeps the draft id "main", and its
transcript part id "scenario".
"""
from __future__ import annotations

import uuid
from typing import Any, Optional

from .models.entities import ScenarioRecord
from .models.scenario import ScenarioConfiguration

MAIN = "main"
PART_PREFIX = "scenario-"


def new_draft_id() -> str:
    return uuid.uuid4().hex[:8]


def part_id(draft_id: str) -> str:
    return "scenario" if draft_id == MAIN else f"{PART_PREFIX}{draft_id}"


def draft_id_of(part: dict[str, Any]) -> str:
    value = part.get("id")
    return value[len(PART_PREFIX):] if isinstance(value, str) and value.startswith(PART_PREFIX) and len(value) > len(PART_PREFIX) else MAIN


def is_usable(scenario: Optional[ScenarioConfiguration]) -> bool:
    return bool(
        scenario
        and len(scenario.workflow) >= 2
        and scenario.rules
        and scenario.schemas
        and all(isinstance(table, dict) and table for table in scenario.schemas.values())
    )


def _parse(data: Any) -> Optional[ScenarioConfiguration]:
    if not isinstance(data, dict):
        return None
    try:
        scenario = ScenarioConfiguration.model_validate(data)
    except Exception:
        return None
    return scenario if is_usable(scenario) else None


def from_transcript(messages: list[dict[str, Any]]) -> dict[str, ScenarioConfiguration]:
    """Latest version of each draft in the transcript, ordered by when it was last shown."""
    drafts: dict[str, ScenarioConfiguration] = {}
    for message in messages:
        for part in message.get("parts", []) if isinstance(message, dict) else []:
            if isinstance(part, dict) and part.get("type") == "data-scenario":
                scenario = _parse(part.get("data"))
                if scenario is not None:
                    key = draft_id_of(part)
                    drafts.pop(key, None)
                    drafts[key] = scenario
    return drafts


def stored(conversation: Any) -> list[dict[str, Any]]:
    """The conversation's saved drafts: [{draftId, scenarioId, scenario}], most recently changed last."""
    entries = getattr(conversation, "scenario_drafts", None)
    if isinstance(entries, list) and entries:
        return [entry for entry in entries if isinstance(entry, dict) and entry.get("draftId")]
    # A chat from before several scenarios: its one draft is "main".
    draft = getattr(conversation, "scenario_draft", None)
    if isinstance(draft, dict):
        return [{"draftId": MAIN, "scenarioId": getattr(conversation, "scenario_id", None), "scenario": draft}]
    return []


def load(conversation: Any, messages: list[dict[str, Any]]) -> dict[str, ScenarioConfiguration]:
    """Every draft in a chat, most recently changed last. Saved drafts win over the transcript."""
    drafts = from_transcript(messages)
    for entry in stored(conversation) if conversation is not None else []:
        scenario = _parse(entry.get("scenario"))
        if scenario is not None:
            drafts.pop(entry["draftId"], None)
            drafts[entry["draftId"]] = scenario
    return drafts


def upsert(conversation: Any, draft_id: str, scenario: dict[str, Any], scenario_id: Optional[str] = None) -> None:
    """Save one draft's latest version and move it to the end (most recent). Keeps its saved-scenario link."""
    entries = [dict(entry) for entry in stored(conversation)]
    previous = next((entry for entry in entries if entry["draftId"] == draft_id), None)
    entries = [entry for entry in entries if entry["draftId"] != draft_id]
    entries.append({
        "draftId": draft_id,
        "scenarioId": scenario_id or (previous or {}).get("scenarioId"),
        "scenario": scenario,
    })
    conversation.scenario_drafts = entries  # a new list, so SQLAlchemy sees the change
    # Older readers see the most recently changed draft.
    conversation.scenario_draft = scenario
    conversation.draft_version = (conversation.draft_version or 0) + 1


def update_linked(conversation: Any, scenario_id: str, scenario: dict[str, Any]) -> bool:
    """A saved scenario changed (e.g. in the editor): update the chat drafts linked to it, in place."""
    entries = getattr(conversation, "scenario_drafts", None)
    if not isinstance(entries, list):
        return False
    changed = False
    updated = []
    for entry in entries:
        if isinstance(entry, dict) and entry.get("scenarioId") == scenario_id and entry.get("scenario") != scenario:
            entry = {**entry, "scenario": scenario}
            changed = True
        updated.append(entry)
    if changed:
        conversation.scenario_drafts = updated
        conversation.scenario_draft = updated[-1].get("scenario") if isinstance(updated[-1], dict) else scenario
        conversation.draft_version = (conversation.draft_version or 0) + 1
    return changed


def linked_scenario(db: Any, conversation: Any, draft_id: str) -> tuple[Optional[str], Optional[ScenarioRecord]]:
    """The saved scenario of one draft: the id the chat remembers, and the record (None once it is deleted)."""
    entry = next((entry for entry in stored(conversation) if entry["draftId"] == draft_id), {})
    linked_id = entry.get("scenarioId") or (conversation.scenario_id if draft_id == MAIN else None)
    if not linked_id:
        return None, None
    return linked_id, db.query(ScenarioRecord).filter(
        ScenarioRecord.id == linked_id, ScenarioRecord.user_id == conversation.user_id
    ).first()


def save(db: Any, conversation: Any, draft_id: str, scenario: dict[str, Any]) -> Optional[str]:
    """Save a draft in the chat and in the Scenarios list, creating its saved scenario the first time.

    Returns the saved scenario's id. A scenario the person deleted stays deleted until the chat changes it.
    """
    previous = next((entry.get("scenario") for entry in stored(conversation) if entry["draftId"] == draft_id), None)
    linked_id, record = linked_scenario(db, conversation, draft_id)
    if record is None and linked_id and previous == scenario:
        upsert(conversation, draft_id, scenario)
        return None
    if record is None:
        record = ScenarioRecord(id=str(uuid.uuid4()), user_id=conversation.user_id, conversation_id=conversation.id)
        record.apply(scenario)
        db.add(record)
    elif record.configuration != scenario:
        record.apply(scenario)
    upsert(conversation, draft_id, scenario, scenario_id=record.id)
    if draft_id == MAIN:
        conversation.scenario_id = record.id
    return record.id
