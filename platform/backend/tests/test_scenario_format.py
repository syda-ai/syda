"""Saved scenarios carry a format version, so later releases can keep loading them."""
import pytest
from pydantic import ValidationError

from app.models import scenario as scenario_model
from app.models.scenario import SCENARIO_FORMAT_VERSION, ScenarioConfiguration

BASE = {"title": "Claims", "description": "d", "secondaryMetric": {"label": "x", "value": "1"},
        "workflow": ["Member", "Claim"], "rules": []}


def test_a_scenario_saved_before_versions_loads_as_version_1_and_saves_the_version():
    loaded = ScenarioConfiguration.model_validate(BASE)
    assert loaded.format_version == SCENARIO_FORMAT_VERSION == 1
    assert loaded.model_dump()["formatVersion"] == 1


def test_a_scenario_from_a_newer_syda_is_refused_in_words():
    with pytest.raises(ValidationError, match="newer version of Syda"):
        ScenarioConfiguration.model_validate({**BASE, "formatVersion": SCENARIO_FORMAT_VERSION + 1})


def test_older_formats_go_through_each_migration(monkeypatch):
    monkeypatch.setattr(scenario_model, "SCENARIO_FORMAT_VERSION", 3)
    monkeypatch.setattr(scenario_model, "SCENARIO_MIGRATIONS", {
        1: lambda d: {**d, "title": d["title"] + " v2"},
        2: lambda d: {**d, "title": d["title"] + " v3"},
    })
    migrated = scenario_model.migrate_scenario({**BASE, "formatVersion": 1})
    assert migrated["title"] == "Claims v2 v3" and migrated["formatVersion"] == 3


def test_the_chat_model_never_sees_the_version_field():
    assert "formatVersion" not in str(ScenarioConfiguration.model_json_schema())
