"""A scenario's generation settings reach the model config and the scenario engine."""

import pytest
from pydantic import ValidationError

from app.models.scenario import ScenarioConfiguration
from app.provider_settings import provider_model_config
from app.services import generation


def _scenario(**generation_settings):
    data = {
        "title": "Claims",
        "description": "Claims",
        "recordCount": 1000,
        "secondaryMetric": {"label": "Tables", "value": "2"},
        "workflow": ["Patient", "Claim"],
        "rules": [],
    }
    if generation_settings:
        data["generation"] = generation_settings
    return ScenarioConfiguration.model_validate(data)


PROVIDER = {"id": "anthropic", "model": "claude-haiku-4-5", "key": "k"}


def test_unset_settings_keep_studio_defaults(monkeypatch):
    monkeypatch.setenv("GENERATION_MAX_TOKENS", "16384")
    settings, engine = generation.generation_options(_scenario())
    assert settings == {"max_tokens": 16384} and engine == {}
    config = provider_model_config(PROVIDER, **settings)
    assert config.generation_mode == "auto" and config.codegen_threshold == 500


def test_chosen_settings_reach_the_model_config_and_engine(monkeypatch):
    monkeypatch.setenv("GENERATION_MAX_TOKENS", "16384")
    scenario = _scenario(method="codegen", codegenThreshold=200, rowsPerCall=20,
                         temperature=0.2, topP=0.9, maxTokens=4000)
    settings, engine = generation.generation_options(scenario)
    config = provider_model_config(PROVIDER, **settings)
    assert config.generation_mode == "codegen"
    assert config.codegen_threshold == 200
    assert (config.temperature, config.top_p, config.max_tokens) == (0.2, 0.9, 4000)
    assert engine == {"batch_size": 20}


def test_max_tokens_never_exceed_the_server_limit(monkeypatch):
    monkeypatch.setenv("GENERATION_MAX_TOKENS", "8000")
    settings, _ = generation.generation_options(_scenario(maxTokens=100_000))
    assert settings["max_tokens"] == 8000


def test_scenario_temperature_overrides_the_connection():
    provider = {**PROVIDER, "options": {"temperature": 0.9}}
    settings, _ = generation.generation_options(_scenario(temperature=0.1))
    assert provider_model_config(provider, **settings).temperature == 0.1
    settings, _ = generation.generation_options(_scenario(method="auto"))
    assert provider_model_config(provider, **settings).temperature == 0.9


@pytest.mark.parametrize("bad", [{"method": "fast"}, {"rowsPerCall": 0}, {"rowsPerCall": 500}, {"temperature": 2}, {"codegenThreshold": 0}])
def test_out_of_range_settings_are_refused(bad):
    with pytest.raises(ValidationError):
        _scenario(**bad)


def test_settings_round_trip_in_the_saved_format():
    scenario = _scenario(method="direct", rowsPerCall=25)
    dumped = scenario.model_dump(by_alias=True, exclude_none=True)
    assert dumped["generation"] == {"method": "direct", "codegenThreshold": 500, "rowsPerCall": 25}
    assert ScenarioConfiguration.model_validate(dumped).generation.rows_per_call == 25


def test_scenarios_saved_with_top_k_or_seed_still_load():
    """Top-k and Seed were removed from Studio; scenarios saved with them must still open."""
    settings, _ = generation.generation_options(_scenario(temperature=0.3, topK=40, seed=7))
    assert settings["temperature"] == 0.3
    assert "top_k" not in settings and "seed" not in settings
