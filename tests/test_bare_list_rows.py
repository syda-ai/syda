"""A model that sends a batch of rows as a bare list still produces those rows."""

import json

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from syda.generate import SyntheticDataGenerator
from syda.schemas import ModelConfig

ROWS = [{"id": 1, "name": "Ada"}, {"id": 2, "name": "Lin"}]


def _generator(answer):
    def respond(messages, info):
        tool = info.output_tools[0].name
        return ModelResponse(parts=[ToolCallPart(tool_name=tool, args=json.dumps(answer))])

    generator = SyntheticDataGenerator(
        model_config=ModelConfig(provider="openai", model_name="gpt-4"), openai_api_key="test_key"
    )
    generator.llm_client._model = FunctionModel(respond)
    return generator


@pytest.mark.parametrize("answer", [{"response": ROWS}, ROWS], ids=["object", "bare-list"])
def test_rows_come_back_either_way(answer):
    frame = _generator(answer)._generate_data_with_llm({"id": "integer", "name": "text"}, "Make 2 people.", 2)[0]
    assert frame.to_dict("records") == ROWS


def test_a_table_too_wide_for_strict_output_is_asked_without_it():
    """Claude refuses a strict output schema it can't compile (a table of ~100 columns)."""
    from pydantic_ai.exceptions import ModelHTTPError

    calls = []

    def respond(messages, info):
        tool = info.output_tools[0]
        calls.append(tool.strict)
        if tool.strict is not False:
            raise ModelHTTPError(400, "claude-sonnet-5-5", body={"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "The compiled grammar is too large, which would cause performance issues.",
            }})
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=json.dumps({"response": ROWS}))])

    generator = SyntheticDataGenerator(
        model_config=ModelConfig(provider="anthropic", model_name="claude-sonnet-5-5"), anthropic_api_key="test_key"
    )
    generator.llm_client._model = FunctionModel(respond)
    schema = {"id": "integer", "name": "text"}
    assert generator._generate_data_with_llm(schema, "Make 2 people.", 2)[0].to_dict("records") == ROWS
    assert generator._generate_data_with_llm(schema, "Make 2 more.", 2)[0].to_dict("records") == ROWS
    # Refused once, then asked without strict output; the next batch goes straight there.
    assert calls == [None, False, False]


def test_other_provider_errors_are_not_retried_without_strict_output():
    from pydantic_ai.exceptions import ModelHTTPError

    def respond(messages, info):
        raise ModelHTTPError(400, "claude-sonnet-5-5", body={"error": {"message": "prompt is too long"}})

    generator = SyntheticDataGenerator(
        model_config=ModelConfig(provider="anthropic", model_name="claude-sonnet-5-5"), anthropic_api_key="test_key"
    )
    generator.llm_client._model = FunctionModel(respond)
    with pytest.raises(ValueError, match="prompt is too long"):
        generator._generate_data_with_llm({"id": "integer"}, "Make 1.", 1)


def test_booleans_from_the_model_are_kept():
    """True/False from a model used to become empty: the conversion only knew a few strings."""
    answer = {"response": [
        {"id": 1, "active": True}, {"id": 2, "active": False}, {"id": 3, "active": "Yes"}, {"id": 4, "active": "false"},
    ]}
    frame = _generator(answer)._generate_data_with_llm({"id": "integer", "active": "boolean"}, "Make 4.", 4)[0]
    assert frame["active"].tolist() == [True, False, True, False]
