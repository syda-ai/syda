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
