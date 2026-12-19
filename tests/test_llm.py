"""
Tests for the llm module (pydantic-ai backend).
"""
import pytest
from unittest.mock import patch, MagicMock

from syda.llm import LLMClient, create_llm_client
from syda.schemas import ModelConfig


from pydantic_ai.models import Model


def _mock_model():
    return MagicMock(spec=Model)


class TestLLMClientInit:
    """LLMClient initialises correctly for every supported provider."""

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_default_config(self, mock_build):
        client = LLMClient()
        assert client.model_config.provider == "anthropic"
        mock_build.assert_called_once()

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_openai_provider(self, mock_build):
        config = ModelConfig(provider="openai", model_name="gpt-4o")
        client = LLMClient(model_config=config)
        assert client.model_config == config
        mock_build.assert_called_once_with(config)

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_anthropic_provider(self, mock_build):
        config = ModelConfig(provider="anthropic", model_name="claude-haiku-4-5-20251001")
        client = LLMClient(model_config=config)
        assert client.model_config == config

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_gemini_provider(self, mock_build):
        config = ModelConfig(provider="gemini", model_name="gemini-2.0-flash")
        client = LLMClient(model_config=config)
        assert client.model_config == config

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_dict_model_config(self, mock_build):
        client = LLMClient(model_config={"provider": "openai", "model_name": "gpt-4o-mini"})
        assert client.model_config.provider == "openai"
        assert client.model_config.model_name == "gpt-4o-mini"

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_api_keys_set_env_vars(self, mock_build):
        import os
        LLMClient(
            model_config=ModelConfig(provider="openai", model_name="gpt-4o"),
            openai_api_key="test-openai",
            anthropic_api_key="test-anthropic",
        )
        assert os.environ.get("OPENAI_API_KEY") == "test-openai"
        assert os.environ.get("ANTHROPIC_API_KEY") == "test-anthropic"

    def test_no_client_attribute(self):
        """LLMClient must NOT expose a .client attribute (instructor is gone)."""
        with patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model()):
            client = LLMClient()
        assert not hasattr(client, "client")


class TestCreateAgent:
    """LLMClient.create_agent returns a usable pydantic-ai Agent."""

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_returns_agent(self, mock_build):
        from pydantic_ai import Agent

        client = LLMClient()
        agent = client.create_agent(output_type=str, system_prompt="test")
        assert isinstance(agent, Agent)

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_create_agent_with_system_prompt(self, mock_build):
        from pydantic_ai import Agent

        client = LLMClient()
        agent = client.create_agent(output_type=list, system_prompt="You are helpful.")
        assert isinstance(agent, Agent)


class TestGetModelSettings:
    """LLMClient.get_model_settings extracts ModelConfig parameters correctly."""

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_returns_none_when_no_settings(self, _):
        client = LLMClient(model_config=ModelConfig())
        assert client.get_model_settings() is None

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_temperature_included(self, _):
        config = ModelConfig(provider="openai", model_name="gpt-4o", temperature=0.7)
        client = LLMClient(model_config=config)
        settings = client.get_model_settings()
        assert settings is not None
        assert settings.get("temperature") == 0.7

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_max_tokens_included(self, _):
        config = ModelConfig(provider="openai", model_name="gpt-4o", max_tokens=1024)
        client = LLMClient(model_config=config)
        settings = client.get_model_settings()
        assert settings is not None
        assert settings.get("max_tokens") == 1024

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_max_tokens_to_sample_as_max_tokens(self, _):
        config = ModelConfig(
            provider="anthropic",
            model_name="claude-haiku-4-5-20251001",
            max_tokens_to_sample=2048,
        )
        client = LLMClient(model_config=config)
        settings = client.get_model_settings()
        assert settings is not None
        assert settings.get("max_tokens") == 2048


class TestOpenAICompatibleProvider:
    """openai_compatible provider requires base_url in extra_kwargs."""

    def test_valid_config_with_base_url(self):
        config = ModelConfig(
            provider="openai_compatible",
            model_name="llama3",
            extra_kwargs={"base_url": "http://localhost:11434/v1", "api_key": "ollama"},
        )
        with patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model()):
            client = LLMClient(model_config=config)
        assert client.model_config == config

    def test_missing_base_url_raises_error(self):
        config = ModelConfig(
            provider="openai_compatible",
            model_name="llama3",
            extra_kwargs={"api_key": "ollama"},
        )
        with pytest.raises(ValueError, match="base_url"):
            LLMClient(model_config=config)

    def test_missing_extra_kwargs_raises_error(self):
        config = ModelConfig(provider="openai_compatible", model_name="llama3")
        with pytest.raises(ValueError, match="base_url"):
            LLMClient(model_config=config)

    def test_api_key_defaults_to_none_string(self):
        """When api_key is omitted, 'none' is sent so keyless local servers work."""
        config = ModelConfig(
            provider="openai_compatible",
            model_name="llama3",
            extra_kwargs={"base_url": "http://localhost:11434/v1"},
        )
        assert LLMClient(model_config=config)._model.client.api_key == "none"


GATEWAY = {
    "api_key": "gateway-key",
    "base_url": "https://gateway.example.com/v1",
    "default_headers": {"x-team": "data", "x-route": "claims"},
    "timeout": 7,
    "max_retries": 1,
}


class TestConnectionOptions:
    """Documented extra_kwargs reach the provider's HTTP client."""

    @pytest.mark.parametrize("provider", ["openai", "anthropic", "openai_compatible", "grok"])
    def test_sdk_clients_use_gateway_settings(self, provider):
        client = LLMClient(ModelConfig(provider=provider, model_name="m", extra_kwargs=GATEWAY))._model.client
        assert str(client.base_url) == "https://gateway.example.com/v1/"
        assert client.api_key == "gateway-key"
        assert client._custom_headers["x-team"] == "data"
        assert client._custom_headers["x-route"] == "claims"
        assert client.timeout == 7
        assert client.max_retries == 1

    @pytest.mark.parametrize("provider", ["openai", "anthropic"])
    def test_without_extra_kwargs_the_official_endpoint_is_used(self, provider):
        client = LLMClient(ModelConfig(provider=provider, model_name="m", extra_kwargs={"api_key": "k"}))._model.client
        assert "gateway" not in str(client.base_url)
        assert "x-team" not in client._custom_headers

    def test_redirects_can_be_turned_off(self):
        client = LLMClient(ModelConfig(provider="openai", model_name="m", extra_kwargs={**GATEWAY, "follow_redirects": False}))._model.client
        assert client._client.follow_redirects is False

    @pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
    def test_a_custom_transport_carries_every_request(self, provider):
        built = {}

        def factory(httpx_module):
            # Each SDK passes the httpx package it uses (Anthropic's is httpx2).
            built["transport"] = httpx_module.MockTransport(lambda request: httpx_module.Response(500))
            return built["transport"]

        extra = {**GATEWAY, "follow_redirects": False, "http_transport": factory}
        model = LLMClient(ModelConfig(provider=provider, model_name="m", extra_kwargs=extra))._model
        if provider == "gemini":
            assert model.client._api_client._http_options.async_client_args["transport"] is built["transport"]
        else:
            assert model.client._client._transport is built["transport"]
            assert model.client._client.follow_redirects is False

    def test_header_auth_gateway_needs_no_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        options = {"base_url": "https://gateway.example.com/v1", "default_headers": {"x-portkey-api-key": "pk"}}
        client = LLMClient(ModelConfig(provider="openai", model_name="m", extra_kwargs=options))._model.client
        assert client._custom_headers["x-portkey-api-key"] == "pk"

    def test_headers_must_be_strings(self):
        with pytest.raises(ValueError, match="default_headers"):
            LLMClient(ModelConfig(provider="openai", model_name="m", extra_kwargs={"api_key": "k", "default_headers": {"x": 1}}))

    def test_gemini_uses_gateway_settings(self):
        model = LLMClient(ModelConfig(provider="gemini", model_name="gemini-2.5-flash", extra_kwargs={**GATEWAY, "follow_redirects": False}))._model
        options = model.client._api_client._http_options
        assert options.base_url == "https://gateway.example.com/v1"
        assert options.headers["x-team"] == "data"
        assert options.timeout == 7000
        assert options.retry_options.attempts == 2
        assert options.async_client_args == {"follow_redirects": False}

    def test_azure_uses_endpoint_deployment_and_headers(self):
        options = {**GATEWAY, "azure_endpoint": "https://res.openai.azure.com", "api_version": "2024-10-21", "azure_deployment": "claims-gpt"}
        client = LLMClient(ModelConfig(provider="azureopenai", model_name="claims-gpt", extra_kwargs=options))._model.client
        assert str(client.base_url) == "https://res.openai.azure.com/openai/deployments/claims-gpt/"
        assert client._custom_headers["x-team"] == "data"
        assert client.timeout == 7


class TestCreateLLMClient:
    """create_llm_client factory delegates to LLMClient."""

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_returns_llm_client(self, _):
        config = ModelConfig(provider="openai", model_name="gpt-4o")
        client = create_llm_client(model_config=config)
        assert isinstance(client, LLMClient)

    @patch("syda.llm._build_pydantic_ai_model", return_value=_mock_model())
    def test_passes_through_api_keys(self, _):
        import os
        config = ModelConfig(provider="anthropic", model_name="claude-haiku-4-5-20251001")
        create_llm_client(model_config=config, anthropic_api_key="sk-test")
        assert os.environ.get("ANTHROPIC_API_KEY") == "sk-test"
