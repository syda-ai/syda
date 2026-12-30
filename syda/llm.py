"""
Unified LLM client for different providers using pydantic-ai.
Provides a standard interface for creating pydantic-ai Agents with any supported provider.
"""

import importlib
import os
from typing import Optional, Dict, Any, Union, Type
from pydantic_ai import Agent
from pydantic_ai.settings import ModelSettings
from .schemas import ModelConfig


def _client_options(extra: Dict[str, Any]) -> Dict[str, Any]:
    """Connection settings from ``extra_kwargs`` that every provider honours.

    ``base_url`` (gateways and proxies), ``default_headers`` (gateway auth or
    routing headers), ``timeout`` (seconds), ``max_retries``,
    ``follow_redirects`` (default True, as in the provider SDKs) and
    ``http_transport``: an async transport every request goes through (e.g. one
    that checks the address it connects to), or a function that takes the httpx
    package an SDK uses (some SDKs ship their own copy) and returns one.
    """
    headers = extra.get("default_headers") or extra.get("headers") or {}
    if not isinstance(headers, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
        raise ValueError("extra_kwargs['default_headers'] must map header names to string values")
    timeout = extra.get("timeout")
    max_retries = extra.get("max_retries")
    return {
        "base_url": extra.get("base_url") or None,
        "headers": dict(headers),
        "timeout": float(timeout) if timeout is not None else None,
        "max_retries": int(max_retries) if max_retries is not None else None,
        "follow_redirects": bool(extra.get("follow_redirects", True)),
        "transport": extra.get("http_transport"),
    }


def _transport(options: Dict[str, Any], client_class) -> Any:
    """The transport for an SDK whose HTTP client is ``client_class``."""
    transport = options["transport"]
    if transport is None or not callable(transport):
        return transport
    for base in client_class.__mro__:
        if base.__name__ == "AsyncClient":
            return transport(importlib.import_module(base.__module__.split(".")[0]))
    raise ValueError(f"Can't tell which httpx package {client_class.__name__} uses")


def _sdk_kwargs(options: Dict[str, Any], sdk) -> Dict[str, Any]:
    """Keyword arguments for an OpenAI or Anthropic SDK client."""
    kwargs: Dict[str, Any] = {}
    if options["base_url"]:
        kwargs["base_url"] = options["base_url"]
    if options["headers"]:
        kwargs["default_headers"] = options["headers"]
    if options["timeout"] is not None:
        kwargs["timeout"] = options["timeout"]
    if options["max_retries"] is not None:
        kwargs["max_retries"] = options["max_retries"]
    if not options["follow_redirects"] or options["transport"] is not None:
        client_args: Dict[str, Any] = {"follow_redirects": options["follow_redirects"]}
        if options["transport"] is not None:
            client_args["transport"] = _transport(options, sdk.DefaultAsyncHttpxClient)
        kwargs["http_client"] = sdk.DefaultAsyncHttpxClient(**client_args)
    return kwargs


def _openai_model(model_name: str, api_key: Optional[str], options: Dict[str, Any]):
    import openai
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    # A gateway that authenticates with its own header may need no key; the SDK still wants one.
    client = openai.AsyncOpenAI(api_key=api_key or "none", **_sdk_kwargs(options, openai))
    return OpenAIChatModel(model_name, provider=OpenAIProvider(openai_client=client))


def _build_pydantic_ai_model(model_config: ModelConfig):
    """Build a pydantic-ai model object from ModelConfig."""
    provider = model_config.provider
    model_name = model_config.model_name
    extra = model_config.extra_kwargs or {}
    options = _client_options(extra)

    if provider == "anthropic":
        import anthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider
        api_key = extra.get("api_key") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key and options["headers"]:
            api_key = "unused"
        client = anthropic.AsyncAnthropic(api_key=api_key, **_sdk_kwargs(options, anthropic))
        return AnthropicModel(model_name, provider=AnthropicProvider(anthropic_client=client))

    elif provider == "openai":
        api_key = extra.get("api_key") or os.environ.get("OPENAI_API_KEY")
        if not api_key and not options["headers"]:
            raise ValueError("OpenAI needs an API key: pass extra_kwargs['api_key'] or set OPENAI_API_KEY")
        return _openai_model(model_name, api_key, options)

    elif provider == "gemini":
        # GoogleModel is the maintained client (GeminiModel expects an httpx
        # client with .stream(), which google.genai.Client doesn't have).
        from google.genai import Client, types
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider
        api_key = extra.get("api_key") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key and options["headers"]:
            api_key = "unused"
        http: Dict[str, Any] = {}
        if options["base_url"]:
            http["base_url"] = options["base_url"]
        if options["headers"]:
            http["headers"] = options["headers"]
        if options["timeout"] is not None:
            http["timeout"] = int(options["timeout"] * 1000)  # google.genai takes milliseconds
        if options["max_retries"] is not None:
            http["retry_options"] = types.HttpRetryOptions(attempts=options["max_retries"] + 1)
        client_args: Dict[str, Any] = {}
        if not options["follow_redirects"]:
            client_args["follow_redirects"] = False
        if options["transport"] is not None:
            import httpx  # google.genai's async client is httpx.AsyncClient
            client_args["transport"] = _transport(options, httpx.AsyncClient)
        if client_args:
            http["async_client_args"] = client_args
        if not http:
            return GoogleModel(model_name, provider=GoogleProvider(api_key=api_key) if api_key else GoogleProvider())
        client = Client(api_key=api_key, http_options=types.HttpOptions(**http))
        return GoogleModel(model_name, provider=GoogleProvider(client=client))

    elif provider == "azureopenai":
        import openai
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.azure import AzureProvider
        api_key = extra.get("api_key") or os.environ.get("AZURE_OPENAI_API_KEY")
        endpoint = extra.get("azure_endpoint") or extra.get("api_base") or options["base_url"]
        if not endpoint:
            raise ValueError("azureopenai requires extra_kwargs['azure_endpoint']")
        kwargs = _sdk_kwargs({**options, "base_url": None}, openai)
        if extra.get("azure_deployment"):
            kwargs["azure_deployment"] = extra["azure_deployment"]
        client = openai.AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key or "unused",
            api_version=extra.get("api_version", "2024-02-01"),
            **kwargs,
        )
        return OpenAIChatModel(model_name, provider=AzureProvider(openai_client=client))

    elif provider == "grok":
        api_key = extra.get("api_key") or os.environ.get("GROK_API_KEY")
        return _openai_model(model_name, api_key, {**options, "base_url": options["base_url"] or "https://api.x.ai/v1"})

    elif provider == "openai_compatible":
        if not options["base_url"]:
            raise ValueError(
                "openai_compatible provider requires 'base_url' in extra_kwargs. "
                "Example: extra_kwargs={'base_url': 'http://localhost:11434/v1', 'api_key': 'ollama'}"
            )
        return _openai_model(model_name, extra.get("api_key"), options)

    else:
        raise ValueError(f"Unsupported provider: {provider}")


class LLMClient:
    """Unified LLM client wrapping pydantic-ai Agents for structured output generation."""

    def __init__(
        self,
        model_config: Optional[Union[ModelConfig, Dict[str, Any]]] = None,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        grok_api_key: Optional[str] = None,
        **kwargs,
    ):
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        if anthropic_api_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_api_key
        if gemini_api_key:
            os.environ["GEMINI_API_KEY"] = gemini_api_key
        if grok_api_key:
            os.environ["GROK_API_KEY"] = grok_api_key

        if model_config is None:
            self.model_config = ModelConfig()
        elif isinstance(model_config, dict):
            self.model_config = ModelConfig(**model_config)
        else:
            self.model_config = model_config

        self._model = _build_pydantic_ai_model(self.model_config)

    def create_agent(self, output_type, system_prompt: str = "", retries: int = 3) -> Agent:
        """Create a pydantic-ai Agent for the given output type."""
        return Agent(self._model, output_type=output_type, system_prompt=system_prompt,
                     retries=retries, model_settings=self.get_model_settings())

    def get_model_settings(self) -> Optional[ModelSettings]:
        """Build a ModelSettings dict from ModelConfig parameters."""
        settings: Dict[str, Any] = {}
        if self.model_config.temperature is not None:
            settings["temperature"] = self.model_config.temperature
        max_tokens = (
            self.model_config.max_tokens
            or self.model_config.max_completion_tokens
            or self.model_config.max_tokens_to_sample
        )
        if max_tokens is not None:
            settings["max_tokens"] = max_tokens
        if self.model_config.top_p is not None:
            settings["top_p"] = self.model_config.top_p
        return ModelSettings(**settings) if settings else None

    def get_model_kwargs(self) -> Dict[str, Any]:
        """Legacy helper — returns model name dict for backward compatibility."""
        return {"model": self.model_config.model_name}


def create_llm_client(
    model_config: Optional[Union[ModelConfig, Dict[str, Any]]] = None,
    openai_api_key: Optional[str] = None,
    anthropic_api_key: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    grok_api_key: Optional[str] = None,
    **kwargs,
) -> LLMClient:
    """Factory function to create an LLMClient with the specified configuration."""
    return LLMClient(
        model_config=model_config,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key,
        gemini_api_key=gemini_api_key,
        grok_api_key=grok_api_key,
        **kwargs,
    )
