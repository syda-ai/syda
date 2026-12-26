---
title: AI Model Configuration & Selection | Syda Deep Dive
description: Configure and select AI models (OpenAI, Anthropic, Gemini, Azure OpenAI, Grok) for synthetic data generation with Syda - API keys, model parameters, and performance optimization.
keywords:
  - AI model configuration
  - LLM model selection
  - OpenAI model setup
  - Anthropic model setup
  - Gemini model setup
  - Azure OpenAI model setup
  - Grok model setup
  - API key configuration
  - model parameters
  - extra_kwargs configuration
---

# Model Selection and Configuration

SYDA supports multiple large language model (LLM) providers, allowing you to choose the model that best fits your needs in terms of capabilities, cost, and performance.

## API Keys

Before using any LLM provider, you must set the appropriate API keys as environment variables:

```bash
# For Anthropic Claude
export ANTHROPIC_API_KEY=your_anthropic_key

# For OpenAI
export OPENAI_API_KEY=your_openai_key

# For Azure OpenAI
export AZURE_OPENAI_API_KEY=your_azure_openai_key

# For Gemini
export GEMINI_API_KEY=your_gemini_key

# For Grok models
export GROK_API_KEY=your_grok_key
```

Alternatively, you can create a `.env` file in your project root:

```
ANTHROPIC_API_KEY=your_anthropic_key
OPENAI_API_KEY=your_openai_key
AZURE_OPENAI_API_KEY=your_azure_openai_key
GEMINI_API_KEY=your_gemini_key
GROK_API_KEY=your_grok_key
```

Refer to the [Quickstart Guide](../quickstart.md) for more details on environment setup.

## Basic Configuration

The `ModelConfig` class is used to specify which LLM provider and model you want to use:

```python
from syda import SyntheticDataGenerator, ModelConfig
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Basic configuration with default parameters
config = ModelConfig(
    provider="anthropic",  # Choose provider: 'anthropic', 'openai', 'azureopenai', 'gemini', 'grok'
    model_name="claude-haiku-4-5-20251001",  # Specify model name
    temperature=0.7,  # Control randomness (0.0-1.0)
    max_tokens=8000   # Maximum number of tokens to generate
)

# Initialize generator with this configuration
generator = SyntheticDataGenerator(model_config=config)
```

## Using Different Model Providers

SYDA supports multiple LLM providers:

### Anthropic Claude Models

Claude is the default model provider for SYDA, offering strong performance for data generation tasks:

```python
# Using Anthropic Claude
config = ModelConfig(
    provider="anthropic",
    model_name="claude-haiku-4-5-20251001",  # Default model
    temperature=0.5,  # Control randomness (0.0-1.0)
    max_tokens=8000   # Maximum number of tokens to generate
)
```

Available Claude models include:

For the latest information about available Claude models and their capabilities, refer to [Anthropic's Claude documentation](https://docs.anthropic.com/en/docs/about-claude/models/overview).

### OpenAI Models

SYDA also supports OpenAI's GPT models:

```python
# Using OpenAI GPT
config = ModelConfig(
    provider="openai",
    model_name="gpt-5.5",
    temperature=0.7,
    max_tokens=4000
)
```

For the latest information about available OpenAI models and their capabilities, refer to [OpenAI's models documentation](https://platform.openai.com/docs/models).

### Azure OpenAI Models

SYDA supports Azure OpenAI for enterprise deployments:

```python
# Using Azure OpenAI
config = ModelConfig(
    provider="azureopenai",
    model_name="gpt-5",  # Your deployment name
    temperature=0.7,
    max_tokens=4000,
    extra_kwargs={
        "azure_endpoint": "https://your-resource-name.openai.azure.com/",
        "api_version": "2024-02-15-preview"
    }
)
```

See the [Azure OpenAI Example](../examples/model_selection/azureopenai.md) for detailed setup instructions.

### Gemini Models

SYDA also supports Google's Gemini models:

```python
# Using Gemini
config = ModelConfig(
    provider="gemini",
    model_name="gemini-flash-latest",
    temperature=0.7,
    max_tokens=4000
)
```

### OpenAI-Compatible Providers (Ollama, Groq, Together AI, and more)

Use any server that speaks the OpenAI API — local models, cloud providers, or self-hosted inference engines:

```python
# Ollama (local)
config = ModelConfig(
    provider="openai_compatible",
    model_name="llama3",
    temperature=0.7,
    max_tokens=2048,
    extra_kwargs={
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",  # any string; Ollama doesn't validate it
    }
)

# Groq (cloud)
config = ModelConfig(
    provider="openai_compatible",
    model_name="llama-3.1-8b-instant",
    temperature=0.7,
    max_tokens=4096,
    extra_kwargs={
        "base_url": "https://api.groq.com/openai/v1",
        "api_key": "your-groq-api-key",
    }
)

# Together AI (cloud)
config = ModelConfig(
    provider="openai_compatible",
    model_name="meta-llama/Llama-3-8b-chat-hf",
    extra_kwargs={
        "base_url": "https://api.together.xyz/v1",
        "api_key": "your-together-api-key",
    }
)
```

#### `response_mode` option

| Value | Description |
|---|---|
| `"markdown"` | Default — strips ` ```json``` ` fences before parsing |
| `"tools"` | Model supports tool calls natively |
| `"json"` | Model returns clean JSON with no fences |

See the [OpenAI-Compatible Example](../examples/model_selection/openai_compatible.md) for full details.

### Grok Models

SYDA supports xAI's Grok models:

```python
config = ModelConfig(
    provider="grok",
    model_name="grok-4.3",
    temperature=0.7,
    max_tokens=4000,
    extra_kwargs={
        "base_url": "https://api.x.ai/v1" # xAI API endpoint
    }
)
```

## Model Parameters

You can fine-tune model behavior with these parameters:

| Parameter | Description | Range | Default |
|-----------|-------------|-------|--------|
| `temperature` | Controls randomness in generation | 0.0-1.0 | None |
| `max_tokens` | Maximum tokens to generate | Integer | None |
| `max_completion_tokens` | Maximum completion tokens to generate for latest openai models | Integer | None |
| `batch_size` | Max rows per LLM call in direct mode. Auto-selected when `None`. | Integer > 0 | None |
| `max_retries` | Exponential-backoff retry attempts per chunk on transient API errors | Integer ≥ 0 | 3 |
| `generation_mode` | `'auto'` (default), `'direct'` (always chunked LLM), `'codegen'` (LLM writes Python functions) | string | `'auto'` |
| `max_workers` | Tables to generate concurrently within a dependency level. `1` = sequential (original behaviour). Increase for multi-table schemas with independent tables. | Integer ≥ 1 | 1 |

### Large Dataset Configuration

For tables with many rows, configure the generation mode explicitly:

```python
from syda import SyntheticDataGenerator, ModelConfig

# Auto mode: direct for ≤500 rows, code-gen for >500 (recommended default)
config = ModelConfig(
    provider="anthropic",
    model_name="claude-haiku-4-5-20251001",
    generation_mode="auto",   # default
    batch_size=50,            # max rows per LLM call in direct mode
    max_retries=3,            # retries on transient API errors
)

# Force code-gen regardless of row count
config = ModelConfig(
    provider="grok",
    model_name="grok-4.3",
    generation_mode="codegen",
    max_tokens=16384,
)
```

**How `generation_mode` works:**

| Mode | When it applies | LLM calls |
|---|---|---|
| `direct` | Always chunked LLM calls | `ceil(N / batch_size)` calls |
| `codegen` | LLM writes Python functions for simple columns; LLM generates only semantic columns | 1 analysis call + N_semantic column calls |
| `auto` | `direct` when N ≤ 500, `codegen` when N > 500 | Depends on size |

Code-gen functions are cached under `output_dir/.syda_cache/` — re-runs skip the analysis call entirely on a cache hit.

### force_llm Column Flag

In code-gen mode, a column can be forced to always use LLM generation (even if the cache has a Python function for it) by setting `force_llm: true` in the schema YAML:

```yaml
description:
  type: text
  description: Marketing description for the product (2-3 sentences)
  force_llm: true   # always LLM-generated, never replaced by a Python function
```

This is useful for narrative, creative, or context-sensitive columns that should remain AI-generated even when the rest of the table runs locally.

## Advanced Configuration with extra_kwargs

The `extra_kwargs` parameter allows you to pass provider-specific configuration options directly to the underlying LLM client. This is particularly useful for:

- Custom endpoints and base URLs
- AI gateway integration (LiteLLM, Portkey, Kong, etc.)
- Timeout and retry configurations  
- HTTP client customization
- Azure OpenAI specific parameters
- Authentication headers and tokens
- Any other provider-specific settings

### General Usage

```python
config = ModelConfig(
    provider="openai",
    model_name="gpt-5.5",
    temperature=0.7,
    max_tokens=4000,
    extra_kwargs={
        "base_url": "https://custom-openai-proxy.com/v1",
        "timeout": 60,
        "max_retries": 3
    }
)
```



### Common extra_kwargs Parameters

| Parameter | Description | Applicable Providers |
|-----------|-------------|---------------------|
| `timeout` | Request timeout in seconds | All providers |
| `max_retries` | Maximum retry attempts | All providers |
| `base_url` | Custom API endpoint (for gateways and proxies), in that provider's API format | OpenAI, Anthropic, Gemini, xAI, OpenAI-compatible (required) |
| `azure_endpoint` | Azure OpenAI endpoint URL | Azure OpenAI (Required) |
| `api_version` | Azure API version | Azure OpenAI (Required) |
| `azure_deployment` | Azure deployment name | Azure OpenAI (Optional) |
| `default_headers` | Custom HTTP headers (gateway authentication or routing) | All providers |
| `follow_redirects` | Follow HTTP redirects from the endpoint (default `True`); set `False` when the URL comes from someone else | All providers |
| `api_key` | Custom API key (for gateway authentication). Optional when `default_headers` carry the gateway's own credentials | All providers |

For Anthropic, `base_url` is the root the API paths are added to (for example `https://gateway.example.com`, which receives `/v1/messages`); for OpenAI-format providers it includes `/v1`. Gemini's `timeout` is also given in seconds.

### AI Gateway Integration

The `extra_kwargs` parameter is particularly useful for integrating with AI gateways and proxy services that provide unified access to multiple LLM providers:

#### LiteLLM Gateway

```python
config = ModelConfig(
    provider="openai",  # Use OpenAI-compatible format
    model_name="gpt-5.5",
    extra_kwargs={
        "base_url": "http://localhost:4000",  # LiteLLM proxy endpoint
        "api_key": "your-litellm-key",
        "default_headers": {
            "User-Agent": "syda-client/1.0"
        }
    }
)
```

#### Portkey Gateway

```python
config = ModelConfig(
    provider="openai",  # Portkey uses OpenAI-compatible API
    model_name="gpt-5.5",
    extra_kwargs={
        "base_url": "https://api.portkey.ai/v1",
        "default_headers": {
            "x-portkey-api-key": "your-portkey-api-key",
            "x-portkey-provider": "openai",
            "x-portkey-trace-id": "syda-session"
        }
    }
)
```

#### Kong AI Gateway

```python
config = ModelConfig(
    provider="openai",
    model_name="gpt-5.5", 
    extra_kwargs={
        "base_url": "https://your-kong-gateway.com/ai/v1",
        "default_headers": {
            "Authorization": "Bearer your-kong-token",
            "Kong-Route-Id": "openai-route"
        },
        "timeout": 120
    }
)
```

#### Custom AI Gateway

```python
config = ModelConfig(
    provider="openai",  # Most gateways use OpenAI-compatible format
    model_name="your-custom-model",
    extra_kwargs={
        "base_url": "https://your-custom-gateway.com/v1",
        "api_key": "your-gateway-token",
        "default_headers": {
            "X-Gateway-Version": "v2",
            "X-Client": "syda",
            "X-Request-Source": "synthetic-data-generation"
        },
        "timeout": 180,
        "max_retries": 2
    }
)
```

### When to Use extra_kwargs

- **Enterprise Deployments**: Custom endpoints, proxy servers, or private cloud deployments
- **Azure OpenAI**: Required for all Azure OpenAI configurations
- **AI Gateway Integration**: Connect to LiteLLM, Portkey, Kong, or custom AI gateways
- **Performance Tuning**: Custom timeout and retry settings
- **Authentication**: Custom headers or authentication methods
- **Development/Testing**: Local proxy servers or mock endpoints
- **Cost Management**: Route through gateways that provide usage tracking and cost optimization
- **Multi-Provider Access**: Use gateways that provide unified access to multiple LLM providers



## Advanced: Direct Access to LLM Client

For advanced use cases, you can access the underlying LLM client directly:

```python
from syda import SyntheticDataGenerator, ModelConfig

config = ModelConfig(provider="anthropic", model_name="claude-haiku-4-5-20251001")
generator = SyntheticDataGenerator(model_config=config)

# Access the underlying client
llm_client = generator.llm_client

# Use the client directly (provider-specific)
if config.provider == "anthropic":
    response = llm_client.messages.create(
        model=config.model_name,
        max_tokens=1000,
        messages=[{"role": "user", "content": "Generate a list of book titles about AI"}]
    )
    
    print(response.content[0].text)
```

This gives you direct access to provider-specific features while still using SYDA for schema management.

## Best Practices

1. **Start with Default Models**: Begin with `claude-haiku-4-5-20251001` (Anthropic) or `gpt-5.5` (OpenAI)
2. **Adjust Temperature**: Lower for more consistent results, higher for more variety
3. **Consider Cost vs. Quality**: Higher-end models provide better quality but at higher cost
4. **Test Different Models**: Compare results from different models for your specific use case
5. **Large Datasets**: Use `generation_mode="auto"` (default) — it auto-selects code-gen for >500 rows, reducing API calls by orders of magnitude
6. **Set `max_tokens` High for Code-gen**: Code-gen analysis calls return Python code; use `max_tokens=8192+` to avoid truncation
7. **Use extra_kwargs for Customization**: Leverage `extra_kwargs` for enterprise deployments and custom configurations
8. **Secure API Keys**: Never hardcode API keys; always use environment variables or secure key management
9. **Monitor Cost**: Check `generator.last_report` after runs — cost is tracked per table and per column automatically



## Examples

Explore these model-specific examples to see configuration in action:
- [Anthropic Claude Example](../examples/model_selection/anthropic.md)
- [OpenAI GPT Example](../examples/model_selection/openai.md)
- [Azure OpenAI Example](../examples/model_selection/azureopenai.md)
- [Gemini Example](../examples/model_selection/gemini.md)
- [OpenAI-Compatible Providers Example](../examples/model_selection/openai_compatible.md)
 