---
title: Python API
description: The public classes and functions of the syda package, with every argument, its default and what it returns.
---

Everything on this page is importable from `syda` unless another module is named. Arguments are listed in order, with their defaults.

```python
from syda import (
    SyntheticDataGenerator, ModelConfig, DatabaseSchemaLoader,
    ScenarioEngine, ScenarioDefinition, ScenarioStep, ScenarioPath,
    ScenarioBinding, ScenarioCatalog, ScenarioValidationError,
    RunReport, TableReport, ColumnReport, CodegenCache, compute_schema_hash,
)
from syda.scenarios import ScenarioCheck, RecordRange
from syda.ready_made import catalog, fill, generator, lookup, suggest, COUNTRIES, UnknownGenerator
```

## SyntheticDataGenerator

Generates tables and documents from schemas.

```python
SyntheticDataGenerator(
    model_config=None,
    openai_api_key=None,
    anthropic_api_key=None,
    gemini_api_key=None,
    grok_api_key=None,
)
```

| Argument | Type | Meaning |
|----------|------|---------|
| `model_config` | `ModelConfig`, dict or `None` | Provider, model and settings. A dict is turned into a `ModelConfig`. `None` uses the defaults (Anthropic, `claude-haiku-4-5-20251001`). |
| `openai_api_key`, `anthropic_api_key`, `gemini_api_key`, `grok_api_key` | text | Sets the matching environment variable (`OPENAI_API_KEY` and so on) for this process. |

### generate_for_schemas

```python
generate_for_schemas(
    schemas,
    prompts=None,
    sample_sizes=None,
    output_dir=None,
    default_sample_size=10,
    default_prompt="Generate synthetic data",
    custom_generators=None,
    output_format="csv",
    batch_size=None,
    cache_dir=None,
    max_workers=None,
    generation_mode=None,
) -> dict[str, pandas.DataFrame]
```

| Argument | Meaning |
|----------|---------|
| `schemas` | Table name → schema dict, or path to a `.yml`, `.yaml` or `.json` file. |
| `prompts` | Table name → extra instructions for the model. |
| `sample_sizes` | Table name → rows. |
| `output_dir` | Folder for files, documents, the run report and the code cache. Without it, nothing is written, except the code cache when you set `cache_dir`. |
| `default_sample_size` | Rows for tables not in `sample_sizes`. |
| `default_prompt` | Prompt for tables not in `prompts`. |
| `custom_generators` | Table name → column name → function `fn(row, col_name)` or `fn(row, col_name, parent_dfs)`. See [Custom generators](../../guides/custom-generators/). |
| `output_format` | `"csv"` or `"json"`. |
| `batch_size` | Rows per request in direct mode. Overrides `ModelConfig.batch_size`. |
| `cache_dir` | Code-gen cache folder. Default `<output_dir>/.syda_cache`; no cache without either. |
| `max_workers` | Tables made at the same time. Overrides `ModelConfig.max_workers`. |
| `generation_mode` | `"auto"`, `"direct"` or `"codegen"` for this call. Overrides `ModelConfig.generation_mode`. |

Returns a dict of complete DataFrames, one per table (document tables included). Raises `ValueError` for an invalid schema, circular dependencies, or a foreign key value with no parent. Unknown keyword arguments raise `TypeError`.

### generate_for_sqlalchemy_models

```python
generate_for_sqlalchemy_models(
    sqlalchemy_models,
    prompts=None,
    sample_sizes=None,
    output_dir=None,
    default_sample_size=10,
    default_prompt="Generate synthetic data",
    custom_generators=None,
    output_format="csv",
    batch_size=None,
    cache_dir=None,
    max_workers=None,
    generation_mode=None,
) -> dict[str, pandas.DataFrame]
```

`sqlalchemy_models` is a model class or a list of them. Tables are keyed by `__tablename__`, so prompts, sample sizes and custom generators use those names too. The other arguments work as in `generate_for_schemas`. You can also pass the models to `generate_for_schemas` yourself, keyed by `__tablename__`: `generate_for_schemas(schemas={"customers": Customer, "orders": Order})`.

### last_report

After a run, `generator.last_report` is a [`RunReport`](#runreport).

## ModelConfig

A pydantic model with the provider, model and generation settings.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `provider` | text | `"anthropic"` | `anthropic`, `openai`, `azureopenai`, `gemini`, `grok` or `openai_compatible`. |
| `model_name` | text | `"claude-haiku-4-5-20251001"` | Model name, or Azure deployment name. Set it whenever you change `provider`. |
| `temperature` | 0.0–1.0 | provider default | Randomness. |
| `max_tokens` | integer | provider default | Longest answer per request. |
| `top_p` | 0.0–1.0 | provider default | Nucleus sampling. |
| `extra_kwargs` | dict | `None` | `api_key`, `base_url`, `default_headers`, `timeout`, `max_retries`, `follow_redirects`, `http_transport`; for Azure also `azure_endpoint`, `api_version`, `azure_deployment`. See [Choose a model](../../guides/models/#connect-through-a-gateway-or-proxy). |
| `generation_mode` | text | `"auto"` | `auto`, `direct` or `codegen`. See [Large datasets](../../guides/large-datasets/). |
| `codegen_threshold` | integer ≥ 1 | `500` | In `auto`, tables with more rows use code-gen. Applies to scenario tables too. |
| `batch_size` | integer > 0 | `None` | Rows per request in direct mode. `None` chooses by table size. |
| `max_retries` | integer ≥ 0 | `3` | Retries per request after an error such as a rate limit, a timeout or a server error. Authentication and validation errors are not retried. |
| `max_workers` | integer ≥ 1 | `1` | Tables made at the same time. |
| `codegen_sandbox` | bool | `False` | Run model-written code in an isolated child process. `SYDA_CODEGEN_SANDBOX=1` does the same. |

`max_completion_tokens` and `max_tokens_to_sample` are older names; when `max_tokens` is not set, they are used in its place.

## DatabaseSchemaLoader

Reads schemas from a database and writes generated rows back. See [Load into a database](../../guides/databases/).

```python
DatabaseSchemaLoader(connection_string_or_engine)
```

| Method | Returns | Meaning |
|--------|---------|---------|
| `load_schemas(table_names=None, *, row_counts=False, example_values=False)` | `dict[str, dict]` | Schemas for all or the named tables, ready for `generate_for_schemas`. |
| `save_schemas(output_dir, table_names=None, format="yaml")` | `dict[str, str]` | Writes one file per table (`yaml` or `json`); returns table → absolute path. |
| `write_to_database(data, if_exists="append", dry_run=False)` | `dict` | Inserts DataFrames in foreign key order in one transaction. `if_exists`: `append`, `replace` or `fail`. `dry_run=True` does every step, then rolls it back. Returns `tables`, `rows`, `created`, `not_tested`, `dry_run` and `renamed`. |

## ScenarioEngine

Plans and generates [scenarios](../../guides/scenarios/).

```python
ScenarioEngine(generator=None)
```

`generator` is a `SyntheticDataGenerator` (or any object with a compatible `generate_for_schemas`). It is only needed for `generate`.

### generate

```python
generate(
    definition,
    instance_count,
    *,
    start_at=None,
    prompts=None,
    output_dir=None,
    output_format="csv",
    generation_kwargs=None,
    progress_callback=None,
    repair_attempts=0,
) -> ScenarioGenerationResult
```

| Argument | Meaning |
|----------|---------|
| `definition` | A `ScenarioDefinition`. |
| `instance_count` | Lifecycles to generate, at least 1. |
| `start_at` | `date` or `datetime` of the first instance. Default: instances spread over the last year. |
| `prompts` | Table name → extra instructions. |
| `output_dir`, `output_format` | Save non-empty tables as `csv` or `json` after every check passes. |
| `generation_kwargs` | Extra arguments for `generate_for_schemas`. `batch_size` sets rows per request. |
| `progress_callback` | `fn(done_rows, total_rows, table)`, called as rows are filled. |
| `repair_attempts` | Times to regenerate rows that break a check. |

Raises `ScenarioValidationError` when a check fails, and `ValueError` when the result breaks the plan (counts, keys, order).

### Planning and checking

| Method | Returns | Meaning |
|--------|---------|---------|
| `plan(definition, instance_count, *, start_at=None)` | `ScenarioPlan` | The plan with every planned value, without calling a model. |
| `ScenarioEngine.summarize(definition, instance_count)` | `ScenarioPlanSummary` | Counts only, for any size. |
| `ScenarioEngine.validate_causal_workflow(definition, tables)` | `(results, violations)` | Runs the checks on a dict of DataFrames. `results` is a list of `{"name", "violations", "details"}`; `violations` a list of `ViolationReport`. |
| `ScenarioEngine.evaluate_checks(definition, tables, only=None)` | list of dicts | The `results` part only. `only` limits it to a set of check names. |
| `ScenarioEngine.enrichment_schemas(definition, plan)` | `dict[str, dict]` | The columns the model still has to fill, per table. |

The scenario models (`ScenarioDefinition`, `ScenarioStep`, `ScenarioPath`, `RecordRange`, `ScenarioCatalog`, `ScenarioBinding`, `ScenarioCheck`) and result types are described in [Scenario format](../scenario-format/).

### ScenarioValidationError

A `ValueError` with two attributes: `violations` (list of `ViolationReport` with `table`, `row`, `rule`, `error`) and `result` (the rejected `ScenarioGenerationResult`).

## syda.ready_made

Reference-data generators. See [Ready-made values](../../guides/ready-made-values/).

| Function | Returns | Meaning |
|----------|---------|---------|
| `catalog()` | list of dicts | Every group with its fields: `group`, `label`, `description`, `fields` (each with `name`, `field`, `type`, `description`, `hints`). |
| `fill(columns, rows, *, seed=None, constraints=None, known=None, salt="")` | `dict[str, list]` | Values for `rows` rows. `columns` maps column → `"group.field"`. `constraints` maps column → `{"enum": [...], "unique": True}`. `known` is a list of per-row dicts of values to keep. |
| `generator(spec, seed=None, countries=None)` | function | A custom generator `fn(row, col_name)` for one field. Same seed, same group: values agree per row. |
| `lookup(spec)` | tuple | The group and field for `"group.field"`, or raises `UnknownGenerator`. |
| `suggest(column)` | text or `None` | The generator a column name usually wants, such as `"us_address.zip"` for `zip_code`. |
| `COUNTRIES` | tuple | Country codes the `address` group covers. |

## RunReport

What a run did. Available as `generator.last_report`.

| Attribute | Meaning |
|-----------|---------|
| `model` | Model name. |
| `tables` | Table name → `TableReport`. |
| `total_duration_s` | Run time in seconds. |
| `total_input_tokens`, `total_output_tokens` | Token totals. |
| `estimated_cost_usd` | Estimated cost. |
| `print_summary()` | Prints a table of the above. |
| `save_html_report(path)` | Writes the HTML report. |

`TableReport` has `row_count`, `duration_s`, `mode` (`direct` or `codegen`), `schema_hash`, `columns` (column → `ColumnReport`), and the totals `llm_calls`, `input_tokens`, `output_tokens`, `cost_usd` and `from_cache`. `ColumnReport` has `strategy` (`direct_llm`, `codegen_simple`, `codegen_semantic` or `fk_sampler`), `from_cache`, `generated_function`, `llm_calls`, `input_tokens`, `output_tokens` and `cost_usd`.

## CodegenCache

`CodegenCache(cache_dir=".syda_cache")` reads and writes the code-gen files, and `compute_schema_hash(schema_source, user_prompt="")` gives the 16-character hash in their names. You rarely need either: pass `output_dir` or `cache_dir` to `generate_for_schemas` instead.
