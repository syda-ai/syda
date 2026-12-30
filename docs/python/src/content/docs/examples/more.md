---
title: More examples
description: A short guide to every example in the syda repository, what each one shows, and where to find it on GitHub.
---

Every example lives in the [`examples` folder on GitHub](https://github.com/syda-ai/syda/tree/main/examples). Most need an API key in a `.env` file next to them; run them from the repository root or their own folder as the script says.

## Start here

| Example | What it shows |
|---------|---------------|
| [`quickstart.py`](https://github.com/syda-ai/syda/blob/main/examples/quickstart.py) | Two linked tables from dict schemas, the [quickstart](../../quickstart/) script. |

## Tables only

| Example | What it shows |
|---------|---------------|
| [`structured_only/example_dict_schemas.py`](https://github.com/syda-ai/syda/blob/main/examples/structured_only/example_dict_schemas.py) | An online shop from dict schemas. See [Online shop](../online-shop/). |
| [`structured_only/example_yaml_schemas.py`](https://github.com/syda-ai/syda/blob/main/examples/structured_only/example_yaml_schemas.py) | A product catalog with categories, suppliers and inventory from YAML files. |
| [`structured_only/example_json_schemas.py`](https://github.com/syda-ai/syda/blob/main/examples/structured_only/example_json_schemas.py) | Users, posts and comments from JSON files. |
| [`structured_only/example_json_output.py`](https://github.com/syda-ai/syda/blob/main/examples/structured_only/example_json_output.py) | Saving JSON files instead of CSV. |
| [`structured_only/example_sqlalchemy_models.py`](https://github.com/syda-ai/syda/blob/main/examples/structured_only/example_sqlalchemy_models.py) | A CRM from SQLAlchemy models. See [From SQLAlchemy models](../from-sqlalchemy/). |
| [`structured_only/hr_employee_example`](https://github.com/syda-ai/syda/tree/main/examples/structured_only/hr_employee_example) | Departments, positions, employees and performance reviews, with custom generators. |
| [`force_llm`](https://github.com/syda-ai/syda/tree/main/examples/force_llm) | 600 products in code-gen mode, with `force_llm` keeping taglines and descriptions with the model. |
| [`invalid_schemas`](https://github.com/syda-ai/syda/tree/main/examples/invalid_schemas) | What schema validation reports for bad types, bad foreign keys and bad templates. |

## Tables and documents

| Example | What it shows |
|---------|---------------|
| [`health_insurance_claims`](https://github.com/syda-ai/syda/tree/main/examples/health_insurance_claims) | Five PostgreSQL tables and four PDF document types. See [Healthcare claims](../healthcare-claims/). |
| [`structured_and_unstructured/retail_yml`](https://github.com/syda-ai/syda/tree/main/examples/structured_and_unstructured/retail_yml) | Retail tables from YAML with PDF receipts, item lists and computed totals. |
| [`structured_and_unstructured/crm_sqlalchemy`](https://github.com/syda-ai/syda/tree/main/examples/structured_and_unstructured/crm_sqlalchemy) | Proposals and contracts as SQLAlchemy template models. |
| [`unstructured_only/healthcare_yml`](https://github.com/syda-ai/syda/tree/main/examples/unstructured_only/healthcare_yml) | Medical reports and lab results as PDFs, with no tables. |

## Databases

| Example | What it shows |
|---------|---------------|
| [`database_integration/example_load_schemas.py`](https://github.com/syda-ai/syda/blob/main/examples/database_integration/example_load_schemas.py) | Read schemas from the bundled SQLite database, generate from them and write the rows back. |
| [`database_integration/example_save_schemas.py`](https://github.com/syda-ai/syda/blob/main/examples/database_integration/example_save_schemas.py) | Save the schemas as YAML files first, then generate from the files and write the rows back. |
| [`database_integration/example_postgres.py`](https://github.com/syda-ai/syda/blob/main/examples/database_integration/example_postgres.py) | The same against PostgreSQL. SQL scripts for PostgreSQL and MySQL demo databases are in the folder. |

## Large datasets

| Example | What it shows |
|---------|---------------|
| [`large_dataset`](https://github.com/syda-ai/syda/tree/main/examples/large_dataset) | A five-table shop on PostgreSQL in direct and code-gen mode, with the code cache and run report, plus benchmark scripts. |

## Models

| Example | What it shows |
|---------|---------------|
| [`model_selection`](https://github.com/syda-ai/syda/tree/main/examples/model_selection) | The same tables with Anthropic, OpenAI, Azure OpenAI, Gemini, Grok and an OpenAI-compatible server. See [Choose a model](../../guides/models/). |

## Command line and MCP

| Example | What it shows |
|---------|---------------|
| [`cli`](https://github.com/syda-ai/syda/tree/main/examples/cli) | `demo.sh` runs every `syda` command against YAML schemas and a demo SQLite database; `demo_large_dataset.sh` covers batching and code-gen. See the [CLI reference](../../reference/cli/). |
| [`mcp`](https://github.com/syda-ai/syda/tree/main/examples/mcp) | Calling the MCP server's tools from Python, and test scripts for the tools. See [MCP server](../../reference/mcp-server/). |
