---
title: Command line
description: Every syda command and option, for generating data from YAML or JSON schemas, validating them, and working with a live database.
---

The `syda` command comes with the package. It generates data from YAML or JSON schema files, checks them, and reads from and writes to databases. You don't write any Python.

```text
$ syda --help
Usage: syda [OPTIONS] COMMAND [ARGS]...

  syda — AI-powered synthetic data generation.

Options:
  --help  Show this message and exit.

Commands:
  db        Database integration: infer schemas and generate data from a...
  generate  Generate synthetic data from schema(s).
  validate  Validate schema file(s) without generating data.
  version   Print syda version and exit.
```

## Provider and key

When you don't pass `--provider`, `syda generate` and `syda db generate` pick the provider from the first of these variables that is set, in this order:

| Variable | Provider | Default model |
|----------|----------|---------------|
| `ANTHROPIC_API_KEY` | `anthropic` | `claude-haiku-4-5-20251001` |
| `OPENAI_API_KEY` | `openai` | `gpt-5.4-mini` |
| `GEMINI_API_KEY` | `gemini` | `gemini-flash-latest` |
| `GROK_API_KEY` | `grok` | `grok-4.3` |
| `AZURE_OPENAI_API_KEY` | `azureopenai` | `gpt-5-mini` (set `--model` to your deployment) |

`openai_compatible` is never picked on its own: pass `--provider openai_compatible --base-url ...`. `--api-key` (or the `SYDA_API_KEY` variable) overrides the provider's own variable.

For Azure OpenAI, pass your endpoint as `--base-url` and your deployment name as `--model`.

Both commands also load a `.env` file from the folder you run them in, or the nearest folder above it that has one. A key already set in your shell wins over the file.

## syda generate

Generate data from one schema file or a folder of them.

```bash
syda generate --schema PATH [options]
```

Each `.yml`, `.yaml` or `.json` file is one table, named after the file (`patient.yml` → `patient`). Foreign keys between files work as in Python, and parents are made first.

| Option | Default | Meaning |
|--------|---------|---------|
| `--schema`, `-s PATH` | required | A schema file, or a folder of them. |
| `--rows`, `-n N` | `10` | Rows per table. |
| `--output`, `-o FILE` | | Write one table to this file. Only with a single schema. |
| `--output-dir DIR` | current folder | One file per table in this folder. |
| `--format`, `-f` | from `--output`, else `csv` | `csv` or `json`. |
| `--provider`, `-p` | from your keys | `anthropic`, `openai`, `gemini`, `grok`, `openai_compatible` or `azureopenai`. |
| `--model`, `-m NAME` | per provider | Model name. |
| `--api-key KEY` | provider variable | API key. Also read from `SYDA_API_KEY`. |
| `--base-url URL` | | Server address, for `openai_compatible` (and Azure endpoints). |
| `--prompt TEXT` | | Extra instructions for every table. |
| `--temperature` | provider default | 0.0 to 1.0. |
| `--max-tokens N` | `8192` | Longest answer per request. |
| `--batch-size N` | chosen by size | Rows per request in direct mode. |
| `--large-dataset` | off | Force code-gen mode. Code-gen also starts on its own above 500 rows. |
| `--workers N` | `1` | Tables made at the same time. |

Use either `--output` or `--output-dir`, not both. With neither, files go to the current folder, with a warning.

```bash
# One table to CSV
syda generate --schema schemas/patient.yml --rows 100 --output patients.csv

# One table to JSON
syda generate --schema schemas/patient.yml --rows 100 --output patients.json

# A folder of linked tables
syda generate --schema schemas/ --rows 50 --output-dir output/

# Choose the provider and model, add context
syda generate --schema schemas/ --rows 50 --output-dir output/ \
  --provider openai --model gpt-5.5 \
  --prompt "Patients of a rural clinic in Ohio"

# A local model through Ollama
syda generate --schema schemas/ --rows 20 --output-dir output/ \
  --provider openai_compatible --base-url http://localhost:11434/v1 --model llama3

# Large tables in parallel
syda generate --schema schemas/ --rows 10000 --output-dir output/ --workers 4
```

## syda validate

Check schema files without calling a model.

```bash
syda validate --schema PATH
```

| Option | Meaning |
|--------|---------|
| `--schema`, `-s PATH` | A schema file, or a folder of them. Required. |

```text
  [OK] category (schemas/category.yml)
  [FAIL] product: Schema validation failed for 'schemas/product.yml': ...
  Value error, Field 'price' has invalid type: 'money'

Error: 1 schema(s) failed validation.
```

## syda db infer

Read a database's tables and save one schema file per table.

```bash
syda db infer --db-url URL --output-dir DIR [options]
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--db-url`, `-d URL` | required | SQLAlchemy URL: `sqlite:///shop.db`, `postgresql://user:pass@host/db`, `mysql+pymysql://user:pass@host/db`. |
| `--output-dir`, `-o DIR` | required | Folder for the schema files. |
| `--tables`, `-t LIST` | all tables | Comma-separated table names. |
| `--format`, `-f` | `yaml` | `yaml` or `json`. |

```bash
syda db infer --db-url sqlite:///shop.db --output-dir schemas/
syda db infer --db-url "$DATABASE_URL" --output-dir schemas/ --tables customers,orders --format json
```

Edit the files to add descriptions, then generate with `syda generate --schema schemas/`.

## syda db generate

Read a database's tables, generate data for them, and optionally insert it.

```bash
syda db generate --db-url URL [options]
```

| Option | Default | Meaning |
|--------|---------|---------|
| `--db-url`, `-d URL` | required | SQLAlchemy URL. |
| `--rows`, `-n N` | `10` | Rows per table. |
| `--tables`, `-t LIST` | all tables | Comma-separated table names. |
| `--output-dir`, `-o DIR` | | Also write files here. |
| `--format`, `-f` | `csv` | `csv` or `json`, with `--output-dir`. |
| `--write-back`, `-w` | off | Insert the rows into the database, parents first. |
| `--if-exists` | `append` | With `--write-back`: `append`, `replace` (delete existing rows, then insert; tables and constraints are kept) or `fail` (stop if a table already exists, even an empty one). |
| `--provider`, `-p`, `--model`, `-m`, `--api-key`, `--base-url`, `--prompt`, `--temperature`, `--max-tokens`, `--batch-size`, `--large-dataset`, `--workers` | | As in `syda generate`. |

```bash
# Generate and insert
syda db generate --db-url sqlite:///shop.db --rows 50 --write-back

# Replace existing rows in two tables, keep CSV copies
syda db generate --db-url "$DATABASE_URL" --tables customers,orders --rows 100 \
  --write-back --if-exists replace --output-dir output/
```

See [Load into a database](../../guides/databases/) for what is read and how rows are written.

## syda version

```bash
syda version
# syda 0.4.0
```

## Exit codes

| Code | Meaning |
|------|---------|
| `0` | Success. |
| `1` | Generation, validation, connection or write-back failed. The message says why. |
| `2` | Wrong options (a missing `--schema`, both `--output` and `--output-dir`) or no provider key found. |
