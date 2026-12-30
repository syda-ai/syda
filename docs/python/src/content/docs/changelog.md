---
title: Changelog
description: What is new in syda 1.0.0, the first stable release of the Python library, with a link to the full history of every release.
---

The highlights below are the library changes in 1.0.0, the first stable release. Every change, for every release, is in the [full changelog on GitHub](https://github.com/syda-ai/syda/blob/main/CHANGELOG.md).

## 1.0.0 (2026-12-30)

### New

- **Scenarios.** `ScenarioEngine` plans whole business processes across tables: exact counts per path, matching keys, ordered timestamps and checks after generation. See [Scenarios](../guides/scenarios/).
- **Syda Studio tools in the MCP server.** With `SYDA_STUDIO_URL` and `SYDA_STUDIO_TOKEN` set, `syda-mcp` drafts scenarios with Studio's AI, saves and runs a Studio account's scenarios, shows and downloads their data and test-writes runs into saved databases (`studio_*` tools); `syda.studio_client.StudioClient` does the same from Python. See [Syda Studio tools](../reference/mcp-server/#syda-studio-tools).
- **`query_dataset` MCP tool.** Ask questions about a generated dataset: it loads the CSV files in `output_dir` and runs one read-only SQL query. See [MCP server](../reference/mcp-server/).
- **Ready-made values.** Name a generator for a column (`generator: person.email`) and Syda fills it from bundled reference data: real US and international places, people whose names fit their country, NPIs, ICD-10 codes, IBANs, routing numbers and test card numbers, with related columns agreeing. `syda.ready_made.catalog()`, `fill()` and `generator()` for code. See [Ready-made values](../guides/ready-made-values/).
- **Totals that add up.** A new check kind, `sum_matches`, says a number is the sum of the rows linked to it, and generation makes it true. The rows can add up a column or a formula over their own columns, such as quantity × unit price. It also counts rows and takes the lowest, highest or average, adds up only the rows meeting a condition, handles signed sums such as credits minus debits, can state a limit (at most or at least) in place of equal, weights an average, and reconciles a total with other columns of its own row, such as a balance and its opening balance. See [Scenarios](../guides/scenarios/#check-the-rules).
- **Shared catalog tables.** `ScenarioDefinition.catalogs` makes tables such as products once for the whole dataset; every instance picks from them.
- **Varying and per-path row counts.** `maxRecordsPerInstance` gives each instance a range of rows, `repeatWith` gives one row per row of an earlier step, and a path can set its own counts with `recordsPerInstance`.
- **Automatic repair.** `ScenarioEngine.generate(..., repair_attempts=N)` regenerates rows that break a check and reports them in `result.repairs`.
- **Code-gen for large scenario tables.** Scenario tables follow `generation_mode` and the new `ModelConfig.codegen_threshold`. Free text is written for at most 200 rows per table, so model calls stay bounded as tables grow.
- **Code-gen sandbox.** `ModelConfig(codegen_sandbox=True)` or `SYDA_CODEGEN_SANDBOX=1` runs model-written code in an isolated child process, or in a separate runner with `SYDA_CODEGEN_RUNNER_URL`. See [Large datasets](../guides/large-datasets/#run-model-written-code-safely).
- **Richer database reading.** `DatabaseSchemaLoader` reads comments, text lengths, decimal places, simple `CHECK` ranges and defaults, and optionally row counts (`row_counts=True`) and short value lists (`example_values=True`).
- **`ScenarioCheck.describe()` and `tables()`** give a check as a sentence and the tables it reads.
- **`generate_for_schemas(generation_mode=...)`** overrides the mode for one call.
- **Test writes.** `DatabaseSchemaLoader.write_to_database(..., dry_run=True)` does every step, then rolls it back, so the database's own rules are tested and nothing changes. It returns what it wrote or would write, and writes into an existing table or column whose name differs only in case, underscores or a plural `s`. See [Databases](../guides/databases/#writing-back).

### Changed

- **OpenAI defaults** in the CLI and MCP server are now `gpt-5.4-mini`, with `gpt-5.5` as the quality suggestion.
- **Scenario prompts spell out each check** as a sentence, so the model aims to pass them.
- **Scenario timestamps** start at irregular times over the period, and each instance moves at its own pace.

### Fixed

- Each table gets its own code-gen functions, even when two tables share a column name.
- `min`, `max`, `decimals`, `pattern` and `format` work next to `type`, not only inside `constraints`.
- Foreign keys written as `{"table": ..., "column": ...}` link the tables, and an unreadable foreign key raises an error instead of being skipped.
- Saving one table's code-gen cache no longer deletes another table's cache file.
- `generate_for_sqlalchemy_models` works again, and takes `cache_dir`, `max_workers` and `generation_mode`.
- Custom generators see every row and column of earlier tables in `parent_dfs`, also with `output_dir`.
- On PostgreSQL, a `CHECK` list such as `category IN ('Electronics', 'Home')` on a `VARCHAR` column is read as the column's allowed values.
- Values a scenario sets itself (step `values` and path `overrides`) must fit their columns, like generated values; a list gives each row one of its values. Before, a list was written as text.
- `write_to_database` names the column, its length and an example value when a value is too long (`ValueTooLongError`), before writing anything.
- Unique columns stay unique across the whole table, also when it is made in several batches and with a `max_length`; only repeats are renamed, and emails keep their domain.
- The `syda` command reads `.env` from the folder it runs in.
- `extra_kwargs` connection settings (`base_url`, `default_headers`, `timeout`, `max_retries`) reach every provider again, so gateway setups work.
- The foreign key check now also works when results are written to `output_dir`, and raises on orphaned keys.
- Boolean columns written by a model are no longer empty.
- Wide tables (about 100 columns) fit in model requests and work with newer Claude models.
- Code-gen writes functions again on strict-output models, and its columns are applied once, so uniqueness and `min`/`max` fixes stick.
- Unique columns made by code stay unique in scenario tables.
- Rows a model sends as a bare list are kept instead of retried.
- `generate_for_schemas` rejects unknown keyword arguments again.
- Rule expressions in SQL style (`IS NOT NULL`, `AND`, `<>`) are read correctly, and unreadable expressions fail when the scenario is defined.
- Database `CHECK` constraints on decimals give the right minimum (`amount > 0` on `NUMERIC(10, 2)` is 0.01).

## Earlier releases

| Version | Date | Highlights |
|---------|------|------------|
| 0.4.0 | 2026-08-08 | The [MCP server](../reference/mcp-server/), `syda-mcp`. |
| 0.3.0 | 2026-06-27 | Parallel table generation, pydantic-ai 2.x support. |
| 0.2.0 | 2026-06-08 | Code-gen cache, `force_llm`, run reports, and tables written to disk as they finish. |
| 0.1.0 | 2026-05-26 | The [`syda` command](../reference/cli/). |
