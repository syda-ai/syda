"""
Syda MCP server.

Exposes Syda's synthetic data generation capabilities to AI agents
(Claude Desktop, Cursor, Windsurf, etc.) over the Model Context Protocol.

Runs over stdio. Six local tools:
  - generate_from_schema  (primary)
  - query_dataset         (read-only SQL over generated CSVs)
  - validate_schema
  - infer_schema_from_db
  - get_providers
  - get_run_report

And, with SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN set, ten Syda Studio tools that
use a Studio account's saved scenarios, runs and database connections:
  - studio_list_scenarios, studio_draft_scenario, studio_save_scenario,
    studio_run_scenario, studio_get_run, studio_get_rows, studio_download_run,
    studio_list_connections, studio_connection_tables, studio_export_run

Install:
    pip install "syda[mcp]"

Configure in Claude Desktop (~/Library/Application Support/Claude/claude_desktop_config.json):
    {
      "mcpServers": {
        "syda": { "command": "syda-mcp" }
      }
    }

Environment variables (or .env in cwd):
    ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY / GROK_API_KEY
    SYDA_STUDIO_URL, SYDA_STUDIO_TOKEN (optional, for the Studio tools)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            'The MCP extra is not installed. Run: pip install "syda[mcp]"'
        ) from exc

from dotenv import find_dotenv, load_dotenv

from .query import query_dataset

# find_dotenv()'s default search walks up from the *caller's file location*
# (via stack-frame introspection), not the working directory. That's a no-op
# for a real pip/wheel install (mcp_server.py lives deep in site-packages,
# nowhere near a project's .env) even though this module's own docstring and
# docs/mcp.md both promise ".env in cwd" auto-loading — it only ever worked
# by coincidence in an editable dev install, where this file's on-disk path
# happens to sit next to the repo's .env. usecwd=True makes the promise true
# for CLI usage, where the caller cd's into the project first.
#
# GUI-launched servers (Claude Desktop et al. spawning `.venv/bin/syda-mcp`
# directly) start with an unrelated cwd — often the app's own working
# directory — so usecwd=True comes up empty too. Fall back to the venv's
# parent directory: for the common `python -m venv .venv` layout that's the
# project root, right next to .env, and it's derived from the interpreter's
# own install location rather than the (unreliable) launch-time cwd. Only
# trust this when actually running inside a venv, so a system-Python install
# doesn't go hunting for a ".env" next to sys.prefix (e.g. "/usr/.env").
_env_path = find_dotenv(usecwd=True)
if not _env_path and sys.prefix != sys.base_prefix:
    _venv_parent_env = os.path.join(os.path.dirname(sys.prefix.rstrip(os.sep)), ".env")
    if os.path.isfile(_venv_parent_env):
        _env_path = _venv_parent_env
load_dotenv(_env_path)

mcp = FastMCP(
    "syda",
    instructions=(
        "Syda generates realistic multi-table synthetic data with full referential integrity "
        "using LLMs. Use it when a user needs test data, dev/staging database seeds, demo "
        "datasets, ML training data, or privacy-safe copies of production schemas.\n\n"
        "Division of labour: YOU design the schema (tables, columns, relationships, prompts); "
        "Syda handles LLM generation, FK integrity, codegen optimisation for large tables, "
        "and cost tracking. The primary tool is generate_from_schema — pass a schema dict "
        "describing each table's columns and the tool returns generated data plus a full "
        "cost/token report. After generating with output_dir set, use query_dataset to "
        "answer the user's questions about the data or verify its quality with SQL.\n\n"
        "Supported providers: anthropic (Claude), openai (GPT), gemini, grok, azureopenai, "
        "openai_compatible (Ollama, Groq, etc.). Provider is auto-detected from env vars if "
        "not specified.\n\n"
        "The MCP boundary defaults to direct generation so prompts cannot cause generated "
        "Python to execute in the server process.\n\n"
        "If the user has a Syda Studio account (SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN set), the "
        "studio_* tools draft scenarios with Studio's AI (from a saved database's tables too), save "
        "and run them, and can test-write a run into their "
        "saved databases (studio_export_run, rolled back by default). Write for real only when "
        "the user asks."
    ),
)


# ── Helpers ───────────────────────────────────────────────────────────────────

# DB drivers (SQLAlchemy/psycopg2/etc.) often embed the full connection string —
# including a cleartext password — in their exception text. Redact it so it
# never round-trips back through a tool response.
_CREDENTIALS_IN_URL_RE = re.compile(r'(://)[^/@\s]+:[^/@\s]+@')


def _redact_url_credentials(text: str) -> str:
    return _CREDENTIALS_IN_URL_RE.sub(r'\1***:***@', text)


def _tool_error(exc: Exception, suggestion: str = "") -> Dict[str, Any]:
    return {
        "ok": False,
        "error": type(exc).__name__,
        "message": _redact_url_credentials(str(exc)),
        "suggestion": suggestion,
    }


def _df_preview(df, n: int = 5) -> List[Dict[str, Any]]:
    return json.loads(
        df.head(n).to_json(orient="records", date_format="iso", default_handler=str)
    )


@contextlib.contextmanager
def _stdout_silenced():
    """Swallow stdout writes for the duration of the block.

    The core generation/schema-loading code (syda/generate.py,
    db_schema_loader.py, etc.) is riddled with plain print() calls meant for
    CLI usage. Over the stdio MCP transport, stdout IS the JSON-RPC wire —
    any stray print() interleaves garbage lines with protocol messages and
    corrupts the stream. mcp's stdio_server() captures sys.stdout.buffer
    once at server startup (before any tool call runs) and writes directly
    to that captured buffer, so reassigning the sys.stdout *name* here does
    not touch the real transport — it only affects code that calls the
    print() builtin, which resolves sys.stdout dynamically at call time.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _build_generator(provider: Optional[str], model: Optional[str],
                     api_key: Optional[str], temperature: float,
                     max_tokens: int, generation_mode: str,
                     batch_size: Optional[int], max_workers: int,
                     extra_kwargs: Optional[Dict[str, Any]] = None):
    """Build a SyntheticDataGenerator from MCP tool parameters."""
    from syda import SyntheticDataGenerator, ModelConfig

    if generation_mode == "auto":
        generation_mode = "direct"
    elif generation_mode == "codegen" and os.getenv(
        "SYDA_ALLOW_UNSAFE_CODEGEN", ""
    ).lower() not in {"1", "true", "yes"}:
        raise ValueError(
            "Codegen is disabled at the MCP boundary because it executes "
            "LLM-generated Python. Use generation_mode='direct', or explicitly "
            "set SYDA_ALLOW_UNSAFE_CODEGEN=true only inside an isolated sandbox."
        )

    if not provider:
        # Auto-detect from env — same keys as syda/llm.py
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
            model = model or "claude-haiku-4-5-20251001"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
            model = model or "gpt-5.4-mini"
        elif os.getenv("GEMINI_API_KEY"):
            provider = "gemini"
            model = model or "gemini-flash-latest"
        elif os.getenv("GROK_API_KEY"):
            provider = "grok"
            model = model or "grok-4.3"
        elif os.getenv("AZURE_OPENAI_API_KEY"):
            provider = "azureopenai"
        else:
            raise ValueError(
                "No API key found. Set one of: ANTHROPIC_API_KEY, OPENAI_API_KEY, "
                "GEMINI_API_KEY, GROK_API_KEY, or AZURE_OPENAI_API_KEY."
            )

    mc_kwargs: Dict[str, Any] = {
        "provider": provider,
        "model_name": model or "claude-haiku-4-5-20251001",
        "temperature": temperature,
        "max_tokens": max_tokens,
        "generation_mode": generation_mode,
        "max_workers": max_workers,
    }
    if batch_size:
        mc_kwargs["batch_size"] = batch_size

    # Build extra_kwargs: start with provider defaults, then merge user overrides.
    # Provider defaults ensure required fields are always present (e.g. Grok base_url,
    # openai_compatible base_url) while letting users override or extend them.
    merged_extra: Dict[str, Any] = {}
    if provider == "grok":
        merged_extra = {"base_url": "https://api.x.ai/v1"}
    if extra_kwargs:
        merged_extra.update(extra_kwargs)
    # azureopenai has no dedicated api_key constructor kwarg on
    # SyntheticDataGenerator — pydantic-ai's AzureProvider only reads the key
    # from extra_kwargs["api_key"] (or the AZURE_OPENAI_API_KEY env var), so
    # route the tool's top-level api_key override there for this provider.
    if provider == "azureopenai" and api_key and "api_key" not in merged_extra:
        merged_extra["api_key"] = api_key
    if merged_extra:
        mc_kwargs["extra_kwargs"] = merged_extra

    # Validate openai_compatible always has base_url
    if provider == "openai_compatible" and "base_url" not in merged_extra:
        raise ValueError(
            "openai_compatible requires 'base_url' in extra_kwargs. "
            "Example: extra_kwargs={'base_url': 'http://localhost:11434/v1', 'api_key': 'ollama'}"
        )

    # Azure requires azure_endpoint
    if provider == "azureopenai" and "azure_endpoint" not in merged_extra:
        raise ValueError(
            "azureopenai requires 'azure_endpoint' in extra_kwargs. "
            "Example: extra_kwargs={'azure_endpoint': 'https://your-resource.openai.azure.com/', "
            "'api_version': '2024-02-01'}"
        )

    if api_key:
        if provider == "anthropic":
            return SyntheticDataGenerator(
                model_config=ModelConfig(**mc_kwargs),
                anthropic_api_key=api_key,
            )
        elif provider in ("openai", "openai_compatible"):
            return SyntheticDataGenerator(
                model_config=ModelConfig(**mc_kwargs),
                openai_api_key=api_key,
            )
        elif provider == "gemini":
            return SyntheticDataGenerator(
                model_config=ModelConfig(**mc_kwargs),
                gemini_api_key=api_key,
            )
        elif provider == "grok":
            return SyntheticDataGenerator(
                model_config=ModelConfig(**mc_kwargs),
                grok_api_key=api_key,
            )
        # azureopenai: api_key was already routed into extra_kwargs above.

    return SyntheticDataGenerator(model_config=ModelConfig(**mc_kwargs))


# ── Tools ─────────────────────────────────────────────────────────────────────

@mcp.tool()
def generate_from_schema(
    schema: Dict[str, Any],
    sample_sizes: Optional[Dict[str, int]] = None,
    default_sample_size: int = 10,
    prompts: Optional[Dict[str, str]] = None,
    output_dir: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    temperature: float = 0.8,
    max_tokens: int = 8192,
    generation_mode: str = "direct",
    batch_size: Optional[int] = None,
    max_workers: int = 1,
    preview_rows: int = 3,
) -> Dict[str, Any]:
    """Generate synthetic data from a schema dict and return previews + a cost report.

    This is the primary Syda tool. You design the schema; Syda handles LLM
    generation, FK ordering, and cost tracking.

    Schema format — each key is a table name, value is a column dict:
    {
      "customers": {
        "customer_id": {"type": "integer", "primary_key": true},
        "email":       {"type": "email",   "unique": true},
        "plan":        {"type": "string",  "enum": ["free","pro","enterprise"]}
      },
      "orders": {
        "order_id":    {"type": "integer", "primary_key": true},
        "customer_id": {"type": "foreign_key", "references": {"schema": "customers", "field": "customer_id"}},
        "amount":      {"type": "float",   "min": 5.0, "max": 500.0}
      }
    }

    Supported column types: integer, float, string, text, email, date, boolean, foreign_key.
    For foreign_key columns, "references" must be {"schema": "<parent table>", "field": "<parent column>"}
    (or the string shorthand "parent_table.parent_column").
    Add "enum": [...] on any string column to declare fixed values.
    Add "primary_key": true, "unique": true, "not_null": true as constraints.

    Args:
        schema:               Table → column definitions dict (see above).
        sample_sizes:         Rows per table e.g. {"customers": 100, "orders": 500}.
                              Omit to use default_sample_size for all tables.
        default_sample_size:  Fallback row count when not in sample_sizes (default 10).
        prompts:              Per-table generation prompts e.g. {"customers": "US customers only"}.
        output_dir:           Save CSVs here. When set, large tables stream to disk (RAM-bounded).
                              Pass null to return data in-memory only.
        provider:             LLM provider: anthropic, openai, gemini, grok, azureopenai,
                              openai_compatible. Auto-detected from env vars if omitted.
        model:                Model name e.g. "claude-haiku-4-5-20251001". Provider default if omitted.
        api_key:              API key override. Uses env var if omitted.
        extra_kwargs:         Provider-specific parameters passed to ModelConfig.extra_kwargs.
                              Required for some providers:
                                azureopenai:       {"azure_endpoint": "https://...", "api_version": "2024-02-01"}
                                openai_compatible: {"base_url": "http://localhost:11434/v1", "api_key": "ollama"}
                              Optional for others:
                                grok:              {"base_url": "https://api.x.ai/v1"}  (already defaulted)
                                any provider:      {"response_mode": "tools"}  (custom response parsing)
        temperature:          Sampling temperature 0.0–1.0 (default 0.8).
        max_tokens:           Max tokens per LLM call (default 8192).
        generation_mode:      "direct" (default), "auto", or "codegen".
                              The MCP boundary resolves auto to direct. Codegen is
                              blocked unless the server explicitly opts in from an
                              isolated sandbox.
        batch_size:           Max rows per LLM call in direct mode. Auto-selected if omitted.
        max_workers:          Tables to generate concurrently (default 1 = sequential).
        preview_rows:         Rows to include in the preview response (default 3).

    Returns:
        ok, tables (name → preview rows), row_counts, report (cost/tokens/time),
        output_files (when output_dir is set).
    """
    try:
        import threading
        from syda import SyntheticDataGenerator

        generator = _build_generator(
            provider, model, api_key, temperature, max_tokens,
            generation_mode, batch_size, max_workers,
            extra_kwargs=extra_kwargs,
        )

        # syda uses agent.run_sync() which fails when called inside an already-
        # running asyncio event loop (the MCP server's async context). Running in
        # a dedicated thread gives pydantic-ai a clean loop to work with.
        _result: list = [None]
        _exc:    list = [None]

        def _run():
            try:
                with _stdout_silenced():
                    _result[0] = generator.generate_for_schemas(
                        schemas=schema,
                        sample_sizes=sample_sizes or {},
                        default_sample_size=default_sample_size,
                        prompts=prompts or {},
                        output_dir=output_dir,
                    )
            except Exception as e:
                _exc[0] = e

        t = threading.Thread(target=_run)
        t.start()
        t.join()
        if _exc[0]:
            raise _exc[0]
        results = _result[0]

        report = generator.last_report
        tables_preview = {}
        row_counts = {}

        for name, df in results.items():
            row_counts[name] = report.tables[name].row_count if (
                report and name in report.tables
            ) else len(df)
            # When output_dir is set, df may be slim (FK cols only) — read CSV for preview
            if output_dir and len(df) < row_counts[name]:
                import pandas as pd
                csv = os.path.join(output_dir, f"{name.lower()}.csv")
                if os.path.exists(csv):
                    df = pd.read_csv(csv, float_precision="round_trip")
            tables_preview[name] = _df_preview(df, preview_rows)

        report_summary = {}
        if report:
            report_summary = {
                "total_rows":         sum(t.row_count for t in report.tables.values()),
                "total_llm_calls":    sum(t.llm_calls for t in report.tables.values()),
                "total_input_tokens": sum(t.input_tokens for t in report.tables.values()),
                "total_output_tokens":sum(t.output_tokens for t in report.tables.values()),
                "estimated_cost_usd": round(report.estimated_cost_usd, 4),
                "total_time_s":       round(report.total_duration_s, 1),
                "model":              f"{generator.model_config.provider}/{generator.model_config.model_name}",
                "per_table": {
                    name: {
                        "rows":          t.row_count,
                        "mode":          t.mode,
                        "llm_calls":     t.llm_calls,
                        "input_tokens":  t.input_tokens,
                        "output_tokens": t.output_tokens,
                        "cost_usd":      round(t.cost_usd, 4),
                        "duration_s":    round(t.duration_s, 1),
                    }
                    for name, t in report.tables.items()
                },
            }

        output_files = {}
        if output_dir:
            for name in results:
                csv = os.path.join(output_dir, f"{name.lower()}.csv")
                if os.path.exists(csv):
                    output_files[name] = csv

        return {
            "ok": True,
            "tables": tables_preview,
            "row_counts": row_counts,
            "report": report_summary,
            "output_files": output_files,
            "message": (
                f"Generated {sum(row_counts.values()):,} rows across "
                f"{len(row_counts)} table(s). "
                + (f"Estimated cost: ${report_summary.get('estimated_cost_usd', 0):.4f}. " if report_summary else "")
                + (f"Saved to: {output_dir}" if output_dir else "Data returned in-memory.")
            ),
        }

    except Exception as exc:
        return _tool_error(
            exc,
            "Check your schema format and API key. Call get_providers() to see "
            "which providers are configured. For FK columns use: "
            '{"type": "foreign_key", "references": {"schema": "parent", "field": "id"}}',
        )


@mcp.tool()
def validate_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a schema dict without generating any data or making LLM calls.

    Use this before generate_from_schema to catch issues early:
    missing primary keys, invalid FK references, unsupported column types,
    circular dependencies.

    Args:
        schema: Same format as generate_from_schema.

    Returns:
        ok, tables (summary of each table), relationships (detected FKs),
        warnings, errors.
    """
    try:
        import networkx as nx

        errors = []
        warnings_list = []
        tables_summary = {}
        all_fks = {}

        from .schemas import Schema

        supported_types = Schema.VALID_TYPES

        for table_name, columns in schema.items():
            if not isinstance(columns, dict):
                errors.append(f"{table_name}: columns must be a dict")
                continue

            col_summary = []
            has_pk = False
            table_fks = {}

            for col_name, col_def in columns.items():
                if col_name.startswith("_"):
                    continue
                if not isinstance(col_def, dict):
                    errors.append(f"{table_name}.{col_name}: column definition must be a dict")
                    continue

                col_type = col_def.get("type", "string").lower()
                if col_type not in supported_types:
                    errors.append(
                        f"{table_name}.{col_name}: unsupported type '{col_type}'"
                    )

                if col_def.get("primary_key"):
                    has_pk = True

                # FK parsing mirrors SchemaLoader._load_dict_schema() exactly, so a
                # schema that validates here is guaranteed to generate real FKs.
                is_fk = col_type in ("foreign_key", "fk")
                if is_fk:
                    references = col_def.get("references")
                    parent_table = parent_col = None
                    if isinstance(references, dict):
                        parent_table = references.get("schema")
                        parent_col = references.get("field")
                    elif isinstance(references, str) and "." in references:
                        parent_table, _, parent_col = references.partition(".")

                    if parent_table and parent_col:
                        table_fks[col_name] = (parent_table, parent_col)
                    else:
                        errors.append(
                            f"{table_name}.{col_name}: foreign_key column needs "
                            '"references": {"schema": "<parent table>", "field": "<parent column>"}'
                        )

                col_summary.append({
                    "name": col_name,
                    "type": col_type,
                    "primary_key": bool(col_def.get("primary_key")),
                    "unique": bool(col_def.get("unique")),
                    "nullable": not bool(col_def.get("not_null")),
                    "has_enum": bool(col_def.get("enum")),
                    "is_fk": is_fk,
                })

            if not has_pk:
                warnings_list.append(f"{table_name}: no primary_key column declared")

            tables_summary[table_name] = {
                "columns": len(col_summary),
                "primary_key": has_pk,
                "foreign_keys": list(table_fks.keys()),
                "column_details": col_summary,
            }
            all_fks[table_name] = table_fks

        # Validate FK references point to existing tables/columns
        relationships = []
        for child_table, fks in all_fks.items():
            for col, (parent_table, parent_col) in fks.items():
                if parent_table not in schema:
                    errors.append(
                        f"{child_table}.{col}: references unknown table '{parent_table}'"
                    )
                elif parent_col not in {
                    name for name in schema[parent_table]
                    if not name.startswith("_")
                }:
                    errors.append(
                        f"{child_table}.{col}: references unknown column "
                        f"'{parent_table}.{parent_col}'"
                    )
                else:
                    relationships.append({
                        "child": f"{child_table}.{col}",
                        "parent": f"{parent_table}.{parent_col}",
                    })

        # Check for cycles
        if not errors:
            try:
                g = nx.DiGraph()
                for table in schema:
                    g.add_node(table)
                for child, fks in all_fks.items():
                    for _, (parent, _) in fks.items():
                        if parent in schema:
                            g.add_edge(parent, child)
                if not nx.is_directed_acyclic_graph(g):
                    errors.append("Circular FK dependency detected — schema has a cycle")
            except Exception:
                pass

        return {
            "ok": len(errors) == 0,
            "tables": tables_summary,
            "relationships": relationships,
            "warnings": warnings_list,
            "errors": errors,
            "message": (
                f"Schema valid — {len(schema)} table(s), {len(relationships)} relationship(s)."
                if not errors else
                f"{len(errors)} error(s) found. Fix them before generating."
            ),
        }

    except Exception as exc:
        return _tool_error(exc, "Ensure schema is a valid dict of table definitions.")


@mcp.tool()
def infer_schema_from_db(
    db_url: Optional[str] = None,
    tables: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Connect to a database and infer schemas from its structure.

    Returns a schema dict ready to pass directly to generate_from_schema,
    plus a list of detected FK relationships. No data is read — only schema
    metadata (column names, types, PKs, FKs via INFORMATION_SCHEMA queries).

    Credentials can be supplied four ways (in priority order):
      1. db_url parameter — embed directly: "postgresql://user:pass@host/db"
      2. SYDA_DB_URL env var — set once in MCP config, never type in chat
      3. DATABASE_URL env var — standard 12-factor convention
      4. DB_HOST + DB_NAME (+ DB_USER, DB_PASSWORD, DB_PORT) — syda's
         existing per-component convention used in the CLI examples

    Supported databases: PostgreSQL, MySQL, SQLite (any SQLAlchemy dialect).

    Args:
        db_url: SQLAlchemy connection URL. Falls back to SYDA_DB_URL or
                DATABASE_URL env var if not provided.
                Examples:
                  "postgresql://user:pass@localhost:5432/mydb"
                  "mysql+pymysql://user:pass@localhost/mydb"
                  "sqlite:///path/to/database.db"
        tables: Specific table names to infer (default: all tables).

    Returns:
        ok, schema (ready for generate_from_schema), tables (list), relationships.
    """
    try:
        from syda import DatabaseSchemaLoader

        # Credential resolution (priority order):
        #   1. db_url parameter (explicit)
        #   2. SYDA_DB_URL env var (MCP-specific single URL)
        #   3. DATABASE_URL env var (12-factor convention)
        #   4. DB_USER / DB_PASSWORD / DB_HOST / DB_PORT / DB_NAME
        #      (syda's existing per-component convention used in examples)
        resolved_url = db_url or os.getenv("SYDA_DB_URL") or os.getenv("DATABASE_URL")

        if not resolved_url:
            db_user = os.getenv("DB_USER")
            db_pass = os.getenv("DB_PASSWORD")
            db_host = os.getenv("DB_HOST")
            db_port = os.getenv("DB_PORT", "5432")
            db_name = os.getenv("DB_NAME")
            if db_host and db_name:
                # URL-encode credentials — a raw '@', ':', or '/' in the
                # password would otherwise break URL parsing (or worse,
                # get misread as part of the host/port).
                auth = f"{quote_plus(db_user)}:{quote_plus(db_pass or '')}@" if db_user else ""
                resolved_url = f"postgresql+psycopg2://{auth}{db_host}:{db_port}/{db_name}"

        if not resolved_url:
            return _tool_error(
                ValueError("No database URL provided"),
                "Pass db_url directly, or set one of: SYDA_DB_URL, DATABASE_URL, "
                "or DB_HOST + DB_NAME (+ DB_USER, DB_PASSWORD, DB_PORT) in the "
                "MCP server environment config.",
            )

        loader = DatabaseSchemaLoader(resolved_url)
        with _stdout_silenced():
            schemas = loader.load_schemas(table_names=tables)

        # Summarise relationships
        relationships = []
        for tbl_name, tbl_schema in schemas.items():
            for col_name, col_def in tbl_schema.items():
                if col_name.startswith("_"):
                    continue
                if isinstance(col_def, dict) and col_def.get("type") == "foreign_key":
                    references = col_def.get("references")
                    if isinstance(references, dict):
                        relationships.append({
                            "child":  f"{tbl_name}.{col_name}",
                            "parent": f"{references.get('schema')}.{references.get('field')}",
                        })

        return {
            "ok": True,
            "schema": schemas,
            "tables": list(schemas.keys()),
            "relationships": relationships,
            "message": (
                f"Inferred {len(schemas)} table(s) from {resolved_url.split('@')[-1]}. "
                f"Pass the 'schema' field directly to generate_from_schema."
            ),
        }

    except Exception as exc:
        return _tool_error(
            exc,
            "Check your db_url format. Examples: "
            "'postgresql://user:pass@localhost/mydb', "
            "'sqlite:///path/to/db.sqlite', "
            "'mysql+pymysql://user:pass@localhost/mydb'",
        )


@mcp.tool()
def get_providers() -> Dict[str, Any]:
    """List available LLM providers and their configuration status.

    Shows which providers have API keys configured in the environment,
    their recommended models, and approximate pricing.

    Returns:
        ok, providers list with configured/model/notes fields.
    """
    providers = [
        {
            "provider":    "anthropic",
            "configured":  bool(os.getenv("ANTHROPIC_API_KEY")),
            "env_var":     "ANTHROPIC_API_KEY",
            "recommended_model": "claude-haiku-4-5-20251001",
            "fast_model":  "claude-haiku-4-5-20251001",
            "quality_model": "claude-sonnet-5",
            "notes": "Best semantic quality. Haiku is fast/cheap; Sonnet for narrative columns.",
        },
        {
            "provider":    "openai",
            "configured":  bool(os.getenv("OPENAI_API_KEY")),
            "env_var":     "OPENAI_API_KEY",
            "recommended_model": "gpt-5.4-mini",
            "fast_model":  "gpt-5.4-mini",
            "quality_model": "gpt-5.5",
            "notes": "Reliable. gpt-5.4-mini is cost-effective for most schemas.",
        },
        {
            "provider":    "gemini",
            "configured":  bool(os.getenv("GEMINI_API_KEY")),
            "env_var":     "GEMINI_API_KEY",
            "recommended_model": "gemini-flash-latest",
            "fast_model":  "gemini-flash-latest",
            "quality_model": "gemini-pro-latest",
            "notes": "Google Gemini models. Flash is fast and free-tier friendly.",
        },
        {
            "provider":    "grok",
            "configured":  bool(os.getenv("GROK_API_KEY")),
            "env_var":     "GROK_API_KEY",
            "recommended_model": "grok-4.3",
            "fast_model":  "grok-4.3",
            "quality_model": "grok-4.3",
            "notes": "xAI Grok. 2.5x cheaper than Sonnet. Best for cost-sensitive large datasets.",
        },
        {
            "provider":    "azureopenai",
            "configured":  bool(os.getenv("AZURE_OPENAI_API_KEY")),
            "env_var":     "AZURE_OPENAI_API_KEY",
            "recommended_model": "your deployment name",
            "notes": "Azure OpenAI. Also requires azure_endpoint and api_version in extra_kwargs.",
        },
        {
            "provider":    "openai_compatible",
            "configured":  bool(os.getenv("OPENAI_COMPATIBLE_BASE_URL")),
            "env_var":     "OPENAI_COMPATIBLE_BASE_URL + OPENAI_COMPATIBLE_MODEL",
            "recommended_model": "set via OPENAI_COMPATIBLE_MODEL",
            "notes": "Any OpenAI-compatible API: Ollama (local), Groq, Together AI, etc.",
        },
    ]

    configured = [p["provider"] for p in providers if p["configured"]]
    return {
        "ok": True,
        "providers": providers,
        "configured": configured,
        "message": (
            f"{len(configured)} provider(s) configured: {', '.join(configured)}."
            if configured else
            "No providers configured. Set at least one API key env var."
        ),
    }


query_dataset = mcp.tool()(query_dataset)


@mcp.tool()
def get_run_report(format: str = "summary") -> Dict[str, Any]:
    """Return the run report from the most recent generate_from_schema call.

    Includes per-table row counts, LLM call counts, token usage, cost,
    and generation strategy per column (direct_llm / codegen_simple /
    codegen_semantic / fk_sampler).

    Args:
        format: "summary" (default) for totals only, "full" for per-column detail.

    Returns:
        ok, report with cost/token/time breakdown.

    Note: The report is stored per-server-session. Call immediately after
    generate_from_schema while the session is live.
    """
    # The generator instance is not persisted across tool calls in stdio mode.
    # This tool is most useful when called in the same session via the SDK.
    return {
        "ok": False,
        "message": (
            "Run reports are attached to each generate_from_schema response "
            "in the 'report' field. Check the last generate_from_schema "
            "call's response for cost and token details."
        ),
        "hint": (
            "The 'report' field in generate_from_schema responses contains: "
            "total_rows, total_llm_calls, total_input_tokens, total_output_tokens, "
            "estimated_cost_usd, total_time_s, and per_table breakdown."
        ),
    }


# ── Syda Studio (optional) ────────────────────────────────────────────────────
# With SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN set, these tools use the scenarios,
# runs, evaluation and database connections of a Syda Studio account through
# the Studio API (/api/v1). The token's access (read, edit, run, export) decides what
# they may do; create it in Studio under Connections -> API tokens.

def _studio():
    from .studio_client import StudioClient
    return StudioClient.from_env()


def _studio_call(work, suggestion: str = ""):
    from .studio_client import StudioError
    try:
        with _studio() as studio:
            return {"ok": True, **work(studio)}
    except ValueError as exc:  # not configured
        return {"ok": False, "error": str(exc),
                "suggestion": "Set SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN in the MCP server's environment."}
    except StudioError as exc:
        return {"ok": False, "error": str(exc), "status": exc.status, **({"suggestion": suggestion} if suggestion else {})}
    except Exception as exc:  # network and the like
        return _tool_error(exc, "Check that SYDA_STUDIO_URL is reachable from this machine.")


@mcp.tool()
def studio_list_scenarios() -> Dict[str, Any]:
    """List the saved scenarios in the user's Syda Studio account (needs SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN).

    A scenario is a tested data design: tables, rules, workflow and checks. Running
    one in Studio (studio_run_scenario) gives evaluated data, unlike
    generate_from_schema which generates locally from a schema you write.

    Returns:
        ok, scenarios: [{id, title, description, recordCount, tables, updatedAt}]
    """
    return _studio_call(lambda studio: {"scenarios": studio.list_scenarios()})


@mcp.tool()
def studio_run_scenario(scenario_id: str, record_count: Optional[int] = None, wait_seconds: int = 600) -> Dict[str, Any]:
    """Start a run of a saved Studio scenario and wait for it to finish.

    Uses the account's own AI provider, limits and checks, exactly like a run
    started in Studio. Needs a token with run access.

    Args:
        scenario_id: From studio_list_scenarios.
        record_count: Instances to make this time (default: the scenario's own count). Keep it small unless the user asks for more.
        wait_seconds: How long to wait (0 returns at once). If the run is still going, call studio_get_run later.

    Returns:
        ok, run: {id, status (queued/generating/evaluating/complete/failed/cancelled), progress, stage, result (pass/fail/partial), tableRowCounts, metrics}
    """
    def work(studio):
        run = studio.run_scenario(scenario_id, record_count=record_count)
        if wait_seconds > 0:
            run = studio.wait_for_run(run["id"], timeout=wait_seconds)
        return {"run": run}
    return _studio_call(work, "Check the scenario id with studio_list_scenarios, and that the token has run access.")


@mcp.tool()
def studio_get_run(run_id: Optional[str] = None, include_evaluation: bool = False) -> Dict[str, Any]:
    """Get a Studio run's status and results, or the latest runs when run_id is left out.

    Args:
        run_id: A run id; omit it to list the 20 most recent runs.
        include_evaluation: Also return the full evaluation report (metrics and flagged rows) of a finished run.
    """
    def work(studio):
        if not run_id:
            return {"runs": studio.list_runs()}
        result = {"run": studio.get_run(run_id)}
        if include_evaluation and result["run"]["status"] in ("complete", "failed"):
            result["evaluation"] = studio.get_evaluation(run_id)
        return result
    return _studio_call(work)


@mcp.tool()
def studio_download_run(run_id: str, output_dir: str, table: Optional[str] = None) -> Dict[str, Any]:
    """Download a finished Studio run's data into a local folder (CSV files; documents too, if the run has them).

    After downloading, query_dataset can answer questions about the files.

    Args:
        run_id: A finished run.
        output_dir: Local folder to save into (created if missing).
        table: Only this table.
    """
    return _studio_call(lambda studio: {"files": studio.download_run(run_id, output_dir, table=table)},
                        "Only finished (complete) runs can be downloaded.")


@mcp.tool()
def studio_draft_scenario(prompt: str, connection_id: Optional[str] = None, scenario_id: Optional[str] = None,
                          save: bool = False) -> Dict[str, Any]:
    """Have Syda Studio's AI design a scenario from a description, optionally from a saved database's tables.

    The draft has the tables, workflow, paths with their shares, rules and checks.
    Nothing is saved unless save=True (needs a token with edit access); then run it
    with studio_run_scenario. Drafting needs run access and uses the account's AI provider.

    Args:
        prompt: What the data should show, e.g. "orders that are paid, shipped or delivered, 15% cancelled".
        connection_id: Build it from this saved database (studio_list_connections), keeping its names and rules.
        scenario_id: Change this saved scenario instead of starting a new one (with save=True it is updated).
        save: Save the first draft (a new scenario, or the given one updated).

    Returns:
        ok, message (the AI's summary), definitions, and with save=True: scenario {id, title, ...}
    """
    def work(studio):
        current = studio.get_scenario(scenario_id)["definition"] if scenario_id else None
        drafted = studio.draft_scenario(prompt, connection_id=connection_id, definition=current)
        result: Dict[str, Any] = {"message": drafted["message"], "definitions": drafted["definitions"]}
        if drafted.get("ideas"):
            result["ideas"] = drafted["ideas"]
        if save and drafted["definitions"]:
            first = drafted["definitions"][0]
            result["scenario"] = (studio.update_scenario(scenario_id, first) if scenario_id
                                  else studio.create_scenario(first))
        return result
    return _studio_call(work, "Drafting needs run access, saving needs edit access; the account needs an AI provider in Studio.")


@mcp.tool()
def studio_save_scenario(definition: Dict[str, Any], scenario_id: Optional[str] = None) -> Dict[str, Any]:
    """Save a scenario definition to Studio: a new one, or replace scenario_id's (needs edit access).

    Studio checks the definition first and refuses one that can't run, saying why
    (for example a value a column doesn't allow). Get a definition from
    studio_draft_scenario, or from an existing scenario to change it.
    """
    return _studio_call(
        lambda studio: {"scenario": studio.update_scenario(scenario_id, definition) if scenario_id
                        else studio.create_scenario(definition)},
        "Fix what the error names in the definition and save again.")


@mcp.tool()
def studio_get_rows(run_id: str, table: Optional[str] = None, limit: int = 25, offset: int = 0) -> Dict[str, Any]:
    """Look at a page of rows from a finished Studio run, without downloading it.

    Args:
        run_id: A finished run.
        table: One table only (default: a page of every table).
        limit: Rows per table, at most 100.
        offset: Rows to skip, for the next page.
    """
    return _studio_call(lambda studio: studio.get_rows(run_id, table=table, limit=min(max(limit, 1), 100), offset=max(offset, 0)))


@mcp.tool()
def studio_connection_tables(connection_id: str) -> Dict[str, Any]:
    """Read a saved database connection's tables, columns, lengths and rules (as scenario schemas).

    Use it to see what a database holds before drafting a scenario for it.
    """
    return _studio_call(lambda studio: studio.connection_tables(connection_id))


@mcp.tool()
def studio_list_connections() -> Dict[str, Any]:
    """List the database connections saved in the user's Studio account (never their passwords)."""
    return _studio_call(lambda studio: {"connections": studio.list_connections()})


@mcp.tool()
def studio_export_run(run_id: str, connection_id: str, mode: str = "append", dry_run: bool = True,
                      tables: Optional[List[str]] = None) -> Dict[str, Any]:
    """Test-write (default) or write a finished Studio run into one of the user's saved databases.

    With dry_run=True the whole write happens inside a transaction that is rolled
    back: the database checks every key, CHECK rule, length and permission, and
    nothing changes. Use it to see whether generated data fits the real database;
    when it fails, the error says which rule refused it, so the scenario can be
    fixed in Studio. Only set dry_run=False when the user explicitly asks to
    write the data; that needs a token with export access.

    Args:
        run_id: A finished run.
        connection_id: From studio_list_connections.
        mode: "append" adds rows; "replace" deletes the rows already in those tables first.
        dry_run: True (default) tests and rolls back; False writes for real.
        tables: Only these tables of the run.
    """
    if mode not in ("append", "replace"):
        return {"ok": False, "error": "mode must be 'append' or 'replace'."}
    return _studio_call(
        lambda studio: {"export": studio.export_run(run_id, connection_id, mode=mode, dry_run=dry_run, tables=tables)},
        "Read the database's reason above; fix the scenario in Studio, run it again, then test again.",
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
