"""
Structured synthetic data generation using LLMs with SQLAlchemy integration.

This module provides the primary interface for generating synthetic structured data
using Large Language Models (LLMs) with the option to use SQLAlchemy models.

The SyntheticDataGenerator class is the main entry point for generating synthetic
structured data. It takes in a set of schemas (either as YAML/JSON files or Python
dicts) and a set of prompts to generate data for those schemas. The generator
supports generating data for multiple related schemas, including automatically
resolving foreign key dependencies.

The module also provides support for generating unstructured data (such as text or
PDF documents) using templates and LLMs. See the `syda.unstructured` module for
more information.

The library is designed to be extensible, with the ability to add new LLM providers
and custom generators for specific data types.
"""

import pandas as pd
import json
import os
import math
import time
import random
import threading
import pkgutil
import importlib
import inspect
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import networkx as nx
from typing import Dict, List, Optional, Callable, Union, Type, Any, Tuple, cast
from collections.abc import Mapping
from pydantic import BaseModel, create_model, TypeAdapter, Field, model_validator
from pydantic_ai import ToolOutput
from .schemas import ModelConfig, parse_foreign_key
from .llm import create_llm_client, LLMClient
from .output import save_dataframe, save_dataframes, append_dataframe, load_dataframe
from datetime import datetime, timezone
from .codegen_cache import CodegenCache, compute_schema_hash
from .codegen_sandbox import (
    SandboxedColumnGenerator,
    UnsafeGeneratorError,
    run_generators as run_sandboxed_generators,
    sandbox_enabled,
)
from .run_report import RunReport, TableReport, ColumnReport

_STREAM_THRESHOLD = 10_000  # rows; above this, chunks are written directly to disk when output_dir is set


class _GeneratedTables(Mapping):
    """The tables made so far, complete, as custom generators see them (``parent_dfs``).

    With an output folder, a finished table is written to disk and then slimmed
    or dropped from memory to keep memory low. Reading such a table here loads
    it back from its file once, so a generator always gets every row and column.
    """

    def __init__(self, results: Dict[str, Any], written: set, output_dir: Optional[str], ext: str):
        self._results = results
        self._written = written
        self._output_dir = output_dir
        self._ext = ext
        self._loaded: Dict[str, pd.DataFrame] = {}

    def _from_disk(self, name: str) -> bool:
        return bool(self._output_dir) and name in self._written

    def __getitem__(self, name: str) -> pd.DataFrame:
        if self._from_disk(name):
            if name not in self._loaded:
                path = os.path.join(cast(str, self._output_dir), f"{name.lower()}.{self._ext}")
                self._loaded[name] = load_dataframe(path)
            return self._loaded[name]
        return self._results[name]

    def __iter__(self):
        yield from self._results
        yield from (name for name in self._written if name not in self._results and self._from_disk(name))

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, name: object) -> bool:
        return name in self._results or (isinstance(name, str) and self._from_disk(name))


def _mark_codegen(fn):
    """Tag a model-written generator so later passes don't apply it a second time."""
    try:
        fn._syda_codegen = True
    except AttributeError:
        pass
    return fn


def _stream_fmt(path: str) -> str:
    """Infer 'json' or 'csv' from a file path for append_dataframe."""
    return "json" if path.endswith(".json") else "csv"



def _rows_output(row_model: Type[BaseModel]) -> Type[BaseModel]:
    """The output a model returns for a batch of rows: {"response": [row, ...]}.

    Some models (often smaller local ones, with wide tables) send the list of rows
    itself instead of the object around it. That is the same answer, so it is
    accepted rather than sent back for a retry the model tends to repeat.
    """

    class GeneratedRows(BaseModel):
        response: List[row_model] = Field(description="The generated records")  # type: ignore[valid-type]

        @model_validator(mode="before")
        @classmethod
        def _accept_bare_list(cls, value: Any) -> Any:
            return {"response": value} if isinstance(value, list) else value

    return GeneratedRows


_TRUE_WORDS = {"true", "t", "yes", "y", "1"}
_FALSE_WORDS = {"false", "f", "no", "n", "0"}


def _to_bool(value: Any) -> Optional[bool]:
    """A boolean column value as True/False, or None when it isn't one."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    return None

def _schema_too_complex(error: BaseException) -> bool:
    """Whether a provider refused a request because its strict output schema is too large to compile."""
    message = f"{getattr(error, 'body', '')} {error}".lower()
    return getattr(error, "status_code", None) == 400 and (
        "compiled grammar is too large" in message or "schema is too complex" in message
    )

class _ColumnCode(__import__("pydantic").BaseModel):
    column: str
    code: str


# Functions asked for in one code-gen request: about 100 of them ran into the output limit.
_CODEGEN_COLUMNS = 50


def _plain(value: Any) -> Any:
    """A hashable example value for a prompt."""
    return value if isinstance(value, (str, int, float, bool)) else str(value)


class _SchemaAnalysis(__import__("pydantic").BaseModel):
    """The model's code-gen answer: generator source per simple column, and semantic columns.

    A list of {column, code} rather than a dict: Anthropic's strict output mode
    (used with Claude Sonnet 5.5 and other newer models) can only return ``{}``
    for a free-form dict, which left code-gen with no functions at all.
    """
    functions: List[_ColumnCode] = []
    semantic: List[str] = []

    @property
    def simple(self) -> Dict[str, str]:
        return {item.column: item.code for item in self.functions}


def _slim(df: "pd.DataFrame", fk_cols: Optional[set], schema: dict) -> "pd.DataFrame":
    """Return df reduced to fk_cols, or an empty-schema frame if none needed."""
    if fk_cols:
        keep = list(fk_cols & set(df.columns))
        if keep:
            return cast(pd.DataFrame, df[keep])
    return pd.DataFrame(columns=list(schema.keys()))
from .utils import (
    create_empty_dataframe,
    generate_random_value,
    get_schema_prompt,
    parse_dataframe_output
)
from .dependency_handler import DependencyHandler, ForeignKeyHandler
from .custom_generators import GeneratorManager
from .schema_loader import SchemaLoader

try:
    from sqlalchemy.orm import DeclarativeMeta
    from sqlalchemy import inspect
except ImportError:
    DeclarativeMeta = None


class SyntheticDataGenerator:
    """Generator for synthetic data using LLMs."""
    
    def __init__(
        self,
        model_config: Optional[Union[ModelConfig, Dict[str, Any]]] = None,
        openai_api_key: Optional[str] = None,
        anthropic_api_key: Optional[str] = None,
        gemini_api_key: Optional[str] = None,
        grok_api_key: Optional[str] = None
    ):
        """
        Initialize the synthetic data generator with the specified model configuration.
        
        Args:
            model_config: Configuration for the AI model to use, either as a ModelConfig object 
                         or a dictionary of parameters. If None, default settings will be used.
            openai_api_key: Optional API key for OpenAI. If not provided, will use OPENAI_API_KEY 
                           environment variable.
            anthropic_api_key: Optional API key for Anthropic. If not provided, will use 
                              ANTHROPIC_API_KEY environment variable.
            gemini_api_key: Optional API key for Gemini. If not provided, will use GEMINI_API_KEY
            grok_api_key: Optional API key for Grok. If not provided, will use GROK_API_KEY
        """
        # Initialize the LLM client using our new module
        self.llm_client = create_llm_client(
            model_config=model_config,
            openai_api_key=openai_api_key,
            anthropic_api_key=anthropic_api_key,
            gemini_api_key=gemini_api_key,
            grok_api_key=grok_api_key
        )
        
        # Store the model configuration for easy access
        self.model_config = self.llm_client.model_config
        
        # Initialize the generator manager
        self.generator_manager = GeneratorManager()
        
        # Initialize the foreign key handler
        self.fk_handler = ForeignKeyHandler(self.generator_manager)
        
        # Initialize the schema loader
        self.schema_loader = SchemaLoader()
        
        # For backward compatibility, provide direct access to these dictionaries
        self.type_generators = self.generator_manager.type_generators
        self.column_generators = self.generator_manager.column_generators

        # Lock used to serialise FK-generator registration when tables are
        # generated in parallel (GeneratorManager's registry is a plain dict).
        self._fk_lock = threading.Lock()

        # Shared rate-limit backoff for parallel generation.
        # When any thread hits a 429, it sets _backoff_until so ALL threads
        # pause before their next LLM call — prevents retry storms where
        # parallel threads collectively re-trigger the rate limit immediately
        # after backing off.
        self._backoff_until: float = 0.0
        self._backoff_lock = threading.Lock()

    def _sqlalchemy_models_to_schemas(
        self,
        sqlalchemy_models: Union[List[Type], Type, str],
    ):
        """
        Convert a list of SQLAlchemy models to the schema format expected by generate_for_schemas.
        
        This function takes a list of SQLAlchemy model classes and converts them to the dictionary
        format expected by generate_for_schemas. The output is a dictionary mapping schema names
        (i.e. table names) to schema definitions, which are dictionaries containing the field
        names and their metadata.
        
        Args:
            sqlalchemy_models: List of SQLAlchemy model classes
            
        Returns:
            Dictionary mapping schema names to schema definitions
        """
        schemas = {}
        for model_class in sqlalchemy_models:
            # Keyed by table name (``__tablename__``, else the class name). The model
            # class itself is passed on: generate_for_schemas loads SQLAlchemy models
            # directly, so foreign keys and column details are read the same way.
            schema_name = getattr(model_class, "__tablename__", getattr(model_class, "__name__", str(model_class)))
            schemas[schema_name] = model_class
        return schemas
    
    def generate_for_sqlalchemy_models(
        self,
        sqlalchemy_models: Union[List[Type], Type, str],
        prompts: Optional[Dict[str, str]] = None,
        sample_sizes: Optional[Dict[str, int]] = None,
        output_dir: Optional[str] = None,
        default_sample_size: int = 10,
        default_prompt: str = "Generate synthetic data",
        custom_generators: Optional[Dict[str, Dict[str, Callable]]] = None,
        output_format: str = 'csv',
        batch_size: Optional[int] = None,
        cache_dir: Optional[str] = None,
        max_workers: Optional[int] = None,
        generation_mode: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic data for multiple relational SQLAlchemy models with automatic 
        dependency resolution based on foreign key relationships.
        
        This function supports both regular SQLAlchemy models and models with template attributes
        by converting them to schema format and then using the generate_for_schemas method for data generation.
        
        This function:
        1. Converts SQLAlchemy models to schema format
        2. Calls generate_for_schemas to handle the data generation
        
        Args:
            sqlalchemy_models: A list of SQLAlchemy model classes or a single model class.
                    Results are keyed by each model's ``__tablename__``.
            prompts: Optional dictionary mapping table names to custom prompts
            sample_sizes: Optional dictionary mapping table names to sample sizes
            output_dir: Optional directory to save files (one per table)
            default_sample_size: Default number of records if not specified in sample_sizes
            default_prompt: Default prompt if not specified in prompts
            custom_generators: Optional dictionary specifying custom generators for SQLAlchemy models and columns.
                              Format: {"TableName": {"column_name": generator_function}}
            output_format: Format to use when saving files ('csv' or 'json')
            batch_size, cache_dir, max_workers, generation_mode: as in generate_for_schemas
            
        Returns:
            Dictionary mapping table names to DataFrames of generated data
        """
        # Initialize default parameters
        if prompts is None:
            prompts = {}
        if sample_sizes is None:
            sample_sizes = {}
        if custom_generators is None:
            custom_generators = {}
            
        # Handle single SQLAlchemy model case
        models_list: list[Any] = sqlalchemy_models if isinstance(sqlalchemy_models, list) else [sqlalchemy_models]
        
        # Convert SQLAlchemy models to schema format
        schemas = self._sqlalchemy_models_to_schemas(models_list)
        
        # Call generate_for_schemas with the converted schemas
        return self.generate_for_schemas(
            schemas=schemas,
            prompts=prompts,
            sample_sizes=sample_sizes,
            custom_generators=custom_generators,
            output_dir=output_dir,
            default_sample_size=default_sample_size,
            default_prompt=default_prompt,
            output_format=output_format,
            batch_size=batch_size,
            cache_dir=cache_dir,
            max_workers=max_workers,
            generation_mode=generation_mode,
        )
        
    def _process_foreign_keys(
        self, 
        schema_foreign_keys: Dict[str, Dict[str, Tuple[str, str]]],
    ):
        """
        Process foreign keys extracted from schemas into a standardized format.
        
        Args:
            schema_foreign_keys: Dictionary mapping schema names to foreign key definitions
            
        Returns:
            Dictionary of standardized foreign key definitions
        """
        extracted_foreign_keys = {}
        
        # Process the foreign keys extracted from schema files
        for schema_name, fks in schema_foreign_keys.items():
            if schema_name not in extracted_foreign_keys:
                extracted_foreign_keys[schema_name] = {}
            # Add each foreign key relationship
            for fk_column, fk_info in fks.items():
                # Handle different formats of foreign key info
                parent = parse_foreign_key(fk_info)
                if parent is None:
                    raise ValueError(
                        f"Foreign key {schema_name}.{fk_column} is written as {fk_info!r}. "
                        "Write it as [\"Table\", \"column\"], \"Table.column\", "
                        "{\"table\": \"Table\", \"column\": \"column\"} or "
                        "{\"schema\": \"Table\", \"field\": \"column\"}."
                    )
                parent_schema, parent_column = parent
                extracted_foreign_keys[schema_name][fk_column] = (parent_schema, parent_column)
                print(f"Using schema-defined foreign key: {schema_name}.{fk_column} -> {parent_schema}.{parent_column}")
                
        return extracted_foreign_keys

    def generate_for_schemas(
        self,
        schemas: Dict[str, Any],
        prompts: Optional[Dict[str, str]] = None,
        sample_sizes: Optional[Dict[str, int]] = None,
        output_dir: Optional[str] = None,
        default_sample_size: int = 10,
        default_prompt: str = "Generate synthetic data",
        custom_generators: Optional[Dict[str, Dict[str, Callable]]] = None,
        output_format: str = 'csv',
        batch_size: Optional[int] = None,
        cache_dir: Optional[str] = None,
        max_workers: Optional[int] = None,
        generation_mode: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate synthetic data for multiple related schemas with automatic 
        dependency resolution based on foreign key relationships.
        
        This function supports different schema input formats:
        - Dictionary schemas directly in the code
        - JSON schema files (.json)
        - YAML schema files (.yml, .yaml)
        
        This function:
        1. Loads schema definitions from various sources
        2. Analyzes schema dependencies using foreign keys defined in schemas
        3. Automatically determines the correct order to generate data
        4. Handles foreign key relationships between schemas
        5. Applies custom generators where registered
        
        Foreign key relationships can be defined in three ways:
        
        1. Using the '__foreign_keys__' special section in a schema:
           "__foreign_keys__": {
               "customer_id": ["Customer", "id"]
           }
        
        2. Using field-level references with type and references properties:
           "order_id": {
               "type": "foreign_key",
               "references": {
                   "schema": "Order",
                   "field": "id"
               }
           }
        
        3. Using type-based detection with naming conventions:
           "customer_id": "foreign_key"
           (The system will attempt to infer the relationship based on naming conventions)
        
        
        Args:
            schemas: Dictionary mapping schema names to either:
                    - Schema dictionaries (e.g., {'id': 'number', 'name': 'text'})
                    - File paths to JSON or YAML schema files
            prompts: Optional dictionary mapping schema names to custom prompts
            sample_sizes: Optional dictionary mapping schema names to sample sizes
            output_dir: Optional directory to save files (one per schema)
            default_sample_size: Default number of records if not specified in sample_sizes
            default_prompt: Default prompt if not specified in prompts
            custom_generators: Optional dictionary specifying custom generators for schemas and columns.
                               Custom generator functions can accept the following parameters:
                               - row: The current row being processed
                               - col_name: The name of the column being generated
                               - parent_dfs: Dictionary of previously generated dataframes (schema name as key)
                               
                               Example of a custom generator using parent dataframes:
                               
                               ```python
                               def generate_items(row, col_name, parent_dfs=None):
                                   items = []
                                   if parent_dfs and 'Product' in parent_dfs and 'Transaction' in parent_dfs:
                                       products_df = parent_dfs['Product']
                                       transactions_df = parent_dfs['Transaction']
                                       # Generate items using products and transactions data
                                       # ...
                                   return items
                               ```
                              Format: {"SchemaName": {"column_name": generator_function}}
            output_format: Format to use when saving files ('csv' or 'json')
            generation_mode: Overrides ModelConfig.generation_mode for this call
                             ('auto', 'direct' or 'codegen').
            
        Returns:
            Dictionary mapping schema names to DataFrames of generated data
        
        Example with dictionary schemas:
            schemas = {
                'Customer': {
                    'id': 'number', 
                    'name': 'text', 
                    'email': 'email'
                },
                'Order': {
                    '__foreign_keys__': {
                        'customer_id': ["Customer", "id"]
                    },
                    'id': 'number', 
                    'customer_id': 'foreign_key', 
                    'total': 'number'
                },
                'OrderItem': {
                    'id': 'number', 
                    'order_id': {
                        'type': 'foreign_key',
                        'references': {
                            'schema': 'Order',
                            'field': 'id'
                        }
                    }, 
                    'product': 'text'
                }
            }
            
            generator.generate_for_schemas(
                schemas=schemas,
                prompts={'Customer': 'Generate tech company customers'}
            )
            
        Example with file-based schemas:
            schemas = {
                'Customer': 'schemas/customer.json',
                'Order': 'schemas/order.yaml',
                'OrderItem': 'schemas/order_item.yml'
            }
            
            generator.generate_for_schemas(
                schemas=schemas
            )
        """
        # Initialize default parameters
        if prompts is None:
            prompts = {}
        if sample_sizes is None:
            sample_sizes = {}
        if custom_generators is None:
            print("No custom generators provided")
            custom_generators = {}

        # Cache lives under output_dir when given (like dbt's target/); explicit
        # cache_dir overrides that; if neither is set, caching is disabled.
        _resolved_cache_dir = (
            cache_dir
            or (os.path.join(output_dir, ".syda_cache") if output_dir else None)
        )
        cache = CodegenCache(_resolved_cache_dir) if _resolved_cache_dir else None
        run_report = RunReport(model=self.model_config.model_name)
        import time as _time
        _run_start = _time.time()

        # Load schemas from various sources
        processed_schemas = {}
        schema_metadata = {}
        schema_descriptions = {}
        template_schemas = {}
        schema_depends_on_schemas = {}
        schema_hashes: Dict[str, str] = {}
        # Dictionary to store extracted foreign keys
        schema_foreign_keys = {}

        for schema_name, schema_source in schemas.items():
            schema_hashes[schema_name] = compute_schema_hash(
                schema_source, prompts.get(schema_name, "")
            )
            llm_schema, metadata, desc, extracted_fks, template_fields, depends_on_schemas = self.schema_loader.load_schema(schema_source)
            # Store processed schema and metadata
            processed_schemas[schema_name] = llm_schema
            schema_depends_on_schemas[schema_name] = depends_on_schemas
            schema_metadata[schema_name] = metadata or {}
            schema_descriptions[schema_name] = desc or f"{schema_name} data"
            if "__template__" in template_fields:
                template_schemas[schema_name] = template_fields
            # Store extracted foreign keys if any
            if extracted_fks:
                schema_foreign_keys[schema_name] = extracted_fks
        # Extract and process foreign keys from schemas
        extracted_foreign_keys = self._process_foreign_keys(schema_foreign_keys)
        
        # Use DependencyHandler to extract all dependencies
        all_dependencies = DependencyHandler.extract_dependencies(
            schemas=schemas,
            schema_metadata=schema_metadata,
            foreign_keys=extracted_foreign_keys,
            schema_depends_on_schemas=schema_depends_on_schemas
        )
        
        # Resolve max_workers: explicit arg > ModelConfig > default 1
        _max_workers = max_workers if max_workers is not None else self.model_config.max_workers

        # Calculate the generation order based on all dependencies using DependencyHandler
        generation_order = list(schemas.keys())
        parallel_levels: Optional[List[List[str]]] = None

        dependency_graph = DependencyHandler.build_dependency_graph(
            nodes=list(schemas.keys()),
            dependencies=all_dependencies
        )
        generation_order = DependencyHandler.determine_generation_order(dependency_graph)
        parallel_levels = DependencyHandler.compute_parallel_levels(dependency_graph)

        print("\n[INFO] Generation order determined:")
        for i, schema in enumerate(generation_order):
            deps = all_dependencies.get(schema, [])
            if deps:
                print(f"  {i+1}. {schema} (depends on: {', '.join(deps)})")
            else:
                print(f"  {i+1}. {schema} (no dependencies)")
        if _max_workers > 1 and parallel_levels:
            parallelisable = sum(1 for lvl in parallel_levels if len(lvl) > 1)
            print(f"[syda] Parallel mode: {_max_workers} workers, "
                  f"{len(parallel_levels)} level(s), "
                  f"{parallelisable} level(s) with concurrent tables")
        print("")
        
        # Dictionary to hold generated data
        results = {}
        
        try:
            # Generate structured data using the extracted method
            results, streamed_schemas = self._generate_structured_data(
                generation_mode=generation_mode,
                processed_schemas=processed_schemas,
                schema_metadata=schema_metadata,
                schema_descriptions=schema_descriptions,
                generation_order=generation_order,
                extracted_foreign_keys=extracted_foreign_keys,
                prompts=prompts,
                sample_sizes=sample_sizes,
                custom_generators=custom_generators,
                default_prompt=default_prompt,
                default_sample_size=default_sample_size,
                batch_size=batch_size,
                output_dir=output_dir,
                output_format=output_format,
                template_schema_names=set(template_schemas.keys()),
                schema_hashes=schema_hashes,
                cache=cache,
                run_report=run_report,
                max_workers=_max_workers,
                parallel_levels=parallel_levels,
            )
          
            # Separate template schemas from structured schemas
            template_schemas_dfs = {}
            structured_results = {}
            #print("results: ", results)
            for schema_name, df in results.items():
                # Check if this is a template schema by looking for __template_source__ field
                if df is not None and schema_name in template_schemas:
                    template_schemas_dfs[schema_name] = (df, template_schemas[schema_name])
                else:
                    structured_results[schema_name] = df
            
            # Process template schemas if any
            template_results = {}
            print("\n===== Processing TEMPLATE SCHEMAS =====", template_schemas_dfs.keys())
            if template_schemas_dfs and output_dir:
                # Process each template schema using the TemplateProcessor
                from syda.templates import TemplateProcessor
                processor = TemplateProcessor()
                
                # Use the new method to process all template dataframes at once
                template_results = processor.process_template_dataframes(template_schemas_dfs, output_dir)
            
            # Save files if output_dir is specified (skip tables already streamed to disk)
            if output_dir:
                to_save = {k: v for k, v in structured_results.items()
                           if k not in streamed_schemas}
                if to_save:
                    save_dataframes(to_save, output_dir, format=output_format)
            
            # Verify referential integrity using ForeignKeyHandler.
            # Pass output_dir + streamed_schemas so the verifier can reload
            # parent tables that were freed from memory after being flushed to disk.
            integrity_valid = self.fk_handler.verify_referential_integrity(
                results, extracted_foreign_keys,
                output_dir=output_dir,
                streamed_schemas=streamed_schemas,
                output_format=output_format,
            )
            if not integrity_valid:
                raise ValueError(
                    "Referential integrity validation failed for generated data."
                )

            # The public method promises complete DataFrames for every schema.
            # Tables may be slimmed or freed while children are generated to keep
            # peak memory down, so restore their complete artifacts before return.
            if output_dir:
                ext = "json" if output_format == "json" else "csv"
                for schema_name in streamed_schemas:
                    artifact_path = os.path.join(
                        output_dir, f"{schema_name.lower()}.{ext}"
                    )
                    if not os.path.exists(artifact_path):
                        raise ValueError(
                            f"Generated artifact missing for schema '{schema_name}': "
                            f"{artifact_path}"
                        )
                    results[schema_name] = load_dataframe(artifact_path)
                    
        except Exception as e:
            raise e

        run_report.total_duration_s = _time.time() - _run_start
        self.last_report: RunReport = run_report

        if output_dir:
            _ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            _report_path = os.path.join(output_dir, f"run_report_{_ts}.html")
            run_report.save_html_report(_report_path)

        return results


    def _generate_one_table(
        self,
        schema_name: str,
        llm_schema: Dict,
        metadata: Dict,
        model_description: str,
        prompt: str,
        sample_size: int,
        batch_size: Optional[int],
        output_dir: Optional[str],
        ext: str,
        cache: Optional["CodegenCache"],
        schema_hash: str,
        fk_exposed: Dict[str, set],
        extracted_foreign_keys: Dict,
        results: Dict,
        custom_generators: Dict,
        is_template: bool,
        run_report: Optional["RunReport"],
        generation_mode: Optional[str] = None,
        written: Optional[set] = None,
    ) -> Tuple[str, "pd.DataFrame", "TableReport", bool]:
        """Generate data for a single table. Thread-safe for parallel execution.

        FK generator registration is protected by ``self._fk_lock`` so that
        concurrent threads don't corrupt the shared GeneratorManager registry.
        Data generation itself (the LLM calls) runs without the lock.
        """
        with self._fk_lock:
            self.fk_handler.apply_foreign_keys(schema_name, extracted_foreign_keys, results)

        _eff_mode = generation_mode or self.model_config.generation_mode
        if _eff_mode == 'auto':
            _eff_mode = 'direct' if sample_size <= self.model_config.codegen_threshold else 'codegen'

        # Tables with custom generators are not streamed: streaming skips the
        # post-processing step where those generators run.
        stream_path: Optional[str] = None
        if (output_dir and sample_size > _STREAM_THRESHOLD and _eff_mode == 'direct'
                and not custom_generators.get(schema_name)):
            stream_path = os.path.join(output_dir, f"{schema_name.lower()}.{ext}")
            os.makedirs(output_dir, exist_ok=True)
            print(f"[syda] Streaming {sample_size:,} rows → {stream_path}")

        table_report = TableReport(mode=_eff_mode, schema_hash=schema_hash)

        # Columns with a ready-made generator aren't asked of the model (unless the
        # table is streamed straight to disk, which skips post-processing).
        ready = {
            col: meta["generator"] for col, meta in metadata.items()
            if isinstance(meta, dict) and meta.get("generator")
            and col in llm_schema and col not in custom_generators.get(schema_name, {})
        }
        full_schema = llm_schema
        if ready and not stream_path and len(ready) < len(llm_schema):
            llm_schema = {col: kind for col, kind in llm_schema.items() if col not in ready}

        print(f"\nGenerating data for {schema_name} with {len(llm_schema)} columns")
        print(f"Description: {model_description}")
        print(f"Creating data for {schema_name} with schema: {llm_schema}")

        _tbl_start = time.time()
        try:
            df = self._generate_data(
                table_schema=llm_schema,
                metadata=metadata,
                table_description=model_description,
                prompt=prompt,
                sample_size=sample_size,
                batch_size=batch_size,
                schema_name=schema_name,
                stream_path=stream_path,
                fk_cols_to_keep=fk_exposed.get(schema_name),
                cache=cache,
                table_report=table_report,
                mode=_eff_mode,
            )
        except Exception as e:
            print(f"Error using AI generation for {schema_name}: {str(e)}")
            raise Exception(f"Failed to generate data for {schema_name} using LLM: {str(e)}")

        is_streamed = False
        if stream_path and os.path.exists(stream_path):
            is_streamed = True
            print(f"[syda] {schema_name}: streamed {sample_size:,} rows to {stream_path}")
        elif len(df) < sample_size:
            print(
                f"Warning: LLM generated only {len(df)} records "
                f"instead of {sample_size} for {schema_name}"
            )
        elif len(df) > sample_size:
            df = cast(pd.DataFrame, df.iloc[:sample_size])

        table_report.duration_s = time.time() - _tbl_start
        table_report.row_count = len(df)

        if ready and not is_streamed and len(df):
            from .ready_made import fill as ready_made_fill
            values = ready_made_fill(
                ready, len(df), salt=schema_name,
                constraints={col: (metadata[col].get("constraints") or {}) for col in ready},
            )
            for col, column_values in values.items():
                df[col] = column_values
            df = df[[col for col in full_schema if col in df.columns] + [c for c in df.columns if c not in full_schema]]
            print(f"[syda] {schema_name}: {', '.join(ready)} filled by ready-made generators")

        schema_custom_generators = custom_generators.get(schema_name, {})
        print(f"Applying custom generators for schema {schema_name}")
        df = self.generator_manager.apply_custom_generators(
            df, schema_name, schema_custom_generators,
            parent_dfs=_GeneratedTables(results, written or set(), output_dir, ext))

        # Resolve self-referencing foreign keys (e.g. Employee.manager_id -> Employee.id)
        for fk_col, (p_schema, p_col) in extracted_foreign_keys.get(schema_name, {}).items():
            if p_schema == schema_name and p_col in df.columns and fk_col in df.columns:
                pks = df[p_col].dropna().tolist()
                if pks:
                    col_constraints = metadata.get(fk_col, {}).get("constraints", {})
                    is_not_null = bool(
                        col_constraints.get("nullable") is False
                        or col_constraints.get("not_null")
                        or col_constraints.get("primary_key")
                    )
                    self_fk_vals = []
                    for idx in range(len(df)):
                        if idx == 0 or (idx < max(1, len(df) // 10) and random.random() < 0.4):
                            self_fk_vals.append(pks[0] if is_not_null else None)
                        else:
                            self_fk_vals.append(random.choice(pks[:idx]))
                    df[fk_col] = self_fk_vals

        if output_dir and not is_streamed and not is_template:
            file_path = os.path.join(output_dir, f"{schema_name.lower()}.{ext}")
            os.makedirs(output_dir, exist_ok=True)
            save_dataframe(df, file_path)
            is_streamed = True
            print(f"[syda] {schema_name}: {len(df):,} rows written to {file_path}")
            fk_cols = list(fk_exposed.get(schema_name, set()) & set(df.columns))
            df = cast(pd.DataFrame, df[fk_cols]) if fk_cols else pd.DataFrame(columns=list(df.columns))

        return schema_name, df, table_report, is_streamed

    def _generate_structured_data(
        self,
        processed_schemas,
        schema_metadata,
        schema_descriptions,
        generation_order,
        extracted_foreign_keys,
        prompts, sample_sizes,
        custom_generators,
        default_prompt,
        default_sample_size,
        batch_size: Optional[int] = None,
        output_dir: Optional[str] = None,
        output_format: str = 'csv',
        template_schema_names: Optional[set] = None,
        schema_hashes: Optional[Dict[str, str]] = None,
        cache: Optional["CodegenCache"] = None,
        run_report: Optional["RunReport"] = None,
        max_workers: int = 1,
        parallel_levels: Optional[List[List[str]]] = None,
        generation_mode: Optional[str] = None,
    ):
        """
        Generate structured data for each schema in the specified generation order.
        
        Args:
            processed_schemas: Dictionary of processed schemas
            schema_metadata: Dictionary of metadata for each schema
            schema_descriptions: Dictionary of descriptions for each schema
            generation_order: List of schema names in the order they should be generated
            extracted_foreign_keys: Dictionary of foreign key relationships
            prompts: Dictionary of prompts for each schema
            sample_sizes: Dictionary of sample sizes for each schema
            custom_generators: Dictionary of custom generators for each schema
            default_prompt: Default prompt to use if no schema-specific prompt is provided
            default_sample_size: Default sample size to use if no schema-specific sample size is provided
            
        Returns:
            Tuple of (results_dict, streamed_schemas_set).
            streamed_schemas_set contains names of tables already written to output_dir.
            When output_dir is set, results entries are slimmed to FK-columns only after
            being written — callers should read full data from disk.
        """
        _template_names = template_schema_names or set()
        ext = output_format if output_format in ('csv', 'json') else 'csv'

        # Pre-compute which columns each table must expose to FK children.
        fk_exposed: Dict[str, set] = {}
        for fk_defs in extracted_foreign_keys.values():
            for _child_col, (parent_schema, parent_col) in fk_defs.items():
                fk_exposed.setdefault(parent_schema, set()).add(parent_col)

        # Pre-compute the LAST generation-order index at which each parent is needed.
        # After that index is processed we can drop the parent's non-FK data from RAM.
        order_idx: Dict[str, int] = {t: i for i, t in enumerate(generation_order)}
        last_consumer: Dict[str, int] = {}  # parent -> last child index
        for child_tbl in generation_order:
            for _, (parent, _) in extracted_foreign_keys.get(child_tbl, {}).items():
                ci = order_idx[child_tbl]
                if ci > last_consumer.get(parent, -1):
                    last_consumer[parent] = ci

        results: Dict[str, Any] = {}
        streamed_schemas: set = set()

        # ── Determine execution levels ────────────────────────────────────────
        # Each level is a list of tables that have no FK dependency on each
        # other and can therefore be generated concurrently.
        levels: List[List[str]]
        if parallel_levels:
            levels = parallel_levels
        else:
            levels = [[t] for t in generation_order]

        # Pre-compute: for each parent, which level index is its last consumer?
        # (Used to free RAM after that level finishes.)
        level_of: Dict[str, int] = {
            t: lvl_idx for lvl_idx, lvl in enumerate(levels) for t in lvl
        }
        parent_last_level: Dict[str, int] = {}
        for child_tbl in generation_order:
            for _, (parent, _) in extracted_foreign_keys.get(child_tbl, {}).items():
                child_lvl = level_of.get(child_tbl, 0)
                if child_lvl > parent_last_level.get(parent, -1):
                    parent_last_level[parent] = child_lvl

        def _submit(schema_name: str) -> Tuple[str, "pd.DataFrame", "TableReport", bool]:
            return self._generate_one_table(
                schema_name=schema_name,
                llm_schema=processed_schemas[schema_name],
                metadata=schema_metadata[schema_name],
                model_description=schema_descriptions[schema_name],
                prompt=prompts.get(schema_name, default_prompt),
                sample_size=sample_sizes.get(schema_name, default_sample_size),
                batch_size=batch_size,
                output_dir=output_dir,
                ext=ext,
                cache=cache,
                schema_hash=(schema_hashes or {}).get(schema_name, ""),
                fk_exposed=fk_exposed,
                extracted_foreign_keys=extracted_foreign_keys,
                results=results,
                custom_generators=custom_generators,
                is_template=schema_name in _template_names,
                run_report=run_report,
                generation_mode=generation_mode,
                written=streamed_schemas,
            )

        for lvl_idx, level_tables in enumerate(levels):
            n_concurrent = min(len(level_tables), max_workers)
            if n_concurrent > 1:
                print(f"\n[syda] Level {lvl_idx + 1}/{len(levels)}: "
                      f"generating {', '.join(level_tables)} in parallel "
                      f"({n_concurrent} workers)")

            if n_concurrent > 1:
                with ThreadPoolExecutor(max_workers=n_concurrent) as pool:
                    futures = {pool.submit(_submit, t): t for t in level_tables}
                    # Drain ALL futures before raising so that successful tables
                    # in the same level are not silently discarded on a partial
                    # failure (e.g. one table hits a rate-limit and fails while
                    # the others succeed).
                    level_errors: List[Tuple[str, Exception]] = []
                    for fut in as_completed(futures):
                        tname = futures[fut]
                        try:
                            sname, df, table_report, is_streamed = fut.result()
                            results[sname] = df
                            if is_streamed:
                                streamed_schemas.add(sname)
                            if run_report is not None:
                                run_report.tables[sname] = table_report
                        except Exception as exc:
                            level_errors.append((tname, exc))
                    if level_errors:
                        names = ", ".join(t for t, _ in level_errors)
                        raise RuntimeError(
                            f"Failed to generate table(s) [{names}]: {level_errors[0][1]}"
                        ) from level_errors[0][1]
            else:
                for schema_name in level_tables:
                    sname, df, table_report, is_streamed = _submit(schema_name)
                    results[sname] = df
                    if is_streamed:
                        streamed_schemas.add(sname)
                    if run_report is not None:
                        run_report.tables[sname] = table_report

            # ── Free parent tables whose last FK child just finished ───────────
            for parent, last_lvl in parent_last_level.items():
                if last_lvl == lvl_idx and parent in results:
                    if output_dir and parent in streamed_schemas:
                        del results[parent]
                        print(f"[syda] Freed '{parent}' from memory (all FK children generated)")
                    # In-memory callers expect full DataFrames in the public result.
                    # Keep the parent intact when there is no persisted artifact to
                    # restore it from.

        return results, streamed_schemas
        
    def _build_prompt(self, table_schema, metadata, table_description, primary_key_fields, prompt, sample_size):
        """
        Build a structured prompt for the LLM to generate data.
        
        Args:
            table_schema: Dictionary mapping field names to types
            metadata: Dictionary with field metadata including descriptions and constraints
            table_description: Optional description of the table
            primary_key_fields: List of primary key field names
            prompt: Base prompt text
            sample_size: Number of records to generate
            
        Returns:
            Formatted prompt for the LLM
        """
        # Create a list to hold field descriptions
        field_descriptions = []
        
        # Add each field with its type and constraints
        for field_name, field_type in table_schema.items():
            # Start with the basic field info
            field_desc = f"- {field_name}: {field_type}"
            
            # Add constraints and descriptions from metadata if available
            if field_name in metadata:
                field_meta = metadata[field_name]
                
                # Add description if available
                if 'description' in field_meta and field_meta['description']:
                    field_desc += f" ({field_meta['description']})"
                    
                # Add constraints if available
                if 'constraints' in field_meta:
                    constraints = field_meta['constraints']
                    constraint_parts = []
                    
                    # Add primary key constraint
                    if 'primary_key' in constraints and constraints['primary_key']:
                        constraint_parts.append("primary_key: True")
                        
                    # Add unique constraint
                    if 'unique' in constraints and constraints['unique']:
                        constraint_parts.append("unique: True")
                        
                    # Add length constraints - these are important for text fields
                    if 'length' in constraints:
                        constraint_parts.append(f"length: {constraints['length']}")
                    if 'max_length' in constraints:
                        constraint_parts.append(f"max_length: {constraints['max_length']}")
                    if 'min_length' in constraints:
                        constraint_parts.append(f"min_length: {constraints['min_length']}")
                    
                    # Add not_null constraint
                    if 'not_null' in constraints and constraints['not_null']:
                        constraint_parts.append("not_null: True")
                    
                    # Add foreign key constraint
                    if 'foreign_key_to' in constraints:
                        constraint_parts.append(f"foreign_key_to: {constraints['foreign_key_to']}")
                    
                    # Add any other constraints
                    for k, v in constraints.items():
                        if k not in ['primary_key', 'unique', 'length', 'max_length', 'min_length', 'not_null', 'foreign_key_to']:
                            constraint_parts.append(f"{k}: {v}")
                    
                    # Add constraints to field description
                    if constraint_parts:
                        constraint_str = ", ".join(constraint_parts)
                        field_desc += f" [{constraint_str}]"
            
            field_descriptions.append(field_desc)
        
        # Start with the basic instruction
        full_prompt = f"Generate {sample_size} records JSON objects with these fields:\n"
        full_prompt += "\n".join(field_descriptions)
        
        # Add the description
        if prompt and prompt != "Generate synthetic data":
            full_prompt += f"\nDescription: {prompt}"
        
        # Include table description if available
        if table_description:
            full_prompt += f"\nTable Description: {table_description}"
            
        print(f"Full Prompt: {full_prompt}")
        
        return full_prompt
            
    def _generate_data_with_llm(self, llm_schema, full_prompt, sample_size):
        """
        Generate data using the LLM based on the schema and prompt.

        Args:
            llm_schema: Dictionary mapping field names to types
            full_prompt: Complete prompt to send to the LLM
            sample_size: Number of records to generate

        Returns:
            DataFrame of generated data

        Raises:
            ValueError: If LLM data generation fails
        """
        def get_python_type(field_type):
            if isinstance(field_type, str):
                type_map = {
                    'integer': int, 'int': int, 'float': float, 'number': float,
                    'boolean': bool, 'bool': bool, 'array': list, 'object': dict,
                }
                return type_map.get(field_type.lower(), str)
            elif isinstance(field_type, dict) and 'type' in field_type:
                return get_python_type(field_type['type'])
            return str

        model_fields = {}
        for name, field_info in llm_schema.items():
            if isinstance(field_info, dict) and 'type' in field_info:
                model_fields[name] = (get_python_type(field_info['type']), Field(description=name))
            elif isinstance(field_info, str):
                model_fields[name] = (get_python_type(field_info), Field(description=name))
            else:
                model_fields[name] = (str, Field(description=name))

        DynamicModel = create_model("DynamicModel", **model_fields)
        GeneratedRows = _rows_output(DynamicModel)

        try:
            print(f"Generating data using {self.model_config.provider}/{self.model_config.model_name}...")

            model_settings = self.llm_client.get_model_settings()
            self._wait_for_global_backoff()
            result = self._run_rows_agent(GeneratedRows, len(model_fields), full_prompt, model_settings)
            ai_objs = result.output.response

            if not ai_objs:
                raise ValueError(
                    f"No objects returned from LLM. "
                    f"Provider: {self.model_config.provider}/{self.model_config.model_name}. "
                    f"Check token limits and API connectivity. Sample size: {sample_size}."
                )

            usage = result.usage
            in_tok = (getattr(usage, 'input_tokens', None) or 0) if usage else 0
            out_tok = (getattr(usage, 'output_tokens', None) or 0) if usage else 0

            records = [
                obj.model_dump() if hasattr(obj, "model_dump") else obj
                for obj in cast(List[Any], ai_objs)
            ]
            if not records:
                raise ValueError("No records extracted from LLM response")

            print(f"[OK] Successfully generated {len(records)} records")
            df = pd.DataFrame(records)

            for col in llm_schema.keys():
                if col not in df.columns:
                    raise ValueError(f"Missing column '{col}' in generated data.")

            if df.empty:
                raise ValueError("Empty DataFrame returned from data generation")
            return df, in_tok, out_tok

        except Exception as e:
            # Let rate-limit, server, and timeout errors propagate as-is so
            # _call_with_retry can back off and retry them.
            status = getattr(e, 'status_code', None)
            if status in (429, 500, 502, 503, 529):
                raise
            if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                raise
            raise ValueError(f"Error generating data: {str(e)}")

    _ROWS_SYSTEM_PROMPT = (
        "You are a synthetic data generator. Generate realistic, diverse synthetic data "
        "that matches the schema exactly. Return exactly the requested number of records."
    )

    def _run_rows_agent(self, output_model, field_count: int, prompt: str, model_settings):
        """Ask the model for a batch of rows, without strict output when the table is too wide for it.

        Newer Claude models get a strict output format, which Anthropic compiles into a grammar;
        for a table with many columns that grammar is over its limit and the request is refused
        with a 400. Such a table is then asked for with the ordinary (validated) tool output, and
        so is any table at least as wide after that.
        """
        too_wide = getattr(self, "_strict_rows_too_wide_at", None)
        if too_wide is None or field_count < too_wide:
            try:
                agent = self.llm_client.create_agent(output_type=output_model, system_prompt=self._ROWS_SYSTEM_PROMPT)
                return agent.run_sync(prompt, model_settings=model_settings)
            except Exception as error:
                if not _schema_too_complex(error):
                    raise
                self._strict_rows_too_wide_at = min(field_count, too_wide or field_count)
                print(f"[syda] {field_count} columns are too many for the model's strict output; asking without it")
        agent = self.llm_client.create_agent(
            output_type=ToolOutput(output_model, strict=False), system_prompt=self._ROWS_SYSTEM_PROMPT
        )
        return agent.run_sync(prompt, model_settings=model_settings)

    def _set_global_backoff(self) -> float:
        """Record a rate-limit backoff deadline visible to all parallel threads.

        Returns the sleep duration so the caller can log it.
        """
        delay = 60.0 + random.uniform(0, 10)
        until = time.time() + delay
        with self._backoff_lock:
            if until > self._backoff_until:
                self._backoff_until = until
        return delay

    def _wait_for_global_backoff(self) -> None:
        """Block until any active rate-limit backoff period has expired.

        Called by every thread before issuing an LLM API request so that a
        429 received by one thread automatically slows down all others.
        The read is done under _backoff_lock to avoid a TOCTOU race where a
        thread reads _backoff_until=0, another thread sets it to now+65, and
        the first thread fires its LLM call before honouring the new deadline.
        """
        # Poll in 5-second slices so that if another thread extends _backoff_until
        # while this thread is sleeping (e.g. a second 429 arrives mid-backoff),
        # we pick up the new deadline instead of firing too early.
        with self._backoff_lock:
            remaining = self._backoff_until - time.time()
        if remaining <= 0:
            return
        print(f"[syda] Waiting {remaining:.0f}s (global rate-limit backoff)...")
        while remaining > 0:
            time.sleep(min(remaining, 5.0))
            with self._backoff_lock:
                remaining = self._backoff_until - time.time()

    def _call_with_retry(self, fn, max_retries: int, base_delay: float = 1.0):
        """Call fn with exponential-backoff retry on transient errors.

        Respects the shared global backoff signal — if any parallel thread has
        set a rate-limit pause, all threads wait before issuing the next call.
        """
        last_exc = None
        for attempt in range(max_retries + 1):
            self._wait_for_global_backoff()
            try:
                return fn()
            except Exception as exc:
                name = type(exc).__name__
                status = getattr(exc, 'status_code', None)
                # Non-retryable: auth errors, validation errors, explicit ValueError/TypeError
                if status in (401, 422) or 'Auth' in name or isinstance(exc, (ValueError, TypeError)):
                    raise
                last_exc = exc
                if attempt < max_retries:
                    if status == 429:
                        # Broadcast pause to all threads via shared signal.
                        delay = self._set_global_backoff()
                        print(
                            f"[syda] Rate limit hit, pausing all threads for {delay:.0f}s "
                            f"(attempt {attempt + 1}/{max_retries})..."
                        )
                        time.sleep(delay)
                    else:
                        delay = base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                        print(
                            f"[syda] Chunk failed ({name}), retrying in {delay:.1f}s "
                            f"(attempt {attempt + 1}/{max_retries})..."
                        )
                        time.sleep(delay)
        raise RuntimeError(f"Chunk failed after {max_retries} retries: {last_exc}") from last_exc

    def _resolve_batch_size(self, sample_size: int, batch_size: Optional[int] = None) -> int:
        """Auto-select batch size when not explicitly specified."""
        explicit = batch_size if batch_size is not None else self.model_config.batch_size
        if explicit is not None:
            return explicit
        if sample_size <= 50:
            return sample_size
        if sample_size <= 200:
            return 50
        if sample_size <= 1000:
            return 100
        return 200

    def _codegen_prompt(
        self, table_schema: Dict, metadata: Dict, table_description: Optional[str], schema_name: str,
        user_prompt: str = "", skip: Optional[set] = None,
        row_fields: Optional[Dict[str, List[Any]]] = None,
    ) -> str:
        """The code-gen analysis prompt for the columns of ``table_schema`` not in ``skip``.

        ``row_fields`` maps fields each row already holds to a few example values;
        generator functions may read them (``row["field"]``) to stay consistent.
        """
        skip = skip or set()
        col_descriptions = []
        for col_name, col_type in table_schema.items():
            if col_name in skip:
                continue
            col_type_str = col_type if isinstance(col_type, str) else col_type.get('type', 'text')
            parts = [f"- {col_name} ({col_type_str})"]
            if col_name in metadata:
                col_meta = metadata[col_name]
                if col_meta.get('description'):
                    parts.append(f"  description: {col_meta['description']}")
                for k in ('max_length', 'length', 'min_length', 'min', 'max',
                          'primary_key', 'unique', 'format', 'enum'):
                    v = col_meta.get('constraints', {}).get(k)
                    if v is not None:
                        parts.append(f"  {k}: {v}")
            col_descriptions.append("\n".join(parts))

        user_prompt_section = (
            f"\nUser description / constraints for this table:\n{user_prompt}\n"
            if user_prompt else ""
        )
        row_fields_section = ""
        if row_fields:
            lines = [
                f"  - {name}: e.g. {', '.join(repr(v) for v in examples[:3])}"
                for name, examples in row_fields.items()
            ]
            row_fields_section = (
                "\nEach row already holds these fields. Read them as row[\"field\"] or "
                "row.get(\"field\"); don't use getattr or hasattr, which the sandbox refuses. "
                "Make every generated value consistent with them: for example a "
                "denied claim gets a denial reason, amounts fit the row's plan, "
                "dates follow the row's dates.\n" + "\n".join(lines) + "\n"
            )
        return f"""Analyze this database schema and classify each column for synthetic data generation.

Table: {table_description or schema_name}
Columns:
{chr(10).join(col_descriptions)}
{user_prompt_section}{row_fields_section}
Classify each column as:
- "simple": can be generated with a Python function (IDs, dates, enums, emails, phones, codes, numbers, booleans)
- "semantic": requires LLM to be meaningful (clinical notes, diagnoses, narratives, free-text descriptions, summaries, doctor observations — any column where random text is gibberish)

For each "simple" column write a Python generator function:
  def generate_<col_name>(row, col_name):
      # may use: random, string, datetime, timedelta, uuid, math
      return <value>

Enforce all constraints in the function:
  - primary_key: use row.name + 1 (sequential integer)
  - unique: use uuid4() hex prefix
  - max_length / length: truncate or pad strings accordingly
  - min / max: clamp numeric values
  - enum: pick randomly from the list
  - format hints: emails must contain '@', dates as ISO 8601 strings
  - user description: if the user description above mentions a range (e.g. "quantity 1–5",
    "discount 0–20%", "price $5–$500"), treat those as min/max and enforce them in the function

Functions run one column at a time, in the order the columns are listed, each over every row. So a
function can read the columns listed before it, row.get("<column>") (empty for "semantic" ones).
Columns that describe the same thing must agree, never be picked independently:
  - place: pick a real city, then look up its state, postal code and area code from it (or the
    other way round, whichever is listed first) in a dict inside the function
  - dates and times: work out later ones from earlier ones and from the dates the row already holds
  - amounts: totals, shares and balances follow from the amounts they are made of
  - codes, types, names and statuses must fit each other

Return valid JSON exactly:
{{
  "functions": [{{"column": "col_name", "code": "def generate_col_name(row, col_name):\\n    import random\\n    return ..."}}],
  "semantic": ["col_name1", "col_name2"]
}}

Every column must appear exactly once: in "functions" (simple) or in "semantic"."""

    def _request_codegen(self, prompt: str) -> Tuple["_SchemaAnalysis", int, int]:
        """Ask the model for generator functions; returns (analysis, input tokens, output tokens)."""
        try:
            from pydantic_ai import ModelRetry
        except ImportError:
            ModelRetry = None

        agent = self.llm_client.create_agent(
            output_type=_SchemaAnalysis,
            system_prompt=(
                "You are a code generation assistant that writes Python generator functions "
                "for synthetic database column values."
            ),
            retries=3,
        )

        if ModelRetry is not None:
            @cast(Any, agent).output_validator
            def _validate_code(output: _SchemaAnalysis) -> _SchemaAnalysis:
                for col_name, code in output.simple.items():
                    try:
                        compile(code, '<string>', 'exec')
                    except SyntaxError as e:
                        raise ModelRetry(
                            f"Syntax error in generator for '{col_name}': {e}. Fix the Python code."
                        )
                return output

        self._wait_for_global_backoff()
        result = agent.run_sync(prompt, model_settings=self.llm_client.get_model_settings())
        in_tok = out_tok = 0
        try:
            usage = result.usage
            in_tok = (getattr(usage, 'input_tokens', None) or 0) if usage else 0
            out_tok = (getattr(usage, 'output_tokens', None) or 0) if usage else 0
        except Exception:
            pass
        return cast(_SchemaAnalysis, result.output), in_tok, out_tok

    @staticmethod
    def _compile_generators(simple_source: Dict[str, str], sandboxed: bool) -> Tuple[Dict[str, Any], List[str]]:
        """Callables for each generator's source, and the columns whose code was unusable."""
        fns: Dict[str, Any] = {}
        failed: List[str] = []
        for col_name, code in simple_source.items():
            if sandboxed:
                try:
                    fns[col_name] = SandboxedColumnGenerator(col_name, code)
                except UnsafeGeneratorError as e:
                    print(f"[syda] Warning: generator for '{col_name}' rejected by the sandbox ({e}), falling back to LLM")
                    failed.append(col_name)
                continue
            ns: Dict[str, Any] = {}
            try:
                exec(code, ns)  # noqa: S102
                fn = ns.get(f"generate_{col_name}") or next(
                    (v for v in ns.values() if callable(v)), None
                )
                if fn:
                    fns[col_name] = _mark_codegen(fn)
                else:
                    failed.append(col_name)
            except Exception as e:
                print(f"[syda] Warning: generator for '{col_name}' failed at runtime ({e}), falling back to LLM")
                failed.append(col_name)
        return fns, failed

    def _analyze_and_generate_code(
        self, table_schema: Dict, metadata: Dict, table_description: Optional[str], schema_name: str,
        user_prompt: str = "",
        cache: Optional["CodegenCache"] = None,
        table_report: Optional["TableReport"] = None,
    ) -> List[str]:
        """
        LLM analysis call for code-gen mode: classifies columns as simple or semantic,
        generates Python functions for simple columns, returns list of semantic column names.
        """
        # Code-gen functions are registered under "<table>__<column>", so one table's
        # functions never fill another table's column of the same name. Drop this
        # table's functions from an earlier run first; they are made again below.
        registry = self.generator_manager.column_generators
        prefix = f"{schema_name}__"
        for key in [k for k, fn in registry.items() if k.startswith(prefix) and getattr(fn, "_syda_codegen", False)]:
            registry.pop(key, None)

        # Columns that already have generators (FK samplers registered by
        # apply_foreign_keys as "<table>__<column>", or a user's generator registered
        # by bare column name) are left out of code-gen, so their values are kept.
        pre_registered = {
            col for col in table_schema
            if f"{prefix}{col}" in registry or col in registry
        }

        # Columns explicitly marked force_llm: true in schema are always semantic —
        # skip them in the code-gen analysis prompt and add directly to semantic_cols.
        forced_semantic = {
            col for col, meta in metadata.items()
            if meta.get("force_llm") and col not in pre_registered
        }

        analysis_prompt = self._codegen_prompt(
            table_schema, metadata, table_description, schema_name,
            user_prompt=user_prompt, skip=pre_registered | forced_semantic,
        )

        # ── Cache lookup ─────────────────────────────────────────────────────
        schema_hash = table_report.schema_hash if table_report else ""
        sandboxed = sandbox_enabled(getattr(self.model_config, "codegen_sandbox", False))
        cached = cache.load(schema_hash, execute=not sandboxed) if (cache and schema_hash) else None

        in_tok = out_tok = 0

        if cached:
            print(f"[syda] Code-gen cache HIT for '{schema_name}' (hash {schema_hash})")
            # simple holds callables; derive semantic = columns with no generator
            simple_fns: Dict[str, Any] = {
                k: v for k, v in cached.get("simple", {}).items()
                if k not in forced_semantic and k not in pre_registered
            }
            simple_source: Dict[str, str] = {
                k: v for k, v in cached.get("simple_source", {}).items()
                if k not in forced_semantic and k not in pre_registered
            }
            if sandboxed:
                # The cache file may hold helpers and imports the functions rely
                # on, so the sandbox gets the whole file and picks the function.
                simple_fns = {}
                for col in simple_source:
                    try:
                        simple_fns[col] = SandboxedColumnGenerator(col, cached["module_source"], f"generate_{col}")
                    except UnsafeGeneratorError as e:
                        print(f"[syda] Warning: cached generator for '{col}' rejected by the sandbox ({e})")
            semantic_cols: List[str] = [
                col for col in table_schema
                if col not in pre_registered and col not in simple_fns
            ]
            from_cache = True
        else:
            try:
                analysis, in_tok, out_tok = self._request_codegen(analysis_prompt)
            except Exception as e:
                print(
                    f"[syda] Warning: code-gen analysis failed for '{schema_name}' ({e}). "
                    "Falling back: all columns treated as semantic."
                )
                return list(table_schema.keys())

            # analysis.simple contains source strings from the LLM; strip force_llm cols
            simple_source = {k: v for k, v in analysis.simple.items() if k not in forced_semantic}
            semantic_cols = [c for c in analysis.semantic if c not in forced_semantic]
            # Add forced columns at the front so they're clearly visible in logs
            semantic_cols = sorted(forced_semantic) + semantic_cols
            from_cache = False

            # Source strings to callables (sandboxed or in-process)
            simple_fns, failed = self._compile_generators(simple_source, sandboxed)
            semantic_cols.extend(failed)

            if cache and schema_hash:
                cache.save(
                    schema_hash, simple_source, semantic_cols,
                    model=self.model_config.model_name,
                    hint_table_name=schema_name,
                )
                print(f"[syda] Code-gen artifact saved → {schema_name}_{schema_hash}.py")

        # ── Register simple column generators ────────────────────────────────
        from .run_report import _estimate_cost
        n_simple = max(len(simple_fns), 1)
        for col_name, fn in simple_fns.items():
            try:
                self.generator_manager.register_generator('_codegen', fn, column_name=f"{prefix}{col_name}")
                if table_report is not None:
                    col_in = 0 if from_cache else (in_tok // n_simple)
                    col_out = 0 if from_cache else (out_tok // n_simple)
                    table_report.columns[col_name] = ColumnReport(
                        strategy="codegen_simple",
                        from_cache=from_cache,
                        generated_function=simple_source.get(col_name, ""),
                        llm_calls=0 if from_cache else 1,
                        input_tokens=col_in,
                        output_tokens=col_out,
                        cost_usd=_estimate_cost(self.model_config.model_name, col_in, col_out),
                    )
            except Exception as e:
                print(f"[syda] Warning: could not register generator for '{col_name}': {e}")

        # Mark FK columns in report
        if table_report is not None:
            for col_name in pre_registered:
                if col_name in table_schema:
                    table_report.columns[col_name] = ColumnReport(strategy="fk_sampler")

        if forced_semantic:
            print(f"[syda] force_llm columns (always semantic): {sorted(forced_semantic)}")
        print(
            f"[syda] Code-gen analysis: {len(simple_fns)} simple columns, "
            f"{len(semantic_cols)} semantic columns"
            + (" [from cache]" if from_cache else "")
        )
        return semantic_cols

    def _generate_semantic_column(
        self,
        col_name: str,
        col_schema: Any,
        table_description: Optional[str],
        sample_size: int,
        table_report: Optional["TableReport"] = None,
    ) -> List[str]:
        """Generate values for a semantic column using chunked LLM calls."""
        col_type = col_schema if isinstance(col_schema, str) else col_schema.get('type', 'text')
        col_desc = ""
        if isinstance(col_schema, dict):
            col_desc = col_schema.get('description', '')

        constraints = []
        if isinstance(col_schema, dict):
            c = col_schema.get('constraints', {})
            if c.get('max_length'):
                constraints.append(f"Maximum {c['max_length']} characters per value.")
            if c.get('length'):
                constraints.append(f"Exactly {c['length']} characters per value.")

        # Rich text columns (descriptions, narratives) use a small chunk size to stay
        # within output token limits; short columns (codes, names) can use larger chunks.
        desc_lower = col_desc.lower()
        is_rich = any(w in desc_lower for w in ('sentence', 'paragraph', 'narrative', 'detail', 'notes', 'description', 'summary'))
        chunk_size = 25 if is_rich else 50

        agent = self.llm_client.create_agent(
            output_type=List[str],
            system_prompt="You are a synthetic data generator. Generate realistic, diverse values.",
        )
        model_settings = self.llm_client.get_model_settings()

        total_in_tok = total_out_tok = 0
        llm_calls = 0
        all_values: List[str] = []

        n_chunks = math.ceil(sample_size / chunk_size)
        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, sample_size)
            sz = end - start

            prompt = (
                f"Generate {sz} realistic and diverse values for column '{col_name}'.\n"
                f"Table context: {table_description or 'data table'}\n"
                f"Column type: {col_type}\n"
                + (f"Column description: {col_desc}\n" if col_desc else "")
                + (f"Constraints: {' '.join(constraints)}\n" if constraints else "")
                + f"Return a JSON array of exactly {sz} strings."
            )

            self._wait_for_global_backoff()
            result = agent.run_sync(prompt, model_settings=model_settings)
            all_values.extend(result.output)
            llm_calls += 1

            try:
                usage = result.usage
                total_in_tok += (getattr(usage, 'input_tokens', None) or 0) if usage else 0
                total_out_tok += (getattr(usage, 'output_tokens', None) or 0) if usage else 0
            except Exception:
                pass

        if table_report is not None:
            from .run_report import _estimate_cost
            table_report.columns[col_name] = ColumnReport(
                strategy="codegen_semantic",
                llm_calls=llm_calls,
                input_tokens=total_in_tok,
                output_tokens=total_out_tok,
                cost_usd=_estimate_cost(self.model_config.model_name, total_in_tok, total_out_tok),
            )

        return all_values

    def generate_columns_with_code(
        self,
        table_name: str,
        schema: Dict[str, Any],
        rows: pd.DataFrame,
        prompt: str = "",
    ) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
        """Fill the columns of ``schema`` for ``rows`` with model-written Python functions.

        ``rows`` already holds context fields the functions may read
        (``row["field"]``), such as the values the scenario engine has set for
        each row. One model call writes the functions; they then run over every
        row, in the sandbox when ``codegen_sandbox`` (or SYDA_CODEGEN_SANDBOX) is on.

        Returns ``(frame, left_for_model, sources)``: ``frame`` is ``rows`` with the
        columns filled by code; ``left_for_model`` lists the columns that still need
        the model row by row (free text, ``force_llm`` columns, or code that failed);
        ``sources`` maps each filled column to its function's code.
        """
        table_schema, metadata, description, *_ = self.schema_loader.load_schema(dict(schema))
        forced = {col for col, meta in metadata.items() if meta.get("force_llm")}

        row_fields: Dict[str, List[Any]] = {}
        for column in rows.columns:
            if column in table_schema:
                continue
            examples: List[Any] = []
            for value in rows[column].tolist():
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    continue
                shown = value if not isinstance(value, str) else value[:60]
                if shown not in examples:
                    examples.append(shown)
                if len(examples) == 3:
                    break
            if examples:
                row_fields[str(column)] = examples

        sandboxed = sandbox_enabled(getattr(self.model_config, "codegen_sandbox", False))
        frame = rows.copy().reset_index(drop=True).astype(object)
        for column in table_schema:
            if column not in frame.columns:
                frame[column] = None

        # A wide table's functions don't fit in one answer, so ask for a part of the columns at a
        # time. Later functions may read the columns made before them.
        wanted = [col for col in table_schema if col not in forced]
        parts = [wanted[i: i + _CODEGEN_COLUMNS] for i in range(0, len(wanted), _CODEGEN_COLUMNS)]
        sources: Dict[str, str] = {}
        order: List[str] = []
        failed: List[str] = []
        problem: Optional[Exception] = None
        for part in parts:
            request = self._codegen_prompt(
                {col: table_schema[col] for col in part}, metadata, description, table_name,
                user_prompt=prompt, row_fields=row_fields,
            )
            analysis = None
            for _ in range(2):
                try:
                    analysis, _, _ = self._request_codegen(request)
                    break
                except Exception as error:
                    problem = error
                    print(f"[syda] Code-gen request for {len(part)} columns of '{table_name}' failed ({error})")
            if analysis is None:
                continue
            written = {col: code for col, code in analysis.simple.items() if col in part}
            fns, unusable = self._compile_generators(written, sandboxed)
            failed.extend(unusable)
            sources.update(written)
            runnable = [col for col in part if col in fns]
            order.extend(runnable)
            if sandboxed:
                result = run_sandboxed_generators(frame, [fns[col] for col in runnable])
                for col in runnable:
                    if col in result.values:
                        frame[col] = result.values[col]
                    else:
                        print(f"[syda] Warning: generator for '{col}' failed in the sandbox: {result.errors.get(col)}")
                        failed.append(col)
            else:
                for col in runnable:
                    try:
                        frame[col] = frame.apply(lambda row, g=fns[col], c=col: g(row, c), axis=1)
                    except Exception as e:
                        print(f"[syda] Warning: generator for '{col}' failed: {e}")
                        failed.append(col)
            for col in runnable:
                if col not in failed:
                    shown = [v[:60] if isinstance(v, str) else v for v in frame[col].head(50).tolist() if v is not None]
                    row_fields[col] = list(dict.fromkeys(map(_plain, shown)))[:3]
        if problem is not None and not sources:
            raise problem

        filled = [col for col in order if col not in failed]
        if filled:
            frame = self._apply_constraints(
                frame,
                {col: table_schema[col] for col in filled},
                {col: metadata[col] for col in filled if col in metadata},
            )
        left = [col for col in table_schema if col not in filled]
        print(
            f"[syda] Code-gen for '{table_name}': {len(filled)} columns by code, "
            f"{len(left)} left for the model, {len(frame):,} rows"
        )
        return frame, left, {col: sources[col] for col in filled}

    def _run_local_generation(self, table_schema: Dict, sample_size: int, schema_name: str = "table") -> pd.DataFrame:
        """Fill a DataFrame using registered column generators (code-gen mode simple columns).

        A column uses this table's generator ("<table>__<column>") when there is one,
        else a user's generator registered by bare column name.
        """
        df = pd.DataFrame(index=range(sample_size))
        for col_name in table_schema:
            df[col_name] = None

        registry = self.generator_manager.column_generators
        generators = {}
        for col in table_schema:
            gen = registry.get(f"{schema_name}__{col}", registry.get(col))
            if gen is not None:
                generators[col] = gen
        columns = list(table_schema.keys())
        i = 0
        while i < len(columns):
            col_name = columns[i]
            gen = generators.get(col_name)
            if isinstance(gen, SandboxedColumnGenerator):
                # Run consecutive sandboxed columns in one child process; each
                # still sees the columns filled before it, as in-process.
                batch = []
                while i < len(columns) and isinstance(generators.get(columns[i]), SandboxedColumnGenerator):
                    batch.append(generators[columns[i]])
                    i += 1
                result = run_sandboxed_generators(df, batch)
                for g in batch:
                    if g.column in result.values:
                        df[g.column] = result.values[g.column]
                    else:
                        print(f"[syda] Warning: generator for '{g.column}' failed in the sandbox: {result.errors.get(g.column)}")
                continue
            if gen is not None:
                try:
                    df[col_name] = df.apply(lambda row, g=gen, c=col_name: g(row, c), axis=1)
                except Exception as e:
                    print(f"[syda] Warning: generator for '{col_name}' failed: {e}")
            i += 1
        return df

    def _enforce_uniqueness(
        self, df: pd.DataFrame, table_schema: Dict, metadata: Dict, chunk_offset: int = 0,
        seen: Optional[Dict[str, set]] = None,
    ) -> pd.DataFrame:
        """Ensure PKs are sequential and unique columns have no duplicates.

        Only the repeated values change; the first copy of each value is kept.
        ``seen`` carries each unique column's values from earlier batches of the
        same table, so a value from an earlier batch also counts as a repeat.
        New values stay within the column's max_length (and min/max for numbers).
        Run this after _apply_constraints, so cutting values short can't bring
        duplicates back.
        """
        for col_name, col_meta in metadata.items():
            if col_name not in df.columns:
                continue
            constraints = col_meta.get('constraints', {})
            is_pk = bool(constraints.get('primary_key'))
            is_unique = bool(constraints.get('unique'))
            if not (is_pk or is_unique):
                continue

            col_type = table_schema.get(col_name, 'text')
            if isinstance(col_type, dict):
                col_type = col_type.get('type', 'text')
            numeric = col_type in ('integer', 'int', 'number', 'float')

            if numeric and is_pk:
                df[col_name] = range(chunk_offset + 1, chunk_offset + len(df) + 1)
                continue
            earlier = seen.setdefault(col_name, set()) if seen is not None else set()
            if numeric:
                as_key = pd.to_numeric(df[col_name], errors='coerce')
            else:
                as_key = df[col_name].map(lambda v: None if v is None or pd.isna(v) else str(v))
            repeated = df[col_name].duplicated(keep='first') | (as_key.notna() & as_key.isin(earlier))
            if not repeated.any():
                earlier.update(as_key.dropna().tolist())
                continue
            loc = df.columns.get_loc(col_name)
            if numeric:
                values = as_key
                taken = set(values.dropna().tolist()) | earlier
                if earlier:
                    values = pd.concat([values, pd.Series(sorted(earlier), dtype=float)], ignore_index=True)
                low = constraints.get('min')
                high = constraints.get('max')
                start = int(values.max()) + 1 if values.notna().any() else 1
                if low is not None:
                    start = max(start, int(math.ceil(low)))
                candidates = (n for n in range(start, start + 10 * len(df) + 1) if high is None or n <= high)
                if high is not None:
                    # Above the top is not allowed: look for free numbers inside [min, max].
                    bottom = int(math.ceil(low)) if low is not None else int(high) - 10 * len(df)
                    candidates = (n for n in range(bottom, int(high) + 1))
                for pos in repeated.to_numpy().nonzero()[0]:
                    for n in candidates:
                        if n not in taken:
                            taken.add(n)
                            df.iloc[pos, loc] = n
                            break
                earlier.update(pd.to_numeric(df[col_name], errors='coerce').dropna().tolist())
                continue

            max_len = constraints.get('max_length') or constraints.get('length')
            max_len = int(max_len) if max_len else None
            taken = set(as_key.dropna().tolist()) | earlier
            for pos in repeated.to_numpy().nonzero()[0]:
                value = df.iloc[pos, loc]
                original = "" if value is None or pd.isna(value) else str(value)
                # The number goes before the @ in an address, so it stays an address.
                name, at, domain = original.partition("@")
                n = chunk_offset + pos
                for _ in range(1000):
                    suffix = f"_{n}{at}{domain}"
                    if max_len is None:
                        candidate = name + suffix
                    elif len(suffix) < max_len:
                        candidate = name[:max_len - len(suffix)] + suffix
                    else:
                        candidate = str(n)[-max_len:]
                    if candidate not in taken:
                        break
                    n += len(df) + 1
                taken.add(candidate)
                df.iloc[pos, loc] = candidate
            earlier.update(str(v) for v in df[col_name] if v is not None and not pd.isna(v))
        return df

    def _apply_constraints(self, df: pd.DataFrame, table_schema: Dict, metadata: Dict) -> pd.DataFrame:
        """Post-generation safety net: truncate strings and clamp numerics to schema constraints."""
        for col_name in df.columns:
            if col_name not in metadata:
                continue
            constraints = metadata[col_name].get('constraints', {})

            max_len = constraints.get('max_length') or constraints.get('length')
            if max_len:
                df[col_name] = df[col_name].apply(
                    lambda v, ml=max_len: v[:ml] if isinstance(v, str) and len(v) > ml else v
                )

            col_type = table_schema.get(col_name, 'text')
            if isinstance(col_type, dict):
                col_type = col_type.get('type', 'text')
            if col_type in ('integer', 'int', 'float', 'number'):
                min_val = constraints.get('min')
                max_val = constraints.get('max')
                if min_val is not None or max_val is not None:
                    df[col_name] = pd.to_numeric(df[col_name], errors='coerce')
                    if min_val is not None:
                        df[col_name] = df[col_name].clip(lower=min_val)
                    if max_val is not None:
                        df[col_name] = df[col_name].clip(upper=max_val)
        return df

    def _apply_type_generators(self, df, llm_schema, schema_name: Optional[str] = None):
        """
        Apply custom type-based and column-specific generators to the data.

        Args:
            df: DataFrame to apply generators to
            llm_schema: Dictionary mapping field names to types
            schema_name: Table name forwarded to GeneratorManager for prefixed FK lookup

        Returns:
            DataFrame with generators applied
        """
        return self.generator_manager.apply_type_generators(df, llm_schema, schema_name=schema_name)

    def _convert_column_types(self, df, llm_schema):
        """
        Convert DataFrame columns to appropriate types based on schema.
        
        Args:
            df: DataFrame to convert column types for
            llm_schema: Dictionary mapping field names to types
            
        Returns:
            DataFrame with converted column types
        """
        for col in df.columns:
            if col in llm_schema:
                dtype = llm_schema[col].lower() if isinstance(llm_schema[col], str) else llm_schema[col].get('type', '').lower()
                if dtype == 'number':
                    try:
                        # First try integer conversion
                        df[col] = pd.to_numeric(df[col], downcast='integer')
                    except:
                        try:
                            # Fall back to float if integer fails
                            df[col] = pd.to_numeric(df[col], errors='coerce')
                        except:
                            pass  # Keep as string if conversion fails
                elif dtype in ('boolean', 'bool'):
                    # Models return real booleans; text such as "true"/"No" is read too. The old
                    # lookup only knew a few strings, so every True/False from a model became empty.
                    df[col] = df[col].map(_to_bool)
        return df
    
    # Method _save_output has been moved to output.py module

    def _generate_data(self, table_schema: Dict[str, str],
                     metadata: Dict[str, Dict],
                     table_description: Optional[str] = None,
                     prompt: str = "Generate synthetic data",
                     sample_size: int = 10,
                     batch_size: Optional[int] = None,
                     max_retries: Optional[int] = None,
                     schema_name: Optional[str] = None,
                     stream_path: Optional[str] = None,
                     fk_cols_to_keep: Optional[set] = None,
                     cache: Optional["CodegenCache"] = None,
                     table_report: Optional["TableReport"] = None,
                     mode: Optional[str] = None) -> pd.DataFrame:
        """
        Generate synthetic data based on schema using AI.

        Args:
            table_schema: Dictionary mapping field names to types (e.g., {'name': 'text', 'age': 'number'})
            metadata: Dictionary with additional info about fields
            table_description: Optional description of the table to guide generation
            prompt: Prompt for the AI model
            sample_size: Number of samples to generate
            batch_size: Max rows per LLM call in direct mode (None = auto)
            max_retries: Max retry attempts on transient errors (None = use model_config value)
            schema_name: Schema name used for logging and code-gen context

        Returns:
            DataFrame with generated data

        Raises:
            ValueError: If the data generation fails or produces invalid results
        """
        primary_key_fields = []
        for col, col_meta in metadata.items():
            if 'constraints' in col_meta and 'primary_key' in col_meta['constraints']:
                primary_key_fields.append(col)

        # Resolve generation mode (callers may pass one already resolved)
        mode = mode or self.model_config.generation_mode
        if mode == 'auto':
            mode = 'direct' if sample_size <= self.model_config.codegen_threshold else 'codegen'

        effective_retries = max_retries if max_retries is not None else self.model_config.max_retries

        # ── Code-gen mode ────────────────────────────────────────────────────
        if mode == 'codegen':
            print(f"[syda] Code-gen mode: analyzing schema and generating Python functions...")
            name = schema_name or "table"
            semantic_cols = self._analyze_and_generate_code(
                table_schema, metadata, table_description, name,
                user_prompt=prompt, cache=cache, table_report=table_report,
            )

            df = self._run_local_generation(table_schema, sample_size, schema_name=name)

            for col in semantic_cols:
                if col in table_schema:
                    print(f"[syda] Generating semantic column '{col}' via LLM ({sample_size} values)...")
                    values = self._generate_semantic_column(
                        col, table_schema[col], table_description, sample_size,
                        table_report=table_report,
                    )
                    if len(values) > sample_size:
                        values = values[:sample_size]
                    if len(values) < sample_size:
                        col_schema = table_schema.get(col, {})
                        is_unique = isinstance(col_schema, dict) and (col_schema.get("unique") or col_schema.get("primary_key"))
                        if is_unique:
                            print(f"[syda] Warning: semantic column '{col}' returned {len(values)}/{sample_size} values; padding with index-suffixed duplicates to preserve uniqueness")
                            base = list(values)
                            i = len(base)
                            while len(values) < sample_size:
                                values.append(f"{base[i % len(base)]}_{i}")
                                i += 1
                        else:
                            while len(values) < sample_size:
                                values.extend(values[:sample_size - len(values)])
                    df[col] = values[:sample_size]

            df = self._apply_constraints(df, table_schema, metadata)
            df = self._enforce_uniqueness(df, table_schema, metadata, chunk_offset=0)
            df = self._apply_type_generators(df, table_schema, schema_name=schema_name)
            df = self._convert_column_types(df, table_schema)
            return df

        # ── Direct mode: chunked LLM calls ───────────────────────────────────
        effective_batch = self._resolve_batch_size(sample_size, batch_size)

        # Accumulate direct-mode tokens across all chunks into a single ColumnReport.
        if table_report is not None and "_direct_" not in table_report.columns:
            from .run_report import _estimate_cost
            table_report.columns["_direct_"] = ColumnReport(strategy="direct_llm")

        # Values of unique columns from earlier batches, so batches don't repeat each other.
        seen_unique: Dict[str, set] = {}

        def _one_chunk(sz: int, offset: int) -> pd.DataFrame:
            parts: List[pd.DataFrame] = []
            remaining = sz
            topup_attempts = 0

            while remaining > 0 and topup_attempts < effective_retries:
                p = self._build_prompt(table_schema, metadata, table_description,
                                       primary_key_fields, prompt, remaining)
                result = self._call_with_retry(
                    lambda _p=p, _sz=remaining: self._generate_data_with_llm(table_schema, _p, _sz),
                    max_retries=effective_retries,
                )
                part, in_tok, out_tok = result
                if table_report is not None:
                    cr = table_report.columns["_direct_"]
                    cr.llm_calls += 1
                    cr.input_tokens += in_tok
                    cr.output_tokens += out_tok
                    cr.cost_usd += _estimate_cost(
                        self.model_config.model_name, in_tok, out_tok
                    )
                parts.append(part)
                remaining -= len(part)
                if remaining > 0:
                    topup_attempts += 1
                    print(f"[syda] Short count ({len(part)}/{sz - remaining + len(part)} rows), "
                          f"topping up {remaining} more rows (attempt {topup_attempts})...")

            chunk = cast(pd.DataFrame, pd.concat(parts, ignore_index=True).iloc[:sz])
            chunk = self._apply_constraints(chunk, table_schema, metadata)
            chunk = self._enforce_uniqueness(chunk, table_schema, metadata, chunk_offset=offset, seen=seen_unique)
            chunk = self._apply_type_generators(chunk, table_schema, schema_name=schema_name)
            chunk = self._convert_column_types(chunk, table_schema)
            return chunk

        if sample_size <= effective_batch:
            df = _one_chunk(sample_size, 0)
            if stream_path:
                append_dataframe(df, stream_path, format=_stream_fmt(stream_path))
                df = _slim(df, fk_cols_to_keep, table_schema)
            return df

        # Multiple chunks
        n_chunks = math.ceil(sample_size / effective_batch)

        if stream_path:
            # ── Streaming path: write each chunk to disk, keep only FK cols ──
            if os.path.exists(stream_path):
                os.remove(stream_path)
            fmt = _stream_fmt(stream_path)
            fk_parts: List[pd.DataFrame] = []
            for i in range(n_chunks):
                start = i * effective_batch
                end = min(start + effective_batch, sample_size)
                print(
                    f"[syda] Generating chunk {i+1}/{n_chunks} "
                    f"(rows {start+1}–{end} of {sample_size}) → {os.path.basename(stream_path)}"
                )
                chunk = _one_chunk(end - start, start)
                append_dataframe(chunk, stream_path, format=fmt)
                if fk_cols_to_keep:
                    keep = list(fk_cols_to_keep & set(chunk.columns))
                    if keep:
                        fk_parts.append(cast(pd.DataFrame, chunk[keep]))
            # Return slim DataFrame: FK columns only (enough for child-table generators)
            return pd.concat(fk_parts, ignore_index=True) if fk_parts else pd.DataFrame(columns=list(table_schema.keys()))

        # ── In-memory path: accumulate and concat ────────────────────────────
        parts: List[pd.DataFrame] = []
        for i in range(n_chunks):
            start = i * effective_batch
            end = min(start + effective_batch, sample_size)
            print(f"[syda] Generating chunk {i+1}/{n_chunks} (rows {start+1}–{end} of {sample_size})...")
            parts.append(_one_chunk(end - start, start))
        return pd.concat(parts, ignore_index=True)
