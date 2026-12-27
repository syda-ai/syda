"""
Schema definitions for the syda library.
Contains Pydantic models used for data validation and configuration.
"""

from pydantic import BaseModel, Field, model_validator, field_validator
from collections.abc import Mapping
from typing import ClassVar, Dict, Optional, Any, Literal, List, Union, Set, Annotated, Tuple
import re


class ModelConfig(BaseModel):
    """
    Configuration for AI model settings used by the SyntheticDataGenerator.
    
    This class provides a structured way to define the model and its parameters,
    supporting OpenAI, Anthropic, and Gemini models with provider-specific settings.
    """
    
    # Model provider and name
    provider: Literal["openai", "anthropic", "gemini", "azureopenai", "grok", "openai_compatible"] = "anthropic"
    model_name: str = "claude-haiku-4-5-20251001"
    
    
    temperature: float = Field(None, ge=0.0, le=1.0, description="Controls randomness: 0.0 is deterministic, higher values are more random")
    max_tokens: int = Field(None, description="Maximum number of tokens to generate. Larger values allow for more complete responses.")
    
    top_k: Optional[int] = Field(None, description="Top K sampling parameter (Gemini and Anthropic)")
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0, description="Top P sampling parameter (Gemini and Anthropic)")
    
    # Streaming parameters
    stream: Optional[bool] = Field(
        False,
        description="""
        Enable streaming responses for certain models.
        If not provided or set to False,
        streaming for models will be enabled if sample size is >50 or for certain anthropic models.
        """
    )

    # Large dataset / chunking parameters
    batch_size: Optional[int] = Field(
        None,
        gt=0,
        description="Max rows per LLM call in direct mode. None = auto-select based on sample_size.",
    )
    max_retries: int = Field(
        3,
        ge=0,
        description="Max retry attempts per chunk on transient errors (rate limits, timeouts).",
    )
    generation_mode: Literal["auto", "direct", "codegen"] = Field(
        "auto",
        description=(
            "'auto': direct when sample_size<=codegen_threshold, codegen otherwise. "
            "'direct': always use chunked LLM calls. "
            "'codegen': LLM writes Python generators, local code fills rows."
        ),
    )
    codegen_threshold: int = Field(
        500,
        ge=1,
        description=(
            "In 'auto' mode, tables with more rows than this use code-gen. "
            "The scenario engine applies it to each scenario table too."
        ),
    )
    codegen_sandbox: bool = Field(
        False,
        description=(
            "Run model-written code-gen functions in an isolated child process "
            "(empty environment, no network or file access, CPU and memory limits) "
            "instead of in-process. Turn this on whenever the people supplying "
            "prompts or model endpoints are not the people running syda, e.g. a "
            "shared service. SYDA_CODEGEN_SANDBOX=1 also turns it on."
        ),
    )
    max_workers: int = Field(
        1,
        ge=1,
        description=(
            "Number of tables to generate concurrently. "
            "Tables with no FK dependency between them are grouped into levels and "
            "run in parallel within each level. Default 1 = sequential (original behavior)."
        ),
    )

    # OpenAI specific parameters
    seed: Optional[int] = Field(None, description="Random seed for reproducibility (OpenAI only)")
    response_format: Optional[Dict[str, Any]] = Field(None, description="Format for responses (OpenAI only)")
    max_completion_tokens: Optional[int] = Field(None, description="Maximum completion tokens (OpenAI only)")
    
    # Anthropic specific parameters
    max_tokens_to_sample: Optional[int] = Field(None, description="Maximum tokens to generate (Anthropic only)")

    # Extra kwargs for provider-specific configuration (e.g., azure_endpoint, http_client, base_url etc.)
    extra_kwargs: Optional[Dict[str, Any]] = Field(None, description="Additional provider-specific kwargs for client initialization")
    
    
    def get_model_kwargs(self) -> Dict[str, Any]:
        """Get model-specific kwargs for API calls."""
        # Start with common parameters
        kwargs = {}
        
        # Always include the model name, which is required for OpenAI and used for other providers
        kwargs["model"] = self.model_name
        
        # Add common parameters (but not for Gemini, which uses generation_config)
        if self.provider != "gemini":
            if self.temperature is not None:
                kwargs["temperature"] = self.temperature
            if self.max_tokens is not None:
                kwargs["max_tokens"] = self.max_tokens
        
        # Add provider-specific parameters
        if self.provider == "openai":
            if self.seed:
                kwargs["seed"] = self.seed
            if self.response_format:
                kwargs["response_format"] = self.response_format
            if self.max_completion_tokens:
                kwargs["max_completion_tokens"] = self.max_completion_tokens
    
               
        
        elif self.provider == "anthropic":
            # The updated Anthropic API via instructor now uses the same parameter names as OpenAI
            # for better compatibility across providers
            
            # Override max_tokens with max_tokens_to_sample if provided (for backward compatibility)
            if self.max_tokens_to_sample:
                kwargs["max_tokens"] = self.max_tokens_to_sample
                
            if self.top_k:
                # This might not be supported in the current instructor integration
                # but we'll keep it for future compatibility
                kwargs["top_k"] = self.top_k
                
            # Ensure model name is set correctly for Anthropic
            kwargs["model"] = self.model_name


        elif self.provider == "gemini":
            kwargs["model"] = self.model_name
            # Gemini expects a generation_config dictionary
            generation_config = {}

            # Add parameters to generation_config if they are set
            if self.temperature is not None:
                generation_config["temperature"] = self.temperature

            if self.max_tokens is not None:
                generation_config["max_tokens"] = self.max_tokens

            if self.top_k is not None:
                generation_config["top_k"] = self.top_k
                
            if self.top_p is not None:
                generation_config["top_p"] = self.top_p
            
            # Only add generation_config if we have parameters to include
            if generation_config:
                kwargs["generation_config"] = generation_config

        elif self.provider == "grok":
            # Grok uses OpenAI-compatible API, so it supports similar parameters
            if self.seed:
                kwargs["seed"] = self.seed
            if self.response_format:
                kwargs["response_format"] = self.response_format
            if self.max_completion_tokens:
                kwargs["max_completion_tokens"] = self.max_completion_tokens
            if self.top_p:
                kwargs["top_p"] = self.top_p

        elif self.provider == "openai_compatible":
            # Any OpenAI-compatible provider (Ollama, Groq, Together AI, etc.)
            if self.seed:
                kwargs["seed"] = self.seed
            if self.top_p:
                kwargs["top_p"] = self.top_p

        return kwargs


def parse_foreign_key(ref: Any) -> Optional[Tuple[str, str]]:
    """(table, column) from any way a foreign key may be written, or None.

    Accepts ``["Customer", "id"]``, ``"Customer.id"``, ``{"table": "Customer", "column": "id"}``,
    ``{"schema": "Customer", "field": "id"}`` and ``{"references": <any of these>}``.
    """
    if isinstance(ref, (tuple, list)) and len(ref) == 2 and all(isinstance(x, str) and x for x in ref):
        return ref[0], ref[1]
    if isinstance(ref, str):
        table, dot, column = ref.rpartition(".")
        return (table, column) if dot and table and column else None
    if isinstance(ref, Mapping):
        if "references" in ref:
            return parse_foreign_key(ref["references"])
        for table_key, column_key in (("table", "column"), ("schema", "field")):
            table, column = ref.get(table_key), ref.get(column_key)
            if isinstance(table, str) and table and isinstance(column, str) and column:
                return table, column
    return None


# Constraints a field may write either next to its type or inside "constraints".
FIELD_CONSTRAINT_KEYS = (
    "nullable", "not_null", "primary_key", "unique", "enum",
    "length", "max_length", "min_length", "min", "max", "decimals", "pattern", "format",
)


def field_constraints(spec: Any) -> Dict[str, Any]:
    """A field's constraints, from keys next to its type and its "constraints" block.

    ``{"type": "float", "min": 1, "constraints": {"max": 9}}`` gives ``{"min": 1, "max": 9}``.
    The "constraints" block wins when both name the same constraint.
    """
    if not isinstance(spec, dict):
        try:
            spec = dict(spec)
        except (TypeError, ValueError):
            return {}
    found = {key: spec[key] for key in FIELD_CONSTRAINT_KEYS if key in spec}
    nested = spec.get("constraints")
    if isinstance(nested, dict) or hasattr(nested, "items"):
        found.update(dict(nested))
    return found


def longest_allowed(constraints: Mapping) -> Optional[int]:
    """The most characters a value may have: ``max_length``, else ``length``, else None."""
    limit = constraints.get("max_length") or constraints.get("length")
    try:
        return int(limit) if limit else None
    except (TypeError, ValueError):
        return None


def _shown(value: Any) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def value_problem(value: Any, spec: Any) -> Optional[str]:
    """Why ``value`` doesn't fit the field ``spec``, or None when it fits.

    Checks the same constraints the generator keeps every value within: the
    allowed values (``enum``), length (``max_length``/``length``/``min_length``),
    ``min``/``max`` for numbers, and ``pattern``. Missing values (None) fit.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple, set, dict)):
        return f"{_shown(value)} is a {type(value).__name__}, not a single value"
    constraints = field_constraints(spec)
    allowed = constraints.get("enum")
    if isinstance(allowed, (list, tuple, set)) and allowed:
        if value not in allowed and str(value) not in {str(option) for option in allowed}:
            return (f"{_shown(value)} is not one of the allowed values: "
                    f"{', '.join(str(option) for option in allowed)}")
    if isinstance(value, str):
        limit = longest_allowed(constraints)
        if limit is not None and len(value) > limit:
            return f"{_shown(value)} is {len(value)} characters; the column allows {limit}"
        shortest = constraints.get("min_length")
        if isinstance(shortest, int) and len(value) < shortest:
            return f"{_shown(value)} is {len(value)} characters; the column needs at least {shortest}"
        pattern = constraints.get("pattern")
        if isinstance(pattern, str) and pattern:
            try:
                if re.search(pattern, value) is None:
                    return f"{_shown(value)} doesn't match the pattern {pattern}"
            except re.error:
                pass
    if not isinstance(value, bool):
        number: Optional[float]
        try:
            number = float(value) if isinstance(value, (int, float)) else None
        except (TypeError, ValueError):
            number = None
        low, high = constraints.get("min"), constraints.get("max")
        if number is not None:
            if isinstance(low, (int, float)) and number < low:
                return f"{_shown(value)} is below the minimum {low}"
            if isinstance(high, (int, float)) and number > high:
                return f"{_shown(value)} is above the maximum {high}"
    return None


# Schema Validation Models

class FieldConstraint(BaseModel):
    """Base model for field constraints"""
    nullable: Optional[bool] = None
    unique: Optional[bool] = None
    primary_key: Optional[bool] = None


class NumericConstraint(FieldConstraint):
    """Constraints for numeric fields"""
    min: Optional[Union[int, float]] = None
    max: Optional[Union[int, float]] = None
    decimals: Optional[int] = None
    enum: Optional[List[Union[int, float]]] = None
    
    @model_validator(mode="after")
    def validate_min_max(self):
        if self.min is not None and self.max is not None:
            if self.min > self.max:
                raise ValueError(f"min value ({self.min}) cannot be greater than max value ({self.max})")
        return self


class StringConstraint(FieldConstraint):
    """Constraints for string fields"""
    length: Optional[int] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    pattern: Optional[str] = None
    format: Optional[str] = None
    enum: Optional[List[str]] = None
    
    @model_validator(mode="after")
    def validate_length_constraints(self):
        if self.min_length is not None and self.max_length is not None:
            if self.min_length > self.max_length:
                raise ValueError(f"min_length ({self.min_length}) cannot be greater than max_length ({self.max_length})")
        
        if self.length is not None and (self.min_length is not None or self.max_length is not None):
            raise ValueError("Cannot specify both 'length' and 'min_length'/'max_length'")
        
        return self
    
    @field_validator("pattern")
    def validate_pattern(cls, v):
        if v is not None:
            try:
                re.compile(v)
            except re.error:
                raise ValueError(f"Invalid regex pattern: {v}")
        return v
    
    @field_validator("enum")
    def validate_enum(cls, v):
        if v is not None and len(v) == 0:
            raise ValueError("Enum list cannot be empty")
        return v


class DateConstraint(FieldConstraint):
    """Constraints for date fields"""
    min: Optional[str] = None
    max: Optional[str] = None
    format: Optional[str] = None


class ArrayConstraint(FieldConstraint):
    """Constraints for array fields"""
    items: Optional[Dict[str, Any]] = None
    min_length: Optional[int] = None
    max_length: Optional[int] = None
    
    @model_validator(mode="after")
    def validate_items(self):
        if self.items is not None:
            if not isinstance(self.items, dict):
                raise ValueError("'items' must be a dictionary")
            if 'type' not in self.items:
                raise ValueError("'items' must contain a 'type' field")
        return self


class ForeignKeyConstraint(FieldConstraint):
    """Constraints for foreign key fields"""
    references: Optional[Union[str, List[str]]] = None


class FieldMetadata(BaseModel):
    """Metadata for a field in a schema"""
    description: Optional[str] = None
    constraints: Optional[Union[
        NumericConstraint,
        StringConstraint,
        DateConstraint,
        ArrayConstraint,
        ForeignKeyConstraint,
        Dict[str, Any]
    ]] = None


class SchemaField(BaseModel):
    """A field in a schema with its type and metadata"""
    type: str
    description: Optional[str] = None
    # A ready-made generator ("us_address.city"; see syda.ready_made.catalog()).
    generator: Optional[str] = None
    constraints: Optional[Union[
        NumericConstraint,
        StringConstraint,
        DateConstraint,
        ArrayConstraint,
        ForeignKeyConstraint,
        Dict[str, Any]
    ]] = None


class ForeignKeyDefinition(BaseModel):
    """Definition of a foreign key reference"""
    table: str
    column: str


class SchemaTemplate(BaseModel):
    """Template-related fields in a schema"""
    template: Optional[Union[bool, str]] = Field(None, alias="__template__")
    template_source: Optional[str] = Field(None, alias="__template_source__")
    input_file_type: Optional[str] = Field(None, alias="__input_file_type__")
    output_file_type: Optional[str] = Field(None, alias="__output_file_type__")
    
    @model_validator(mode="after")
    def validate_template(self):
        if self.template is not None and not self.template_source:
            raise ValueError("Template schema missing required field '__template_source__'")
        return self

class Schema(BaseModel):
    """A complete schema definition"""
    # Special fields
    description: Optional[str] = Field(None, alias="__description__")
    table_description: Optional[str] = Field(None, alias="__table_description__")
    foreign_keys: Optional[Dict[str, Union[str, List[str], ForeignKeyDefinition]]] = Field(None, alias="__foreign_keys__")
    
    # Template fields
    template: Optional[Union[bool, str]] = Field(None, alias="__template__")
    template_source: Optional[str] = Field(None, alias="__template_source__")
    input_file_type: Optional[str] = Field(None, alias="__input_file_type__")
    output_file_type: Optional[str] = Field(None, alias="__output_file_type__")
    
    # Additional fields will be validated with the field validator
    fields: Dict[str, Union[str, Dict, SchemaField]] = Field(default_factory=dict)
    
    # Valid field types
    VALID_TYPES: ClassVar[Set[str]] = {
        # Core types
        'text', 'string', 'integer', 'int', 'float', 'number', 
        'boolean', 'bool', 'date', 'datetime', 'array', 'object',
        'foreign_key',
        
        # Extended types
        'email', 'phone', 'address', 'url'
    }
    
    @model_validator(mode="before")
    @classmethod
    def extract_fields(cls, data):
        """Extract fields from the schema"""
        if not isinstance(data, dict):
            return data
        
        fields = {}
        for key, value in list(data.items()):
            # Skip special fields
            if key.startswith('__') and key.endswith('__'):
                continue
                
            # Move field to fields dict
            fields[key] = value
            data.pop(key)
            
        data['fields'] = fields
        return data
    
    @model_validator(mode="after")
    def validate_fields(self):
        """Validate field types and constraints"""
        for field_name, field_def in self.fields.items():
            # Handle string field type
            if isinstance(field_def, str):
                if field_def not in self.VALID_TYPES:
                    raise ValueError(f"Field '{field_name}' has invalid type: '{field_def}'")
            
            # Handle dict/SchemaField field type
            elif isinstance(field_def, dict):
                field_type = field_def.get('type')
                if not field_type:
                    raise ValueError(f"Field '{field_name}' is missing 'type' specification")
                if field_type not in self.VALID_TYPES:
                    raise ValueError(f"Field '{field_name}' has invalid type: '{field_type}'")
            
        # Validate template fields
        if self.template is not None and not self.template_source:
            raise ValueError("Template schema missing required field '__template_source__'")
            
        # Validate foreign keys
        if self.foreign_keys:
            for fk_field, reference in self.foreign_keys.items():
                if fk_field not in self.fields and not fk_field.startswith('__'):
                    raise ValueError(f"Foreign key '{fk_field}' refers to non-existent field")
        
        return self


def _check_ready_made(schema_dict: Dict) -> None:
    from .ready_made import UnknownGenerator, lookup

    for name, value in schema_dict.items():
        if isinstance(value, dict) and value.get("generator"):
            try:
                lookup(value["generator"])
            except UnknownGenerator as error:
                raise ValueError(f"Field '{name}': {error}") from None


def validate_schema(schema_dict: Dict) -> Dict:
    """
    Validate a schema dictionary using Pydantic models
    
    Args:
        schema_dict: Dictionary containing the schema definition
        
    Returns:
        The validated schema dictionary (original structure preserved)
        
    Raises:
        ValueError: If validation fails
    """
    try:
        # Create a copy of the schema dict to not modify the original
        validation_copy = dict(schema_dict)
        
        # Pre-process the template field if it exists to ensure it's compatible
        if "__template__" in validation_copy and isinstance(validation_copy["__template__"], bool):
            # If it's a boolean, we already made the model accept it, so that's fine
            pass
            
        # Validate with pydantic
        schema = Schema.model_validate(validation_copy)
        _check_ready_made(schema_dict)
        
        # Important: Return the original schema_dict, not the validated one
        # This preserves the original structure
        return schema_dict
    except Exception as e:
        error_msg = f"Schema validation failed: {str(e)}\n"
        # Add more debug info about which fields seem to be causing problems
        if "__template__" in schema_dict:
            error_msg += f"__template__ field type: {type(schema_dict['__template__']).__name__}, value: {schema_dict['__template__']}\n"
        raise ValueError(error_msg)
