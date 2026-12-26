from pydantic import BaseModel, Field, ConfigDict, model_validator
from pydantic.json_schema import SkipJsonSchema
from typing import Optional, List, Dict, Any, Literal
from syda.scenarios import ScenarioCheck

class SecondaryMetric(BaseModel):
    label: str
    value: str


class RowRange(BaseModel):
    min: int = Field(default=1, ge=1, le=1000, description="Fewest rows for one lifecycle instance")
    max: Optional[int] = Field(default=None, ge=1, le=1000, description="Most rows for one lifecycle instance; omit for exactly min")

    @model_validator(mode="after")
    def max_not_below_min(self) -> "RowRange":
        if self.max is not None and self.max < self.min:
            raise ValueError("rowsPerInstance max must be at least min.")
        return self


class ScenarioPathConfiguration(BaseModel):
    name: str = Field(description="Stable name for a normal, edge, or failure path")
    steps: List[str] = Field(description="Workflow steps included in this path")
    weight: float = Field(default=1.0, gt=0, description="Relative batch frequency")
    overrides: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Per-step field values enforced for this path",
    )
    rows_per_instance: Dict[str, RowRange] = Field(
        default_factory=dict,
        alias="rowsPerInstance",
        description=(
            "Row counts for this path only, replacing the scenario's rowsPerInstance for those tables, "
            "e.g. {'Order': {'min': 5}} for bulk buyers who place five orders."
        ),
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class EvaluationSetting(BaseModel):
    """How one evaluation is used for a scenario. Unset fields keep the defaults."""

    enabled: bool = True
    must_pass: Optional[bool] = Field(
        default=None,
        alias="mustPass",
        description="When true, a failed evaluation marks the run Failed. Unset uses the evaluation's default.",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=300,
        description="For a check (key check:<name>): what it means in plain words, shown instead of its fields.",
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.5,
        le=0.99,
        description="Statistical similarity only: the score a field needs to pass (default 0.80).",
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class DocumentReview(BaseModel):
    """A rule about what a document says, checked by the AI model reading a sample of the run's documents."""

    name: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_]+$")
    table: str = Field(min_length=1, description="The document table, e.g. ClinicalNote.")
    rule: str = Field(min_length=3, max_length=500, description="What every document must do, in plain words.")
    sample: int = Field(default=10, ge=1, le=50, description="How many documents the model reads per run.")

    model_config = ConfigDict(extra="forbid")


class GenerationSettings(BaseModel):
    """How a scenario's rows are made. Every field is optional; unset means Studio's default."""

    method: Literal["auto", "direct", "codegen"] = Field(
        default="auto",
        description=(
            "auto: the AI writes code for tables with more rows than codegenThreshold and writes "
            "the rows itself otherwise. direct: the AI writes every row. codegen: the AI writes "
            "code for every table. Free-text columns are always written by the AI."
        ),
    )
    codegen_threshold: int = Field(default=500, ge=1, le=1_000_000, alias="codegenThreshold")
    rows_per_call: Optional[int] = Field(
        default=None, ge=1, le=100, alias="rowsPerCall",
        description="Rows the AI writes per request (default up to 50, fewer for tables with many columns). Fewer is slower but can be more careful.",
    )
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0, alias="topP")
    top_k: Optional[int] = Field(default=None, ge=1, le=500, alias="topK")
    max_tokens: Optional[int] = Field(default=None, ge=256, le=200_000, alias="maxTokens")
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# The saved scenario format. Bump it when a change means older scenarios must be
# rewritten to load, and add the step that rewrites them to SCENARIO_MIGRATIONS.
SCENARIO_FORMAT_VERSION = 1
# from_version -> function(scenario dict) returning it in the next version's format.
SCENARIO_MIGRATIONS: Dict[int, Any] = {}


def migrate_scenario(data: Dict[str, Any]) -> Dict[str, Any]:
    """A saved scenario in the current format. Scenarios saved before versions existed are version 1.

    Raises ValueError for a scenario saved by a newer Syda, which this one can't read safely.
    """
    data = dict(data)
    version = data.pop("formatVersion", data.pop("format_version", 1))
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError("formatVersion must be a whole number from 1.")
    if version > SCENARIO_FORMAT_VERSION:
        raise ValueError(
            f"This scenario was saved by a newer version of Syda (format {version}); this one reads up to "
            f"format {SCENARIO_FORMAT_VERSION}. Upgrade Syda to open it."
        )
    while version < SCENARIO_FORMAT_VERSION:
        data = SCENARIO_MIGRATIONS[version](data)
        version += 1
    data["formatVersion"] = version
    return data


class ScenarioConfiguration(BaseModel):
    title: str = Field(description="Title of the synthetic data scenario")
    # Set by Syda, not by people or the chat agent: kept out of the schema the model sees.
    format_version: SkipJsonSchema[int] = Field(default=SCENARIO_FORMAT_VERSION, alias="formatVersion")
    description: str = Field(description="Summary description of what the dataset models")
    record_count: int = Field(
        default=10000,
        alias="recordCount",
        ge=1,
        le=1_000_000,
        description="Number of complete scenario instances to generate",
    )
    secondary_metric: SecondaryMetric = Field(alias="secondaryMetric", description="Key metric such as denial rate or table count")
    workflow: List[str] = Field(description="Sequential entities in causal order (e.g. ['Patient', 'Visit', 'Claim'])")
    paths: List[ScenarioPathConfiguration] = Field(
        default_factory=list,
        description="Optional weighted workflow branches; an empty list uses the full workflow",
    )
    rules: List[str] = Field(description="Causal, temporal, and referential rules to enforce")
    checks: List[ScenarioCheck] = Field(
        default_factory=list,
        description="Machine-checkable rules Syda can enforce and evaluate",
    )
    rows_per_instance: Dict[str, RowRange] = Field(
        default_factory=dict,
        alias="rowsPerInstance",
        description=(
            "Rows per lifecycle instance for tables that repeat, e.g. {'Order': {'min': 1, 'max': 4}} "
            "for one to four orders per customer. Unlisted tables get one row, or one row per parent "
            "row when the table they reference repeats."
        ),
    )
    shared_tables: Dict[str, int] = Field(
        default_factory=dict,
        alias="sharedTables",
        description=(
            "Shared tables made once for the whole dataset, with their total row count, e.g. {'Product': 200}. Use them for things every instance picks from rather than owns: products, menu items, plans, doctors, stores. Rows of other tables that link to a shared table pick one of its rows. A shared table is not a workflow step and can only link to other shared tables."
        ),
    )
    schemas: Optional[Dict[str, Dict[str, Any]]] = Field(
        default=None,
        description=(
            "Map each table name to an object of field definitions and optional __foreign_keys__. "
            "Every table value must be an object, never null. Field definitions are a type string "
            "or an object such as {type: date, constraints: {...}}."
        ),
    )
    document_reviews: List[DocumentReview] = Field(
        default_factory=list,
        alias="documentReviews",
        description="Rules about what documents say, read by the AI model on a sample of documents after each run.",
    )
    auto_fix: bool = Field(
        default=True,
        alias="autoFix",
        description="Generate rows that break a check again (up to twice), telling the model what to fix.",
    )
    generation: Optional[GenerationSettings] = Field(
        default=None,
        description="How rows are made (AI-written rows or AI-written code) and model settings for this scenario. Set by the user; leave unset.",
    )
    evaluations: Dict[str, EvaluationSetting] = Field(
        default_factory=dict,
        description=(
            "Per-evaluation settings keyed by evaluation key, e.g. {'privacy_leakage': {'enabled': false}}, "
            "or by 'check:<check name>' to make one check must-pass. Evaluations not listed use their defaults."
        ),
    )

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _current_format(cls, data: Any) -> Any:
        return migrate_scenario(data) if isinstance(data, dict) else data


class ChatRequest(BaseModel):
    prompt: str = Field(..., description="User requirements or prompt for synthetic data")
    current_scenario: Optional[ScenarioConfiguration] = Field(None, alias="currentScenario", description="Current scenario configuration if refining an existing one")
    history: Optional[List[Dict[str, Any]]] = Field(default=[], description="Previous conversation turns")

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )

class ScenarioIdea(BaseModel):
    """One candidate scenario in a brainstormed shortlist; nothing is created until the user picks it."""

    title: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=400, description="One line: what happens in this scenario")
    outcomes: List[str] = Field(default_factory=list, max_length=8, description='Main outcomes with rough shares, e.g. "approved 70%"')
    tables: List[str] = Field(default_factory=list, max_length=30, description="Tables the scenario uses")


class ChatDraft(BaseModel):
    """A scenario in a chat. A chat can hold several; draft_id tells them apart."""

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    draft_id: str = Field(alias="draftId")
    scenario: ScenarioConfiguration


class ChatResponse(BaseModel):
    message: str = Field(description="Conversational explanation of the scenario generated or modified")
    scenario: Optional[ScenarioConfiguration] = Field(
        default=None,
        description="Structured scenario configuration, only when the conversation has enough detail to draft one",
    )
    # Every scenario created or changed this turn, in order. Empty when the turn only re-shows `scenario`.
    scenarios: List[ChatDraft] = Field(default_factory=list)
    shortlist: Optional[List[ScenarioIdea]] = Field(default=None, description="Brainstormed scenario ideas for the user to pick from")
    # Per draft id: the evaluation changes made this turn in words, and the checks and settings before them (for Undo).
    evaluation_changes: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

class GenerateRequest(BaseModel):
    scenario: ScenarioConfiguration
    scenario_id: Optional[str] = Field(default=None, alias="scenarioId")
    reference_data: Dict[str, List[Dict[str, Any]]] = Field(
        default_factory=dict,
        alias="referenceData",
        description=(
            "Optional synthetic or non-sensitive reference rows keyed by table name "
            "for statistical distribution evaluation."
        ),
    )
    preview: bool = Field(
        default=False,
        description="Make a small sample (PREVIEW_INSTANCES) that stays out of the run history.",
    )

    model_config = ConfigDict(populate_by_name=True)


class StatisticalFieldResult(BaseModel):
    table: str
    column: str
    kind: Literal["numeric", "categorical"]
    score: float
    ks_statistic: Optional[float] = Field(
        default=None,
        alias="ksStatistic",
        exclude_if=lambda value: value is None,
    )
    wasserstein_distance: Optional[float] = Field(
        default=None,
        alias="wassersteinDistance",
        exclude_if=lambda value: value is None,
    )
    chi_square_statistic: Optional[float] = Field(
        default=None,
        alias="chiSquareStatistic",
        exclude_if=lambda value: value is None,
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class EvaluationMetric(BaseModel):
    key: str
    label: str
    status: Literal["pass", "fail", "not_evaluated"] = Field(alias="status")
    value: str
    detail: str
    violations: int = 0
    field_results: Optional[List[StatisticalFieldResult]] = Field(
        default=None,
        alias="fieldResults",
        exclude_if=lambda value: value is None,
    )
    omitted_violations: int = Field(default=0, alias="omittedViolations", ge=0)
    # A failed must-pass evaluation withholds the files; any other failure is reported only.
    must_pass: bool = Field(default=False, alias="mustPass")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class ViolationRecord(BaseModel):
    table: str
    row: Any
    rule: str
    error: str

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )


class PathCoverage(BaseModel):
    path: str
    expected_instances: int = Field(alias="expectedInstances")
    actual_instances: int = Field(alias="actualInstances")
    status: Literal["pass", "fail"]
    detail: str

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class JobStats(BaseModel):
    causal_integrity: str = Field(alias="causalIntegrity")
    referential_integrity: str = Field(alias="referentialIntegrity")
    compliance: str
    records_generated: int = Field(alias="recordsGenerated")
    flagged_records: int = Field(alias="flaggedRecords")
    duration_seconds: float = Field(alias="durationSeconds")
    table_row_counts: Dict[str, int] = Field(default_factory=dict, alias="tableRowCounts")
    path_counts: Dict[str, int] = Field(default_factory=dict, alias="pathCounts")
    path_coverage: List[PathCoverage] = Field(default_factory=list, alias="pathCoverage")
    evaluation_metrics: List[EvaluationMetric] = Field(default_factory=list, alias="evaluationMetrics")
    evaluation_result: Literal["pass", "fail", "partial"] = Field(default="partial", alias="evaluationResult")
    violations: List[ViolationRecord] = Field(default_factory=list, alias="violations")
    # Runs always keep their files now; older runs withheld them when a must-pass evaluation failed.
    files_kept: bool = Field(default=False, alias="filesKept")
    # Auto-fix totals: rows generated again (each try counted), rows fixed, rows that still break a check.
    auto_fix: Optional[Dict[str, int]] = Field(default=None, alias="autoFix")
    # Per table, the columns written by AI-written code instead of row by row.
    code_columns: Dict[str, List[str]] = Field(default_factory=dict, alias="codeColumns")
    # Set when the evaluations were run again on the saved files (ISO time).
    retested_at: Optional[str] = Field(default=None, alias="retestedAt")
    # Columns that look like a ready-made field (city, ZIP, name...) but repeat a few values:
    # {table, column, distinct, rows, generator, label}.
    variety_warnings: List[Dict[str, Any]] = Field(default_factory=list, alias="varietyWarnings")

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )


class CostEstimate(BaseModel):
    provider: str
    model: str
    estimated_input_tokens: int = Field(alias="estimatedInputTokens")
    estimated_output_tokens: int = Field(alias="estimatedOutputTokens")
    estimated_cost_usd: Optional[float] = Field(alias="estimatedCostUsd")
    note: str
    table_row_counts: Dict[str, int] = Field(default_factory=dict, alias="tableRowCounts")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

class JobStatusResponse(BaseModel):
    job_id: str = Field(alias="jobId")
    status: str  # "generating" | "validating" | "evaluating" | "complete"
    progress: int  # 0 to 100
    current_stage: str = Field(alias="currentStage")
    stats: Optional[JobStats] = None
    download_url: Optional[str] = Field(None, alias="downloadUrl")

    model_config = ConfigDict(
        populate_by_name=True,
        serialize_by_alias=True,
    )
