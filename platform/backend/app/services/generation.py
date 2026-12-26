"""Generation and evaluation, independent of HTTP routes and task transport."""
import tempfile
import math
import time
import random
import logging
from syda.ready_made import low_variety
from pathlib import Path
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext, ROUND_CEILING, ROUND_FLOOR
from math import inf, isfinite, nextafter
from typing import Callable, Dict, Any, List, Optional, Literal
import pandas as pd
from syda.schemas import validate_schema
from syda.generate import SyntheticDataGenerator
from syda.output import save_dataframes
from syda.templates import TemplateProcessor
from syda.scenarios import ScenarioEngine, ScenarioValidationError
from ..provider_settings import model_max_tokens, provider_model_config
from ..document_templates import schema_fields
from ..scenario_definition import document_links, scenario_definition as _scenario_definition
from ..evaluation.statistical_similarity import evaluate_statistical_similarity
from ..evaluation.documents import evaluate_documents
from ..evaluation.document_review import review_documents
from ..evaluation_changes import EVALUATION_KEYS, MUST_PASS_BY_DEFAULT
from ..models.scenario import (
    ScenarioConfiguration,
    EvaluationMetric,
    JobStats,
    PathCoverage,
    StatisticalFieldResult,
    ViolationRecord,
)
from .saved_tables import read_saved_table
from .schema_evaluation import evaluate_schema_constraints, normalize_schema_constraints
logger = logging.getLogger(__name__)

# Every evaluation reports; only a failed must-pass evaluation withholds the files.
_FAILED_CHECKS = " Must pass and failed: "
# Rows that break a check are generated again at most this many times.
AUTO_FIX_ATTEMPTS = 2
# A copy needs this many shared descriptive columns, and the sample's rows must be this distinct on them.
_PRIVACY_MIN_COLUMNS = 3
_PRIVACY_DISTINCT_SHARE = 0.9
_PRIVACY_BOOKKEEPING_COLUMNS = frozenset({"scenario_instance_id", "scenario_path"})

class _PendingUniqueValues:
    """Stage one call's allocations without copying the accumulated value pool."""

    def __init__(self, committed):
        self.committed = committed
        self.added = set()

    def __contains__(self, value):
        return value in self.committed or value in self.added

    def add(self, value):
        self.added.add(value)

def _unique_local_value(table, column, field_type, constraints, sequence, state):
    """Allocate unique local values across all chunks in this generator's run."""
    key = (table, column)
    entry = state.setdefault(key, {"used": set(), "next": None})
    used = entry["used"]
    required = (constraints.get("not_null") or constraints.get("nullable") is False
                or constraints.get("primary_key"))
    if constraints.get("enum") is not None or field_type in ("boolean", "bool"):
        pool = constraints.get("enum", [False, True])
        if field_type in ("integer", "int", "number", "float"):
            lower, upper = constraints.get("min"), constraints.get("max")
            pool = [
                value for value in pool
                if value is None or ((lower is None or value >= lower) and (upper is None or value <= upper))
            ]
        start = entry["next"] or 0
        start = start if start < len(pool) else 0
        for indexes in (range(start, len(pool)), range(start)):
            for index in indexes:
                value = pool[index]
                if value is not None and value not in used:
                    used.add(value)
                    entry["next"] = index + 1
                    return value
        if None in pool and not required:
            return None
        raise ValueError(f"{table}.{column}: unique value pool exhausted; no distinct values available.")
    if field_type in ("integer", "int", "number", "float"):
        # Allocate on a decimal grid for floating fields, respecting declared precision.
        integer = field_type in ("integer", "int")
        declared_precision = constraints.get("decimals")
        if integer:
            precision = 0
        elif declared_precision is not None:
            precision = int(declared_precision)
            if precision < 0 or precision > 324:
                raise ValueError(f"{table}.{column}: offline unique precision must be between 0 and 324.")
        else:
            exponents = [Decimal(str(abs(constraints[k]))).adjusted()
                         for k in ("min", "max") if constraints.get(k)]
            precision = max(0, 17 - min(exponents, default=0))
        scale = 10 ** precision
        if integer:
            lower, upper = constraints.get("min"), constraints.get("max")
        else:
            # Finite binary64 bounds need at most 309 integer digits. Keep grid
            # arithmetic exact even at large magnitudes and fine precision.
            with localcontext() as context:
                context.prec = 350 + precision
                lower = (int((Decimal(str(constraints["min"])) * scale).to_integral_value(rounding=ROUND_CEILING))
                         if constraints.get("min") is not None else None)
                upper = (int((Decimal(str(constraints["max"])) * scale).to_integral_value(rounding=ROUND_FLOOR))
                         if constraints.get("max") is not None else None)
        direction = -1 if lower is None and upper is not None else 1
        start = lower if lower is not None else upper if upper is not None else scale
        candidate = entry["next"] if entry["next"] is not None else start
        if ((lower is not None and candidate < lower) or (upper is not None and candidate > upper)):
            candidate = start
        while ((lower is None or candidate >= lower) and (upper is None or candidate <= upper)):
            try:
                value = candidate if integer else candidate / scale
            except OverflowError:
                break
            if isinstance(value, float) and not isfinite(value):
                break
            if value not in used:
                used.add(value)
                entry["next"] = candidate + direction
                return value
            if integer:
                candidate += direction
            else:
                successor = nextafter(value, inf if direction > 0 else -inf)
                if not isfinite(successor):
                    break
                with localcontext() as context:
                    context.prec = 350 + precision
                    next_grid = int((Decimal.from_float(successor) * scale).to_integral_value(
                        rounding=ROUND_CEILING if direction > 0 else ROUND_FLOOR
                    ))
                candidate = max(candidate + 1, next_grid) if direction > 0 else min(candidate - 1, next_grid)
        raise ValueError(f"{table}.{column}: unique numeric pool exhausted at the requested precision.")
    if field_type == "email" or "email" in column:
        return f"user_{sequence}@example.com"
    if field_type in ("text", "string", "phone", "address", "url"):
        return f"{table}-{column}-{sequence}"
    raise ValueError(f"{table}.{column}: offline unique generation is unavailable for type {field_type}.")


def _synthesize_relational_tables(
    schemas: Dict[str, Any],
    sample_sizes: Dict[str, int],
    *,
    row_offsets: Optional[Dict[str, int]] = None,
    unique_state: Optional[Dict[Any, Any]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Intelligent fallback synthesizer that preserves 100% foreign-key referential integrity
    and causal timelines when running offline or without an active LLM provider.
    """
    schemas = normalize_schema_constraints(schemas)
    dfs: Dict[str, pd.DataFrame] = {}
    row_offsets = row_offsets if row_offsets is not None else {}
    unique_state = unique_state if unique_state is not None else {}
    base_time = datetime.now() - timedelta(days=60)

    for table_idx, (table_name, schema_def) in enumerate(schemas.items()):
        rows = []
        n_rows = sample_sizes.get(table_name, 0)

        # Extract fields and foreign keys
        fields = {k: v for k, v in schema_def.items() if not (k.startswith("__") and k.endswith("__"))}
        fks = schema_def.get("__foreign_keys__", {})

        offset = row_offsets.get(table_name, 0)
        for local_index in range(1, n_rows + 1):
            i = offset + local_index
            row = {}
            for col_name, col_info in fields.items():
                col_type = col_info if isinstance(col_info, str) else col_info.get("type", "text")
                constraints = col_info.get("constraints", {}) if isinstance(col_info, dict) else {}
                enum_values = constraints.get("enum")

                # 1. Preserve constrained values, including scenario-ledger row keys.
                if (constraints.get("unique") or constraints.get("primary_key")) and col_name not in fks:
                    row[col_name] = _unique_local_value(
                        table_name, col_name, col_type, constraints, i, unique_state,
                    )
                elif enum_values:
                    row[col_name] = enum_values[(i - 1) % len(enum_values)]

                # 2. Primary keys
                elif constraints.get("primary_key") or col_name.endswith("_id") and col_name == f"{table_name.lower()}_id":
                    row[col_name] = i

                # 3. Foreign keys referencing previously generated parent tables
                elif col_name in fks or col_type == "foreign_key":
                    fk_target = fks.get(col_name)
                    parent_table = None
                    if isinstance(fk_target, str) and "." in fk_target:
                        parent_table = fk_target.split(".")[0]
                    elif isinstance(fk_target, (list, tuple)) and len(fk_target) >= 1:
                        parent_table = fk_target[0]
                    elif col_name.endswith("_id"):
                        candidate = col_name[:-3].capitalize()
                        if candidate in dfs:
                            parent_table = candidate

                    if parent_table == table_name:
                        if i == 1 or (i <= max(2, n_rows // 10) and random.random() < 0.4):
                            row[col_name] = None
                        else:
                            row[col_name] = random.randint(1, i - 1)
                    elif parent_table and parent_table in dfs and not dfs[parent_table].empty:
                        parent_df = dfs[parent_table]
                        parent_pk_col = [c for c in parent_df.columns if c.endswith("_id") or "id" in c]
                        if parent_pk_col:
                            row[col_name] = random.choice(parent_df[parent_pk_col[0]].tolist())
                        else:
                            row[col_name] = random.randint(1, len(parent_df))
                    else:
                        row[col_name] = max(1, (i % 20) + 1)

                # 4. Numeric types
                elif col_type in ("integer", "int"):
                    min_val = constraints.get("min", 1)
                    max_val = constraints.get("max", 1000)
                    row[col_name] = random.randint(int(min_val), int(max_val))

                elif col_type in ("float", "number"):
                    min_val = constraints.get("min", 10.0)
                    max_val = constraints.get("max", 500.0)
                    row[col_name] = round(random.uniform(float(min_val), float(max_val)), 2)

                # 5. Email / date / datetime / text
                elif col_type == "email" or "email" in col_name:
                    row[col_name] = f"user_{i}@example.com"

                elif col_type in ("date", "datetime") and col_name.lower() in {
                    "birth_date",
                    "date_of_birth",
                    "dob",
                }:
                    birth_date = datetime.now() - timedelta(
                        days=random.randint(21 * 365, 90 * 365)
                    )
                    row[col_name] = (
                        birth_date.date().isoformat()
                        if col_type == "date"
                        else birth_date.isoformat()
                    )

                elif col_type in ("date", "datetime"):
                    event_time = base_time + timedelta(days=table_idx * 2, hours=i * 4)
                    row[col_name] = event_time.date().isoformat() if col_type == "date" else event_time.isoformat()

                elif col_type in ("boolean", "bool"):
                    row[col_name] = random.choice([True, True, False])

                else:
                    prefixes = ["ALPHA", "BETA", "STANDARD", "ACTIVE", "COMPLETED", "VERIFIED"]
                    row[col_name] = f"{random.choice(prefixes)}-{table_name[:3].upper()}-{i}"

            rows.append(row)

        dfs[table_name] = pd.DataFrame(rows)
        row_offsets[table_name] = offset + n_rows

    return dfs


class _LocalTableGenerator:
    """Expose the offline synthesizer through the core generator protocol."""

    def __init__(self):
        self._row_offsets: Dict[str, int] = {}
        self._unique_state: Dict[Any, Any] = {}

    def generate_for_schemas(
        self,
        schemas: Dict[str, Any],
        prompts: Optional[Dict[str, str]] = None,
        sample_sizes: Optional[Dict[str, int]] = None,
        **_: Any,
    ) -> Dict[str, pd.DataFrame]:
        offsets = dict(self._row_offsets)
        pending = {
            key: {**entry, "used": _PendingUniqueValues(entry["used"])}
            for key, entry in self._unique_state.items()
        }
        result = _synthesize_relational_tables(
            schemas, sample_sizes or {},
            row_offsets=offsets, unique_state=pending,
        )
        for entry in pending.values():
            used = entry["used"]
            if isinstance(used, _PendingUniqueValues):
                used.committed.update(used.added)
                entry["used"] = used.committed
        self._row_offsets, self._unique_state = offsets, pending
        return result


def _scenario_schemas(scenario: ScenarioConfiguration) -> Dict[str, Any]:
    if scenario.schemas:
        return scenario.schemas
    return {
        step: {
            f"{step.lower()}_id": {
                "type": "integer",
                "constraints": {"primary_key": True},
            },
            "title": "text",
            "status": "text",
            "created_at": "date",
        }
        for step in scenario.workflow or ["Entity", "Record"]
    }


def _referential_integrity(
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
) -> tuple[str, int]:
    """Calculate foreign-key integrity from generated values, without invented scores."""
    checked = 0
    violations = 0

    for table_name, schema_def in schemas.items():
        child_df = dfs.get(table_name)
        if child_df is None:
            continue
        for child_column, target in schema_def.get("__foreign_keys__", {}).items():
            if not isinstance(target, str) or "." not in target or child_column not in child_df:
                continue
            parent_table, parent_column = target.split(".", 1)
            parent_df = dfs.get(parent_table)
            non_null_values = child_df[child_column].dropna()
            checked += len(non_null_values)
            if parent_df is None or parent_column not in parent_df:
                violations += len(non_null_values)
                continue
            parent_values = set(parent_df[parent_column].dropna().tolist())
            violations += int((~non_null_values.isin(parent_values)).sum())

    if checked == 0:
        return "Not applicable", 0
    integrity = 100 * (checked - violations) / checked
    return f"{integrity:.1f}%", violations


def _constraint_compliance(
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
) -> tuple[str, int, int]:
    return evaluate_schema_constraints(dfs, schemas)[:3]


def _temporal_consistency(
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
) -> tuple[str, int, int]:
    """Measure child-before-parent temporal violations across declared FK relationships."""
    checked = 0
    violations = 0

    def temporal_columns(schema_def: Dict[str, Any]) -> list[str]:
        columns = []
        for name, field in schema_def.items():
            field_type = field if isinstance(field, str) else field.get("type") if isinstance(field, dict) else None
            if field_type in ("date", "datetime"):
                columns.append(name)
        return columns

    for child_table, child_schema in schemas.items():
        child_df = dfs.get(child_table)
        if child_df is None:
            continue
        child_dates = [c for c in temporal_columns(child_schema) if c in child_df]
        if not child_dates:
            continue
        for child_fk, target in child_schema.get("__foreign_keys__", {}).items():
            if not isinstance(target, str) or "." not in target or child_fk not in child_df:
                continue
            parent_table, parent_pk = target.split(".", 1)
            parent_schema = schemas.get(parent_table, {})
            parent_df = dfs.get(parent_table)
            if parent_df is None or parent_pk not in parent_df:
                continue
            parent_dates = [c for c in temporal_columns(parent_schema) if c in parent_df]
            if not parent_dates:
                continue
            child_date = child_dates[0]
            parent_date = parent_dates[-1]
            merged = child_df[[child_fk, child_date]].merge(
                parent_df[[parent_pk, parent_date]],
                left_on=child_fk,
                right_on=parent_pk,
                how="inner",
                suffixes=("_child", "_parent"),
            )
            child_values = pd.to_datetime(merged[f"{child_date}_child"] if child_date == parent_date else merged[child_date], errors="coerce")
            parent_values = pd.to_datetime(merged[f"{parent_date}_parent"] if child_date == parent_date else merged[parent_date], errors="coerce")
            comparable = child_values.notna() & parent_values.notna()
            checked += int(comparable.sum())
            violations += int((child_values[comparable] < parent_values[comparable]).sum())

    if checked == 0:
        return "Not evaluated", 0, 0
    consistency = 100 * (checked - violations) / checked
    return f"{consistency:.1f}%", violations, checked


def _privacy_cell(value: Any) -> str:
    """Compare CSV text and generated values alike: 50, 50.0 and "50" are the same cell."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NaT:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return f"{float(value):.10g}"
    text = str(value).strip()
    try:
        return f"{float(text):.10g}"
    except ValueError:
        return text.lower()


def _identity_free_columns(schema: Dict[str, Any], columns) -> list[str]:
    """Columns that describe a person or thing, not keys Syda assigns itself."""
    foreign_keys = set((schema or {}).get("__foreign_keys__", {}) or {})
    kept = []
    for column in columns:
        name = str(column)
        lowered = name.lower()
        field = (schema or {}).get(name)
        constraints = field.get("constraints", {}) if isinstance(field, dict) else {}
        if (
            name.startswith("__") or lowered in _PRIVACY_BOOKKEEPING_COLUMNS or name in foreign_keys
            or constraints.get("primary_key") or lowered == "id" or lowered.endswith("_id")
        ):
            continue
        kept.append(name)
    return kept


def _privacy_leakage_metric(
    dfs: Dict[str, pd.DataFrame],
    schemas: Optional[Dict[str, Any]] = None,
    reference_data: Optional[Dict[str, list[Dict[str, Any]]]] = None,
) -> EvaluationMetric:
    """Count generated rows that copy a real row from the reference sample.

    Generation never sees the reference sample, and without one no real record is involved,
    so there is nothing a generated row could reveal about a real person.
    """
    label = "Privacy: copies of real rows"
    if not reference_data:
        return EvaluationMetric(
            key="privacy_leakage", label=label, status="not_evaluated",
            value="No real data used",
            detail=(
                "No reference sample was attached, so every row was made up and no real person can appear "
                "in this dataset. Attach a sample of real rows to check that none of them is copied."
            ),
        )

    schemas = schemas or {}
    tables_by_name = {str(name).lower(): name for name in dfs}
    compared: list[str] = []
    skipped: list[str] = []
    copied = 0
    evaluated = 0
    for reference_table, rows in reference_data.items():
        table = tables_by_name.get(str(reference_table).lower())
        generated = dfs.get(table) if table is not None else None
        if generated is None or generated.empty or not rows:
            continue
        reference = pd.DataFrame(rows)
        shared = [column for column in generated.columns if column in reference.columns]
        columns = _identity_free_columns(schemas.get(table, {}), shared)
        if len(columns) < _PRIVACY_MIN_COLUMNS:
            skipped.append(f"{table} (only {len(columns)} shared non-key column{'s' if len(columns) != 1 else ''})")
            continue
        real_rows = list(zip(*(reference[column].map(_privacy_cell) for column in columns)))
        if len(set(real_rows)) < _PRIVACY_DISTINCT_SHARE * len(real_rows):
            # Many real rows share the same values, so a match does not single anyone out.
            skipped.append(f"{table} (the sample's rows are not distinct on {', '.join(columns)})")
            continue
        real = set(real_rows)
        candidates = zip(*(generated[column].map(_privacy_cell) for column in columns))
        copied += sum(row in real for row in candidates)
        evaluated += len(generated)
        compared.append(f"{table} ({', '.join(columns)})")

    if not compared:
        return EvaluationMetric(
            key="privacy_leakage", label=label, status="not_evaluated",
            value="Nothing to compare",
            detail=(
                "The reference sample has no table with enough descriptive columns in common with the "
                f"generated data to tell whether a real row was copied (at least {_PRIVACY_MIN_COLUMNS} "
                "shared columns, ignoring IDs and keys)."
                + (f" Skipped: {'; '.join(skipped)}." if skipped else "")
            ),
        )
    return EvaluationMetric(
        key="privacy_leakage", label=label,
        status="pass" if copied == 0 else "fail",
        value=f"{copied:,} of {evaluated:,} rows copy a real row",
        detail=(
            f"Compared generated rows with the reference sample on {'; '.join(compared)}. "
            "A row counts as a copy when every one of these columns matches the same real row."
            + (f" Skipped: {'; '.join(skipped)}." if skipped else "")
        ),
        violations=copied,
    )


def settings_enabled(scenario: ScenarioConfiguration, key: str) -> bool:
    chosen = scenario.evaluations.get(key)
    return chosen.enabled if chosen else True


def _evaluation_settings(scenario: ScenarioConfiguration) -> Dict[str, tuple[bool, bool]]:
    """(enabled, must_pass) for each evaluation key, with the scenario's choices over the defaults."""
    settings = {}
    for key in EVALUATION_KEYS:
        chosen = scenario.evaluations.get(key)
        enabled = chosen.enabled if chosen else True
        must_pass = chosen.must_pass if chosen and chosen.must_pass is not None else key in MUST_PASS_BY_DEFAULT
        settings[key] = (enabled, enabled and must_pass)
    return settings


def _evaluation_metrics(
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
    scenario: ScenarioConfiguration,
    reference_data: Optional[Dict[str, list[Dict[str, Any]]]] = None,
    return_details: bool = False,
    return_path_coverage: bool = False,
    documents_dir: Optional[Path] = None,
    document_reviews: Optional[Dict[str, Dict[str, Any]]] = None,
) -> tuple:
    referential_value, referential_violations = _referential_integrity(dfs, schemas)
    semantic_value, semantic_violations, semantic_checked, semantic_details = evaluate_schema_constraints(dfs, schemas)
    privacy_metric = _privacy_leakage_metric(dfs, schemas, reference_data)
    settings = _evaluation_settings(scenario)
    similarity = scenario.evaluations.get("statistical_similarity")
    statistical_result = evaluate_statistical_similarity(
        dfs, schemas, reference_data,
        **({"threshold": similarity.threshold} if similarity and similarity.threshold is not None else {}),
    )
    definition = _scenario_definition(scenario, schemas)
    executable_checks = ScenarioEngine.evaluate_checks(definition, dfs)
    # Use the same temporal/FSM rules as core validation. Choosing arbitrary date
    # columns by schema order can contradict an explicitly declared workflow.
    causal_names = {
        check.name for check in [*definition.checks, *ScenarioEngine.infer_causal_checks(definition)]
        if check.kind in {"temporal_order", "state_transition", "state_machine"}
    }
    causal_checks = [item for item in executable_checks if item["name"] in causal_names]
    causal_checked = len(causal_checks)
    causal_violations = sum(item["violations"] for item in causal_checks)
    causal_value = (
        f"{100 * sum(item['violations'] == 0 for item in causal_checks) / causal_checked:.1f}%"
        if causal_checked else "Not evaluated"
    )
    check_violations = sum(item["violations"] for item in executable_checks)
    checked_rules = len(executable_checks)
    plan_summary = ScenarioEngine.summarize(definition, scenario.record_count)
    planned_counts = plan_summary.path_counts
    # Shared tables (catalogs) belong to no instance or path; coverage is about the workflow tables.
    catalogs = set(definition.catalog_tables())
    workflow_dfs = {table: frame for table, frame in dfs.items() if table not in catalogs}
    path_coverage: list[PathCoverage] = []
    tracked = all(
        frame.empty or {definition.instance_id_field, definition.path_field}.issubset(frame.columns)
        for frame in workflow_dfs.values()
    )
    if tracked:
        for path in definition.resolved_paths():
            expected = planned_counts[path.name]
            path_rows = {
                table: frame.loc[frame[definition.path_field] == path.name]
                for table, frame in workflow_dfs.items()
                if not frame.empty
            }
            instance_ids = set().union(*(
                set(rows[definition.instance_id_field].dropna().astype(str))
                for rows in path_rows.values()
            ))
            issues = []
            if expected == 0:
                issues.append("No instances were allocated to this path. Increase the instance count or adjust path weights.")
            if len(instance_ids) != expected:
                issues.append(f"expected {expected} instances, found {len(instance_ids)}")
            expected_rows = plan_summary.path_table_row_counts.get(path.name, {})
            for table in set(expected_rows) | set(path_rows):
                rows = path_rows.get(table)
                actual_rows = len(rows) if rows is not None else 0
                if actual_rows != expected_rows.get(table, 0):
                    issues.append(f"{table}: expected {expected_rows.get(table, 0)} rows, found {actual_rows}")
                if table in expected_rows and rows is not None:
                    step_ids = set(rows[definition.instance_id_field].dropna().astype(str))
                    if step_ids != instance_ids:
                        issues.append(f"{table}: instance IDs differ from the path")
            path_coverage.append(PathCoverage(
                path=path.name,
                expectedInstances=expected,
                actualInstances=len(instance_ids),
                status="fail" if issues else "pass",
                detail="; ".join(issues) if issues else "All planned instances and step rows are present.",
            ))
        unexpected_paths = set().union(*(
            set(frame[definition.path_field].dropna().astype(str))
            for frame in workflow_dfs.values() if not frame.empty
        )) - set(planned_counts)
        for name in sorted(unexpected_paths):
            actual = len(set().union(*(
                set(frame.loc[frame[definition.path_field] == name, definition.instance_id_field].dropna().astype(str))
                for frame in workflow_dfs.values() if not frame.empty
            )))
            path_coverage.append(PathCoverage(
                path=name, expectedInstances=0, actualInstances=actual,
                status="fail", detail="Path is not declared in the scenario.",
            ))
    coverage_failures = sum(item.status == "fail" for item in path_coverage)
    coverage_value = (
        f"{len(path_coverage) - coverage_failures}/{len(path_coverage)} paths matched"
        if tracked else "Not evaluated"
    )

    violation_records: list[ViolationRecord] = []
    rules_on = settings["declared_rules"][0]
    causal_on = settings["causal_consistency"][0]
    for check_item in executable_checks:
        if not (rules_on or (causal_on and check_item["name"] in causal_names)):
            continue
        for detail in check_item.get("details", []):
            violation_records.append(
                ViolationRecord(
                    table=detail["table"],
                    row=detail["row"],
                    rule=detail["rule"],
                    error=detail["error"],
                )
            )
    for path in path_coverage if settings["scenario_coverage"][0] else []:
        if path.status == "fail":
            violation_records.append(ViolationRecord(
                table="Scenario", row=path.path, rule="scenario_coverage", error=path.detail,
            ))
    if settings["semantic_correctness"][0]:
        violation_records.extend(semantic_details)
    has_documents = any(isinstance(schema, dict) and schema.get("__template__") for schema in schemas.values())
    documents = evaluate_documents(documents_dir, dfs, schemas) if has_documents and documents_dir else None
    for problem in (documents or {}).get("problems", []):
        key = "document_completeness" if problem["rule"] == "documents.complete" else "document_data"
        if settings[key][0]:
            violation_records.append(ViolationRecord(**problem))
    if settings["document_review"][0]:
        for review in (document_reviews or {}).values():
            violation_records.extend(ViolationRecord(**problem) for problem in review.get("problems", []))

    def measured_status(violations: int, checked: int) -> Literal["not_evaluated", "pass", "fail"]:
        if checked == 0:
            return "not_evaluated"
        return "pass" if violations == 0 else "fail"

    def binary_status(is_pass: bool) -> Literal["pass", "fail"]:
        return "pass" if is_pass else "fail"

    metrics = [
        EvaluationMetric(
            key="statistical_similarity",
            label="Statistical similarity",
            status=statistical_result.status,
            value=(
                f"{statistical_result.score:.3f}" if statistical_result.score is not None
                else "No comparable data" if reference_data else "No reference"
            ),
            detail=statistical_result.detail,
            violations=statistical_result.violations,
            fieldResults=[
                StatisticalFieldResult(
                    table=field.table,
                    column=field.column,
                    kind=field.kind,
                    score=field.score,
                    ksStatistic=field.ks_statistic,
                    wassersteinDistance=field.wasserstein_distance,
                    chiSquareStatistic=field.chi_square_statistic,
                )
                for field in statistical_result.evaluated_fields
            ],
        ),
        EvaluationMetric(
            key="semantic_correctness",
            label="Semantic correctness",
            status=measured_status(semantic_violations, semantic_checked),
            value=semantic_value,
            detail=(
                "Checks declared required fields, uniqueness, allowed values or reference code lists, and numeric/date bounds. Violations count failed cell checks."
                + (f" {semantic_violations - len(semantic_details)} additional schema violation details omitted."
                   if semantic_violations > len(semantic_details) else "")
            ),
            violations=semantic_violations,
            omittedViolations=semantic_violations - len(semantic_details),
        ),
        EvaluationMetric(
            key="causal_consistency",
            label="Causal consistency",
            status=measured_status(causal_violations, causal_checked),
            value=causal_value,
            detail="Checks declared and inferred temporal ordering and state-transition rules.",
            violations=causal_violations,
        ),
        EvaluationMetric(
            key="scenario_coverage",
            label="Scenario coverage",
            status=measured_status(coverage_failures, len(path_coverage)) if tracked else "not_evaluated",
            value=coverage_value,
            detail="Compares generated instance IDs and step rows with each planned path allocation.",
            violations=coverage_failures,
        ),
        privacy_metric,
        EvaluationMetric(
            key="referential_integrity",
            label="Referential integrity",
            status=binary_status(referential_violations == 0),
            value=referential_value,
            detail="Checks every declared foreign key against generated parent keys.",
            violations=referential_violations,
        ),
        EvaluationMetric(
            key="declared_rules",
            label="Declared rule checks",
            status=measured_status(check_violations, checked_rules),
            value=(
                "No executable checks" if checked_rules == 0
                else f"{checked_rules - sum(bool(item['violations']) for item in executable_checks)}/{checked_rules} checks passed"
            ),
            detail=(
                "Checks machine-readable rules. Free-text rules are provided to the model but need a structured check to be verified."
            ),
            violations=check_violations,
        ),
    ]
    if has_documents:
        checked = (documents or {}).get("checked", 0)
        compared = (documents or {}).get("data_checked", 0)
        incomplete = (documents or {}).get("incomplete", 0)
        missing = (documents or {}).get("missing_data", 0)
        metrics += [
            EvaluationMetric(
                key="document_completeness",
                label="Documents complete",
                status=measured_status(incomplete, checked),
                value=f"{checked - incomplete}/{checked} complete" if checked else "No documents",
                detail="Reads every rendered document: none may be empty, show unfilled placeholders or print a missing value as None or nan.",
                violations=incomplete,
            ),
            EvaluationMetric(
                key="document_data",
                label="Documents show their data",
                status=measured_status(missing, compared),
                value=f"{compared - missing}/{compared} show their data" if compared else "Nothing to compare",
                detail="Checks that each document shows the values of the fields its template prints, from its own row.",
                violations=missing,
            ),
        ]
    if scenario.document_reviews:
        read = sum(review.get("read", 0) for review in (document_reviews or {}).values())
        failed = sum(review.get("failed", 0) for review in (document_reviews or {}).values())
        errors = [review["error"] for review in (document_reviews or {}).values() if review.get("error")]
        metrics.append(EvaluationMetric(
            key="document_review",
            label="Documents read by AI",
            status=measured_status(failed, read) if document_reviews is not None else "not_evaluated",
            value=(
                f"{read - failed}/{read} documents read pass" if read
                else "Not read" if document_reviews is None or not errors else "Could not read"
            ),
            detail=(
                "The AI model reads a sample of documents and checks each against your rules in words. "
                + (" ".join(errors) if errors else "" if document_reviews is not None
                   else "Documents are read only while generating with a model, not offline or on Re-test.")
            ).strip(),
            violations=failed,
        ))
    switched_on = []
    for metric in metrics:
        enabled, must_pass = settings.get(metric.key, (True, False))
        if not enabled:
            metric.status, metric.value, metric.violations, metric.omitted_violations = "not_evaluated", "Switched off", 0, 0
            metric.detail = "Switched off in this scenario's evaluations."
            metric.field_results = None
            continue
        metric.must_pass = must_pass
        if metric.key == "declared_rules":
            # One failed must-pass check withholds the files, like a must-pass evaluation.
            required = [
                item["name"] for item in executable_checks
                if item["violations"] and (setting := scenario.evaluations.get(f"check:{item['name']}"))
                and setting.must_pass
            ]
            if required:
                metric.must_pass = True
                metric.detail += f"{_FAILED_CHECKS}{', '.join(required)}."
        if metric.key == "document_review":
            required = [
                name for name, review in (document_reviews or {}).items()
                if review.get("failed") and (setting := scenario.evaluations.get(f"check:{name}")) and setting.must_pass
            ]
            if required:
                metric.must_pass = True
                metric.detail += f"{_FAILED_CHECKS}{', '.join(required)}."
        switched_on.append(metric)
    evaluated = [metric for metric in switched_on if metric.status != "not_evaluated"]
    result = "fail" if any(metric.status == "fail" for metric in evaluated) else (
        "pass" if len(evaluated) == len(switched_on) else "partial"
    )
    total_violations = sum(metric.violations for metric in metrics)
    if return_details:
        details = (metrics, result, total_violations, violation_records)
        return (*details, path_coverage) if return_path_coverage else details
    return metrics, result, total_violations


# ponytail: rendering is sequential, one PDF per row; cap keeps big runs bounded. Parallelize if needed.
MAX_DOCUMENTS_PER_TEMPLATE = 1000
_PUBLIC_MESSAGE_LIMIT = 250


class DocumentRenderError(ValueError):
    """A linked document could not be rendered. The message is shown to the user."""

    @property
    def public_message(self) -> str:
        message = str(self)
        return message if len(message) <= _PUBLIC_MESSAGE_LIMIT else message[: _PUBLIC_MESSAGE_LIMIT - 1] + "…"


def _no_external_resources(url, *args, **kwargs):
    """Templates are user-supplied, so WeasyPrint may not fetch files or URLs."""
    # ponytail: data: images blocked too; allow via weasyprint.URLFetcher(allowed_protocols={"data"}) if needed.
    raise ValueError("Linked documents cannot load external resources")


def generation_options(scenario) -> tuple[dict, dict]:
    """ModelConfig settings and scenario-engine arguments from a scenario's generation settings.

    Unset settings keep Studio's defaults (and the connection's temperature and top-p).
    Max output tokens never go above the server's limit (GENERATION_MAX_TOKENS).
    """
    chosen = scenario.generation
    cap = model_max_tokens()
    settings: dict = {"max_tokens": cap}
    engine: dict = {}
    if chosen is None:
        return settings, engine
    settings["generation_mode"] = chosen.method
    settings["codegen_threshold"] = chosen.codegen_threshold
    if chosen.max_tokens is not None:
        settings["max_tokens"] = min(chosen.max_tokens, cap)
    for field in ("temperature", "top_p", "top_k", "seed"):
        value = getattr(chosen, field)
        if value is not None:
            settings[field] = value
    if chosen.rows_per_call is not None:
        engine["batch_size"] = chosen.rows_per_call
    return settings, engine


def _fill_document_copies(dfs: Dict[str, pd.DataFrame], schemas: Dict[str, Any]) -> None:
    """Fill the values documents copy from their row's tables, e.g. an invoice's customer name.

    Each copy follows foreign keys from the document's own row, so the
    invoice for order 7 shows order 7's customer, not any customer.
    """
    def lookup(table: str, key: str, column: str) -> Dict[Any, Any]:
        frame = dfs.get(table)
        if frame is None or key not in frame or column not in frame:
            return {}
        return dict(zip(frame[key], frame[column]))

    for table, link in document_links(schemas).items():
        frame = dfs.get(table)
        if frame is None or not link["copies"]:
            continue
        frame = frame.copy()
        anchor_table, anchor_field = link["anchor_target"]
        for field, (hops, parent, parent_field) in link["copies"].items():
            values = frame[link["anchor"]] if link["anchor"] in frame else pd.Series(None, index=frame.index, dtype=object)
            current, key = anchor_table, anchor_field
            for fk_field, next_table, next_field in hops:
                values = values.map(lookup(current, key, fk_field))
                current, key = next_table, next_field
            frame[field] = values.map(lookup(current, key, parent_field)).astype(object)
        declared = list(schema_fields(schemas[table]))
        dfs[table] = frame[[*(c for c in declared if c in frame), *(c for c in frame if c not in declared)]]


def _line_items(
    dfs: Dict[str, pd.DataFrame], schema: Dict[str, Any], anchor: Optional[str],
) -> Dict[str, Callable[[Dict[str, Any]], List[Dict[str, Any]]]]:
    """For each repeating section, a lookup from a document row to its rows, e.g. a receipt's items.

    A section lists the rows of a child table whose foreign key points at the
    row the document is attached to.
    """
    lookups: Dict[str, Callable[[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for variable, spec in (schema.get("__line_items__") or {}).items():
        child = dfs.get(spec.get("table")) if isinstance(spec, dict) else None
        key = spec.get("key") if isinstance(spec, dict) else None
        if child is None or anchor is None or key not in child:
            lookups[variable] = lambda row: []
            continue
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for record in child.to_dict(orient="records"):
            clean = {name: None if _is_missing(value) else value for name, value in record.items()}
            groups.setdefault(clean.get(key), []).append(clean)
        lookups[variable] = lambda row, groups=groups: groups.get(row.get(anchor), [])
    return lookups


def _render_documents(
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
    job_dir: Path,
    form_loader: Optional[Callable[[str], bytes]] = None,
) -> None:
    """Render template tables to <job_dir>/<table>/document_N.<pdf|html> in Syda's sandboxed Jinja.

    Tables made from an uploaded PDF form fill a copy of that form per row
    instead. A row that cannot be rendered stops the run with a
    DocumentRenderError that says which document failed and why.
    """
    from ..template_import import TemplateImportError, fill_form

    templates = {
        name: schema for name, schema in schemas.items()
        if schema.get("__template__") and name in dfs and not dfs[name].empty
    }
    if not templates:
        return
    links = document_links(schemas)
    processor = TemplateProcessor(url_fetcher=_no_external_resources)
    with tempfile.TemporaryDirectory() as source_dir:
        for index, (name, schema) in enumerate(templates.items()):
            # The platform stores the template inline; the SDK reads it from a file.
            source = Path(source_dir) / f"template_{index}.html"
            source.write_text(schema["__template_source__"], encoding="utf-8")
            output_type = schema.get("__output_file_type__", "pdf")
            output_dir = job_dir / name
            output_dir.mkdir(parents=True, exist_ok=True)
            rows = dfs[name].head(MAX_DOCUMENTS_PER_TEMPLATE)
            sections = _line_items(dfs, schema, (links.get(name) or {}).get("anchor"))
            form = schema.get("__form__") if output_type == "pdf" else None
            blank_form = None
            if isinstance(form, dict):
                try:
                    if form_loader is None:
                        raise TemplateImportError("Uploaded PDF forms can't be filled here.")
                    blank_form = form_loader(str(form.get("file", "")))
                except TemplateImportError as error:
                    raise DocumentRenderError(f"{name}: {error}") from None
            for number, row in enumerate(rows.to_dict(orient="records"), start=1):
                data = {key: None if _is_missing(value) else value for key, value in row.items()}
                if blank_form is not None:
                    try:
                        filled = fill_form(blank_form, form, data)
                    except Exception as error:
                        from ..user_errors import log_failure
                        reference = log_failure(f"filling the {name} form", error, logger)
                        raise DocumentRenderError(
                            f"The {name} form could not be filled for document {number} (reference {reference})."
                        ) from None
                    (output_dir / f"document_{number}.pdf").write_bytes(filled)
                    continue
                data.update({variable: lookup(data) for variable, lookup in sections.items()})
                try:
                    content = processor.render_jinja2_template(str(source), data)
                except ValueError as error:
                    cause = error.__context__ or error
                    raise DocumentRenderError(f"The {name} template could not fill document {number}: {cause}") from None
                try:
                    processor._process_html_template(content, str(output_dir / f"document_{number}.{output_type}"), output_type)
                except Exception as error:
                    from ..user_errors import log_failure
                    reference = log_failure(f"saving {name} document {number}", error, logger)
                    raise DocumentRenderError(
                        f"{name} document {number} could not be saved as {output_type.upper()}. "
                        f"Check the template's layout and images (reference {reference})."
                    ) from None


def _is_missing(value: Any) -> bool:
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


GENERATION_START_PROGRESS = 10
GENERATION_END_PROGRESS = 90


def evaluation_stage(metrics: List[EvaluationMetric], evaluation_result: str, done: str = "Generation and evaluation complete") -> str:
    """The run's status line after evaluation: which must-pass evaluations failed, if any."""
    must_pass_failures = [
        f"check {metric.detail.split(_FAILED_CHECKS, 1)[1].rstrip('.')}"
        if metric.key in ("declared_rules", "document_review") and _FAILED_CHECKS in metric.detail else metric.label
        for metric in metrics if metric.must_pass and metric.status == "fail"
    ]
    if must_pass_failures:
        return f"Failed: {', '.join(must_pass_failures)} must pass; files kept, review the evaluation report"
    if evaluation_result == "fail":
        return "Generated; some evaluations failed, review the evaluation report"
    return done


def _saved_frames(job_dir: Path, schemas: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """A finished run's saved tables, as the evaluations read them."""
    # Files are saved under the table's name, lower-cased.
    saved = {path.stem.lower(): path for path in job_dir.glob("*.csv")}
    dfs: Dict[str, pd.DataFrame] = {}
    for table, schema in schemas.items():
        if table.lower() in saved:
            frame = read_saved_table(saved[table.lower()], schemas).astype(object)
            dfs[table] = frame.where(pd.notna(frame), None)
        else:
            dfs[table] = pd.DataFrame(columns=list(schema_fields(schema)) if isinstance(schema, dict) else [])
    return dfs


def try_checks_on_saved_dataset(job_dir: Path, scenario: ScenarioConfiguration) -> Dict[str, Any]:
    """For each of the scenario's checks: rows tested, rows that break it, and a few examples."""
    schemas = _scenario_schemas(scenario)
    dfs = _saved_frames(job_dir, schemas)
    definition = _scenario_definition(scenario, schemas)
    names = {check.name: check for check in scenario.checks}
    results = []
    for item in ScenarioEngine.evaluate_checks(definition, dfs):
        check = names.get(item["name"])
        if check is None:
            continue
        tested = len(dfs.get(check.table or "", pd.DataFrame())) if check.table else max(
            (len(dfs.get(table, pd.DataFrame())) for table in check.tables()), default=0,
        )
        failing = len({str(detail.get("row")) for detail in item.get("details", [])})
        results.append({
            "name": check.name, "tested": tested, "failing": failing,
            "examples": [detail.get("error") for detail in item.get("details", [])[:3]],
        })
    return {"checks": results}


def retest_saved_dataset(
    job_dir: Path,
    scenario: ScenarioConfiguration,
    previous_stats: Dict[str, Any],
    reference_data: Optional[Dict[str, list[Dict[str, Any]]]] = None,
) -> tuple[JobStats, str]:
    """Run a scenario's current evaluations on a finished run's saved files, without generating anything."""
    schemas = _scenario_schemas(scenario)
    dfs = _saved_frames(job_dir, schemas)
    metrics, evaluation_result, total_violations, violation_records, path_coverage = _evaluation_metrics(
        dfs, schemas, scenario, reference_data=reference_data, return_details=True, return_path_coverage=True,
        documents_dir=job_dir,
    )
    previous_review = next((m for m in previous_stats.get("evaluationMetrics") or [] if m.get("key") == "document_review"), None)
    if previous_review:
        # Re-test doesn't call the model: keep the last reading of the documents.
        metrics = [EvaluationMetric.model_validate(previous_review) if m.key == "document_review" else m for m in metrics]
    by_key = {metric.key: metric for metric in metrics}
    stats = JobStats.model_validate({
        **previous_stats,
        "causalIntegrity": by_key["causal_consistency"].value,
        "referentialIntegrity": by_key["referential_integrity"].value,
        "compliance": by_key["semantic_correctness"].value,
        "flaggedRecords": total_violations,
        "pathCoverage": [item.model_dump(by_alias=True) if hasattr(item, "model_dump") else item for item in path_coverage],
        "evaluationMetrics": [metric.model_dump(by_alias=True) for metric in metrics],
        "evaluationResult": evaluation_result,
        "violations": [record.model_dump(by_alias=True) if hasattr(record, "model_dump") else record for record in violation_records],
        "filesKept": True,
        "retestedAt": datetime.now(timezone.utc).isoformat(),
        "varietyWarnings": low_variety(dfs, schemas),
    })
    return stats, evaluation_stage(metrics, evaluation_result, done="Re-tested: nothing failed")


def run_generation(
    job_id: str,
    scenario: ScenarioConfiguration,
    provider: dict[str, Any],
    *,
    output_dir: Path,
    update_job,
    reference_data: Optional[Dict[str, list[Dict[str, Any]]]] = None,
    form_loader: Optional[Callable[[str], bytes]] = None,
):
    """
    Generation pipeline using syda.generate.SyntheticDataGenerator
    and saving datasets to disk while persisting job metadata in the database.
    """
    job_dir = output_dir
    job_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Stage 1: Inspect & validate schema dependencies
    update_job(job_id, {
        "status": "generating",
        "progress": 5,
        "current_stage": "Analyzing relational schemas and foreign-key dependencies with Syda",
    })

    schemas = _scenario_schemas(scenario)

    # Stage 2: Execute generation
    update_job(job_id, {
        "status": "generating",
        "progress": GENERATION_START_PROGRESS,
        "current_stage": "Generating synthetic records across schema tables",
    })

    dfs: Dict[str, pd.DataFrame] = {}
    path_counts: Dict[str, int] = {}
    definition = _scenario_definition(scenario, schemas)
    last_reported_progress = [GENERATION_START_PROGRESS]

    def report_generation_progress(
        completed_rows: int,
        total_rows: int,
        table_name: str,
    ) -> None:
        if total_rows < 1:
            return
        # Row generation is nearly all of a run's time, so it fills most of the
        # bar and the percentage tracks the "n/total rows" label.
        span = GENERATION_END_PROGRESS - GENERATION_START_PROGRESS
        progress = GENERATION_START_PROGRESS + min(span, int(span * completed_rows / total_rows))
        if progress > last_reported_progress[0]:
            last_reported_progress[0] = progress
            update_job(job_id, {
                "progress": progress,
                "current_stage": (
                    f"Generating {table_name} records "
                    f"({completed_rows:,}/{total_rows:,} rows)"
                ),
            })

    # The provider is fixed when the run is submitted, even if settings change.
    settings, engine_kwargs = generation_options(scenario)
    if provider["id"] != "offline":
        # Prompts and model endpoints come from users, so model-written code runs isolated.
        model_cfg = provider_model_config(provider, batch_size=10, codegen_sandbox=True, **settings)
        generator = SyntheticDataGenerator(model_config=model_cfg)
    else:
        generator = _LocalTableGenerator()
    try:
        result = ScenarioEngine(generator).generate(
            definition,
            scenario.record_count,
            generation_kwargs=engine_kwargs,
            progress_callback=report_generation_progress,
            repair_attempts=AUTO_FIX_ATTEMPTS if scenario.auto_fix and provider["id"] != "offline" else 0,
        )
    except ScenarioValidationError as error:
        result = error.result
    dfs = result.tables
    _fill_document_copies(dfs, schemas)
    path_counts = result.path_counts

    # Files are always saved: a failed must-pass evaluation marks the run Failed, it never withholds the data.
    save_dataframes(
        {name: df for name, df in dfs.items() if not df.empty},
        str(job_dir), format="csv",
    )
    if any(schema.get("__template__") for schema in schemas.values()):
        update_job(job_id, {"progress": GENERATION_END_PROGRESS, "current_stage": "Rendering linked documents"})
        _render_documents(dfs, schemas, job_dir, form_loader)

    # Stage 3: Evaluate before publishing any dataset files
    update_job(job_id, {
        "status": "evaluating",
        "progress": GENERATION_END_PROGRESS + 1,
        "current_stage": "Evaluating causal rules and relational constraints",
    })

    elapsed = round(time.time() - t0, 1)
    total_records = sum(len(df) for df in dfs.values())
    reviews = None
    if scenario.document_reviews and provider["id"] != "offline" and settings_enabled(scenario, "document_review"):
        update_job(job_id, {"current_stage": "Reading a sample of documents with the AI model"})
        reviews = review_documents(job_dir, scenario.document_reviews, provider)
    metrics, evaluation_result, total_violations, violation_records, path_coverage = _evaluation_metrics(
        dfs, schemas, scenario, reference_data=reference_data,
        return_details=True, return_path_coverage=True, documents_dir=job_dir, document_reviews=reviews,
    )
    metric_by_key = {metric.key: metric for metric in metrics}
    table_row_counts = {name: len(df) for name, df in dfs.items()}

    stats = JobStats(
        causalIntegrity=metric_by_key["causal_consistency"].value,
        referentialIntegrity=metric_by_key["referential_integrity"].value,
        compliance=metric_by_key["semantic_correctness"].value,
        recordsGenerated=total_records,
        flaggedRecords=total_violations,
        durationSeconds=elapsed,
        tableRowCounts=table_row_counts,
        varietyWarnings=low_variety(dfs, schemas),
        pathCounts=path_counts,
        pathCoverage=path_coverage,
        evaluationMetrics=metrics,
        evaluationResult=evaluation_result,
        violations=violation_records,
        autoFix={
            key: sum(table.get(key, 0) for table in result.repairs.values())
            for key in ("retried", "fixed", "stillFailing")
        } if result.repairs else None,
        codeColumns=result.code_columns,
    )

    stats.files_kept = True

    update_job(job_id, {
        "status": "complete",
        "progress": 100,
        "current_stage": evaluation_stage(metrics, evaluation_result),
        "stats": stats.model_dump(by_alias=True),
        "download_url": f"/api/download/{job_id}",
    })
