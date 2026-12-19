"""Shared translation and validation of platform scenario drafts."""

import re
from typing import Any, Dict, List

from pydantic import ValidationError
from syda.scenarios import ScenarioCatalog, ScenarioDefinition, ScenarioPath, ScenarioStep
from syda.scenarios._utils import _foreign_keys

from .document_templates import ancestry, field_type, primary_key, schema_fields, template_problems
from .models.scenario import ScenarioConfiguration
from .services.schema_evaluation import normalize_schema_constraints


def document_links(schemas: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """How each document table reaches the values it shows from other tables.

    A document is attached to one row of a data table (its "anchor" foreign
    key, e.g. Invoice.order_id -> Order.order_id). Other __foreign_keys__
    entries copy a value from that row or from a table it links to, e.g.
    Invoice.customer_name -> Customer.name through Order.customer_id. Copies
    are looked up after generation by following those links; the scenario
    engine would otherwise treat Customer.name as a key column and replace
    every name with an identifier.

    Returns {table: {"anchor": field, "copies": {field: (hops, table, field)}}}
    where hops are the (fk_field, parent_table, parent_field) steps from the
    anchor's table.
    """
    links: Dict[str, Dict[str, Any]] = {}
    for table, schema in schemas.items():
        if not schema.get("__template__"):
            continue
        declared = _foreign_keys(schema)
        fields = schema_fields(schema)
        keys = {
            field: target for field, target in declared.items()
            if target[0] in schemas and not schemas[target[0]].get("__template__")
            and (target[1] == primary_key(target[0], schemas[target[0]]) or field_type(fields.get(field)) == "foreign_key")
        }
        if not keys:
            continue
        reach = {field: {name: path for name, _, path in ancestry(schemas, target[0])} for field, target in keys.items()}
        anchor = max(keys, key=lambda field: len(reach[field]))
        anchor_table, anchor_field = keys[anchor]
        copies: Dict[str, Any] = {}
        for field, (parent, parent_field) in declared.items():
            if field == anchor:
                continue
            if parent in reach[anchor]:
                copies[field] = (reach[anchor][parent], parent, parent_field)
            elif field not in keys:
                raise ValueError(
                    f"Document table '{table}' shows {parent}.{parent_field}, but {parent} is not "
                    f"{anchor_table} or a table {anchor_table} links to."
                )
        links[table] = {"anchor": anchor, "anchor_target": (anchor_table, anchor_field), "copies": copies}
    return links


def engine_schemas(schemas: Dict[str, Any], links: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Schemas for the scenario engine: copied document fields are filled in afterwards."""
    result = dict(schemas)
    for table, link in links.items():
        copies = link["copies"]
        if not copies:
            continue
        schema = {name: value for name, value in schemas[table].items() if name not in copies}
        declared = schema.get("__foreign_keys__")
        if isinstance(declared, dict):
            schema["__foreign_keys__"] = {field: target for field, target in declared.items() if field not in copies}
        result[table] = schema
    return result


def _is_detail_table(table: str, schema: Dict[str, Any]) -> bool:
    """Whether a table holds the lines of one it links to: ClaimLine of Claim, order_items of Orders."""
    def plain(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    for parent, _ in _foreign_keys(schema).values():
        stem = plain(parent)
        for start in {stem, stem.removesuffix("s")}:
            if start and re.fullmatch(re.escape(start) + r"s?(line|item|lineitem|detail|entry|entrie)s?", plain(table)):
                return True
    return False


def scenario_definition(
    scenario: ScenarioConfiguration,
    schemas: Dict[str, Any],
) -> ScenarioDefinition:
    """Translate the platform configuration into the reusable core model."""
    schemas = normalize_schema_constraints(schemas)
    for table, schema in schemas.items():
        if not schema.get("__template__"):
            continue
        # The table name becomes the document folder in the job output.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", table):
            raise ValueError(f"Document table '{table}' may only use letters, digits, '_' and '-'.")
        if schema.get("__output_file_type__", "pdf") not in ("pdf", "html"):
            raise ValueError(f"Document table '{table}' must output 'pdf' or 'html'.")
        problems = template_problems(table, schema)
        if problems:
            raise ValueError(" ".join(problems))
        form = schema.get("__form__")
        if form is not None and not (
            isinstance(form, dict)
            and re.fullmatch(r"[0-9a-f]{64}", str(form.get("file", "")))
            and isinstance(form.get("fields"), dict)
        ):
            raise ValueError(f"Document table '{table}' has an invalid uploaded form; upload the form again.")
        sections = schema.get("__line_items__") or {}
        if not isinstance(sections, dict):
            raise ValueError(f"Document table '{table}' has invalid repeating rows.")
        for spec in sections.values():
            source = spec.get("table") if isinstance(spec, dict) else None
            if source not in schemas or spec.get("key") not in schemas[source]:
                raise ValueError(f"Document table '{table}' lists rows from '{source}', which isn't a table with that link.")
    schemas = engine_schemas(schemas, document_links(schemas))
    shared = shared_table_order(scenario.shared_tables, schemas)
    ordered_tables = [table for table in scenario.workflow if table in schemas and table not in shared]
    ordered_tables.extend(table for table in schemas if table not in ordered_tables and table not in shared)

    unknown = sorted(set(scenario.rows_per_instance) - set(ordered_tables) - set(shared))
    for path in scenario.paths:
        unknown = sorted(set(unknown) | (set(path.rows_per_instance) - set(ordered_tables) - set(shared)))
    if unknown:
        raise ValueError(f"Rows per step are set for steps that aren't tables: {', '.join(unknown)}.")
    # A table repeats when any path can give an instance more than one row of it.
    path_repeating = {
        table
        for path in scenario.paths
        for table, row_range in path.rows_per_instance.items()
        if table not in shared and max(row_range.min, row_range.max or 0) > 1
    }
    repeating: set[str] = set()
    # Dates named by date-order checks, by table: {"Claim": {"claim_date"}}.
    ordered_dates: Dict[str, set[str]] = {}
    for check in scenario.checks:
        if check.kind != "temporal_order":
            continue
        for reference in [*(check.chain or []), check.before, check.after]:
            if reference and "." in reference:
                reference_table, reference_field = reference.split(".", 1)
                ordered_dates.setdefault(reference_table, set()).add(reference_field)
            elif reference and check.table:
                ordered_dates.setdefault(check.table, set()).add(reference)
    # Pairs of tables a date-order check puts in this order: ("ClaimLine", "Claim").
    table_order = {
        (earlier.split(".", 1)[0], later.split(".", 1)[0])
        for check in scenario.checks if check.kind == "temporal_order"
        for references in [[item for item in (check.chain or [check.before, check.after]) if item and "." in item]]
        for position, earlier in enumerate(references) for later in references[position + 1:]
    }

    steps = []
    for index, table in enumerate(ordered_tables):
        row_range = scenario.rows_per_instance.get(table)
        counts: Dict[str, Any] = {}
        if row_range is not None:
            counts["recordsPerInstance"] = row_range.min
            if row_range.max is not None and row_range.max != row_range.min:
                counts["maxRecordsPerInstance"] = row_range.max
            if max(row_range.min, row_range.max or 0) > 1:
                repeating.add(table)
        elif table in path_repeating:
            repeating.add(table)
        else:
            # A child of a repeating table gets one row per parent row, e.g.
            # one payment per order. The nearest such parent in the workflow wins.
            parents = {parent for parent, _ in _foreign_keys(schemas[table]).values()}
            parent = next(
                (earlier for earlier in reversed(ordered_tables[:index]) if earlier in parents and earlier in repeating),
                None,
            )
            if parent is not None:
                counts["repeatWith"] = parent
                repeating.add(table)
        non_event_dates = {"birth_date", "date_of_birth", "dob"}
        # A date copied from a parent (e.g. an invoice's order_date) is the
        # parent's event time, not this step's, so it can't order the step.
        copied_fields = set(_foreign_keys(schemas[table]))
        event_dates = [
            field
            for field, definition in schemas[table].items()
            if not field.startswith("__")
            and field not in copied_fields
            and field.lower() not in non_event_dates
            and (
                definition.lower()
                if isinstance(definition, str)
                else str(definition.get("type", "")).lower()
            )
            in ("date", "datetime")
        ]
        # A table with several dates is timed by the one its date-order checks
        # name (e.g. claim_date, not service_date), so the plan keeps those checks.
        ordered = ordered_dates.get(table, set())
        timestamp_field = next(
            (field for field in event_dates if field in ordered),
            event_dates[0] if event_dates else None,
        )
        # Lines of a claim or items of an order aren't later events: their dates belong to the
        # parent's, so the plan leaves them to the generator unless a check names one. A check that
        # puts them before a date of the parent leaves them too: the plan would time them after it.
        parents = {parent for parent, _ in _foreign_keys(schemas[table]).values()}
        before_parent = any((table, parent) in table_order for parent in parents)
        if (timestamp_field not in ordered or before_parent) and _is_detail_table(table, schemas[table]):
            timestamp_field = None
        steps.append(
            ScenarioStep(
                name=table,
                table=table,
                timestampField=timestamp_field,
                timeOffsetDays=index,
                **counts,
            )
        )

    return ScenarioDefinition(
        name=scenario.title,
        description=scenario.description,
        secondaryMetric=scenario.secondary_metric.model_dump(),
        rules=scenario.rules,
        checks=scenario.checks,
        schemas=schemas,
        steps=steps,
        paths=[
            ScenarioPath(
                name=path.name,
                # A table made shared after the path was written isn't a step any more.
                steps=[step for step in path.steps if step not in shared],
                weight=path.weight,
                overrides={step: values for step, values in path.overrides.items() if step not in shared},
                recordsPerInstance={
                    table: {"min": row_range.min, "max": row_range.max}
                    for table, row_range in path.rows_per_instance.items()
                    if table not in shared
                },
            )
            for path in scenario.paths
        ],
        catalogs=[ScenarioCatalog(table=table, rows=scenario.shared_tables[table]) for table in shared],
    )


def shared_table_order(shared_tables: Dict[str, int], schemas: Dict[str, Any]) -> List[str]:
    """Shared tables in the order they can be made: a table after the shared tables it links to."""
    unknown = sorted(table for table in shared_tables if table not in schemas)
    if unknown:
        raise ValueError(f"Shared table '{unknown[0]}' isn't in the schemas.")
    remaining = list(shared_tables)
    ordered: List[str] = []
    while remaining:
        ready = [
            table for table in remaining
            if all(parent in ordered or parent not in shared_tables for parent, _ in _foreign_keys(schemas[table]).values())
        ]
        if not ready:
            # A loop between shared tables; keep the given order and let validation name it.
            ordered.extend(remaining)
            break
        ordered.extend(ready)
        remaining = [table for table in remaining if table not in ready]
    return ordered


def scenario_validation_message(error: Exception) -> str:
    """Return actionable validation messages without dumping the scenario payload."""
    if isinstance(error, ValidationError):
        return " ".join(item["msg"].removeprefix("Value error, ") for item in error.errors())
    return str(error)
