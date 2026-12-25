# Scenario engine

Syda's scenario engine generates complete business lifecycles across related tables. An `instance_count` of 100 means 100 scenario instances—not 100 rows divided among the tables. Each output row includes `scenario_instance_id` and `scenario_path`, so records from one lifecycle can be joined and inspected directly.

The engine layers on `SyntheticDataGenerator` through a plan-first architecture. `ScenarioEngine` first creates a deterministic ledger containing path assignments, row cardinality, primary and foreign keys, fixed statuses, and workflow timestamps. The existing generator then receives only the unconstrained fields and enriches the planned rows with realistic values. Each enrichment request includes the current ledger row and known records from earlier workflow steps, so generated values can remain consistent with the same scenario instance. Generated values cannot overwrite non-null ledger values.

```text
ScenarioDefinition
        ↓
ScenarioPlan ledger
        ↓
Generate unconstrained fields with per-instance context
        ↓
Join enrichment to the ledger by an internal row key
        ↓
Apply shared-field bindings
        ↓
Validate structural invariants
```

## Example

```python
from datetime import date

from syda import (
    ModelConfig,
    ScenarioDefinition,
    ScenarioEngine,
    ScenarioPath,
    ScenarioStep,
    SyntheticDataGenerator,
)

schemas = {
    "Claim": {
        "claim_id": {"type": "integer", "constraints": {"primary_key": True}},
        "claim_date": "date",
        "status": "text",
    },
    "Payment": {
        "payment_id": {"type": "integer", "constraints": {"primary_key": True}},
        "claim_id": "foreign_key",
        "payment_date": "date",
        "__foreign_keys__": {"claim_id": "Claim.claim_id"},
    },
}

scenario = ScenarioDefinition(
    name="Claim outcomes",
    schemas=schemas,
    steps=[
        ScenarioStep(name="claim", table="Claim", timestampField="claim_date"),
        ScenarioStep(name="payment", table="Payment", timestampField="payment_date"),
    ],
    paths=[
        ScenarioPath(
            name="approved",
            steps=["claim", "payment"],
            weight=0.75,
            overrides={"claim": {"status": "approved"}},
        ),
        ScenarioPath(
            name="denied",
            steps=["claim"],
            weight=0.15,
            overrides={"claim": {"status": "denied"}},
        ),
        ScenarioPath(
            name="pending",
            steps=["claim"],
            weight=0.10,
            overrides={"claim": {"status": "pending"}},
        ),
    ],
)

generator = SyntheticDataGenerator(
    model_config=ModelConfig(provider="openai", model_name="gpt-4o-mini")
)
engine = ScenarioEngine(generator)

# Planning is deterministic and does not call the model.
plan = engine.plan(
    scenario,
    instance_count=100,
    start_at=date(2026, 1, 1),
)
print(plan.path_counts)
print(plan.tables["Claim"].head())

# Large estimates use a count-only summary and do not allocate ledger rows.
summary = ScenarioEngine.summarize(scenario, instance_count=1_000_000)
print(summary.table_row_counts)

result = engine.generate(
    scenario,
    instance_count=100,
    start_at=date(2026, 1, 1),
    output_dir="generated/claims",
)

print(result.tables["Claim"].head())
```

When the batch is large enough to contain every declared path, the allocator guarantees at least one instance of each path and distributes the rest by weight. Allocation is deterministic.

## Shared context and repeated records

Use `ScenarioBinding` to copy a scenario-level value into other tables. For example, `Patient.state` can populate `Claim.patient_state` for the same lifecycle instance. Binding targets are also excluded from model generation because the engine knows they will be populated from their source.

Set `recordsPerInstance` on a step when one lifecycle needs multiple rows of that table, such as two payments or several claim lines. Foreign keys are repaired after field generation so every child points to a parent in the same scenario instance.

Add `maxRecordsPerInstance` to vary the count between instances: a step with `recordsPerInstance=1, maxRecordsPerInstance=4` gives each customer one to four orders. Counts are seeded by the scenario and step names, so the same definition always plans the same rows.

Set `repeatWith` to an earlier step's name when a step needs one row per row of that step, such as one payment per order. The engine pairs each row with the parent row at the same position in the instance, and every row of a step is dated before every row of the next step.

Invalid definitions fail before generation when a path references an unknown step, violates workflow order, or includes a child without its required parent.

## Shared catalog tables

Some tables aren't owned by one lifecycle but picked from by all of them: products, menu items, insurance plans, doctors. List them in `catalogs` with a total row count instead of making them workflow steps:

```python
from syda.scenarios import ScenarioCatalog

definition = ScenarioDefinition(
    name="Shop",
    schemas=schemas,  # customers, order_items, products
    steps=[
        ScenarioStep(name="customers", table="customers"),
        ScenarioStep(name="order_items", table="order_items", recordsPerInstance=1, maxRecordsPerInstance=3),
    ],
    catalogs=[ScenarioCatalog(table="products", rows=200)],
)
```

A catalog is made once, before the workflow, however many instances you generate: 1,000 customers still share the same 200 products. Its rows have no scenario instance or path columns. A workflow row's foreign key to a catalog picks one of its rows at random (seeded, so plans are reproducible), and one instance's rows pick different rows when they can, so a customer's three order items are three different products. Each workflow row is generated knowing the catalog row it points at, so an order item can copy its product's price.

A catalog can link only to catalogs listed before it, such as products to categories. Rules can read the catalog row a row points at: `unit_price == products.price` on `order_items` joins each item to its product. When a catalog is made in several batches, each batch is told the rows already made so it doesn't repeat them.

## Enrichment safety

The provider receives a temporary row key with every row context and must return that key with the generated fields. The engine joins enrichment by key rather than response position, and every expected key must end up exactly once: a repeated or unknown key is dropped, and rows the model skipped are asked for again once. In a table whose text is reused across many rows (code-gen), rows still missing after that take another row's text; otherwise the request fails and is retried. The temporary key is removed from final output.

## Ready-made columns

A field that names a [ready-made generator](deep_dive/ready_made_generators.md) (`"generator": "person.email"`, `"us_address.city"`, `"address.postcode"`, `"npi.number"`) is filled from real reference data before the model is asked for the rest of the table, and the model sees each row's ready-made values in its context, so free text matches them. A value the ledger or a path sets for such a field (a path's state) is kept, and the rest of the group agrees with it. An `enum` on a state or country column limits the places drawn.

Generation proceeds in workflow order. A later step can therefore use both deterministic ledger values and generated values from earlier steps as context. Context is split using the configured generation `batch_size` to keep requests bounded. Without one, a request asks for up to 50 rows and at most about 1,000 values, so a table of 100 fields gets 10 rows per request. Records from other tables in a row's context show at most 15 of their fields: keys, fields that checks and paths name, dates and coded values first.

After enrichment, the engine verifies row counts, ledger-owned values, primary-key uniqueness, same-instance foreign keys, bindings, path membership, and timestamp order before returning or saving output.

Scenario models reject unknown configuration fields. Paths cannot be empty or repeat a step, timestamp offsets must increase with workflow order, and a binding source must appear before its targets on every applicable path. Bindings with multi-row sources are rejected as ambiguous; model those with an explicit aggregation or selection step instead.

Primary keys, referenced parent identities, child foreign keys, and workflow
timestamps are owned by the structural ledger. Fixed step values, path overrides,
and binding targets cannot write to those fields. Referenced parent identities must
also remain non-null and globally unique so every child foreign key identifies
exactly one parent row in the same scenario instance.

## Code-gen for large scenario tables

The generator's `generation_mode` applies to scenarios too. In `auto` mode a scenario table with more rows than `codegen_threshold` (default 500) uses model-written code; `codegen` uses code for every table; `direct` never does.

For such a table the model writes a Python function per column it can fill with code (codes, numbers, dates, enums), up to 50 columns per request. Each function receives the row, which already holds what the engine knows about it: the row's own ledger values (keys, state, timestamps, path overrides), `scenario_path`, and fields of the records it links to as `<table>.<field>` (for example `row["Patient.age"]`). So a denied claim can get an amount of 0 and a paid one a real amount. The functions then run over every row, in the code-gen sandbox when `codegen_sandbox` is on.

Free-text columns (notes, descriptions), `force_llm` columns and columns whose code fails, returns nothing, or returns a value outside its enum go to the model in batches, with the code's values added to each row's context so the text matches. For a table of more than 200 rows the model writes them for 200 rows, spread over every path and status, and each other row gets the text of a row with the same path and status. So the number of model calls doesn't grow with the row count: 500 and 500,000 rows cost about the same. If no code works at all, a table of up to 200 rows is generated row by row and a larger one stops with `CodeGenerationFailed`. With `repair_attempts`, a code-made table with more than 200 rows breaking checks gets its code written again with those checks in the request. Use `generation_mode="direct"` when every row needs its own text. `ScenarioGenerationResult.code_columns` lists, per table, the columns code made.

```python
generator = SyntheticDataGenerator(model_config=ModelConfig(
    generation_mode="auto", codegen_threshold=500, codegen_sandbox=True,
))
result = ScenarioEngine(generator).generate(definition, instance_count=5_000)
result.code_columns  # {"Claim": ["amount", "procedure_code"], "Patient": ["age"]}
```

## Causal validation and rejected datasets

Declare executable checks in `ScenarioDefinition.checks`. Free-text `rules` provide
generation context; they are not a substitute for executable checks. Use explicit
paths and overrides when you need specific branch outcomes and rates.

- `allowed_values` checks a field against its configured values.
- `temporal_order` checks a `before`/`after` pair or a `chain`. Comparisons within
  one table apply to each record independently. Across tables, ordering applies
  within each scenario instance: the earlier step's maximum timestamp must not
  exceed the later step's minimum. Set `strict=True` to forbid equal timestamps.
- `absence_by_value` forbids a table's records for instances matching the source
  value, including Boolean and numeric values.
- `state_machine` / `state_transition` validate declared transitions. Use
  `previous_field` for row-level transitions, or `order_by` for a status history
  grouped by scenario instance. Histories check their declared initial and
  terminal states. If `order_by` is omitted, the step's timestamp field is used
  when available, otherwise the input row order is used.
- `semantic_invariant` checks an expression or a condition/assertion pair;
  `custom_rule` checks an expression. Expressions use a restricted interpreter,
  not Python `eval`. Evaluation errors are violations, not successful checks.

- `sum_matches` checks that a number equals the sum of a field over the rows linked
  to it: `ScenarioCheck(name="billed_adds_up", kind="sum_matches",
  total="Claim.total_billed", parts="ClaimLine.billed_amount")`. The `parts` table
  must have a foreign key to the `total` table. Generation makes it true: each total
  is set to the sum of its rows as soon as those rows exist, and numbers that a rule
  calculates from it follow (`balance == total_billed - paid`). Where the total is
  fixed (a path value) or the new one breaks another check or its `min`/`max`, the
  rows are scaled to add up to the total instead. Totals of totals work too. A row
  with nothing linked to it passes and keeps its total.

Expressions compare decimal numbers with a tolerance of one millionth, so
`total == subtotal + tax` isn't broken by float rounding.

Malformed non-null timestamps are violations. Temporal comparisons skip null timestamps. When a timestamp must be present,
declare an additional custom rule such as `not is_none(submitted_at)`. Missing
tables or columns in declared checks are reported as violations. A table omitted
by a path remains an empty frame with its schema columns, so an intentionally
absent step does not require invented records.

Generation runs causal validation automatically after enrichment and structural
validation. Failed checks raise `ScenarioValidationError` **before saving output**:

```python
from syda.scenarios import ScenarioValidationError

try:
    result = engine.generate(scenario, instance_count=200, output_dir="output")
except ScenarioValidationError as error:
    for violation in error.violations:
        print(violation.table, violation.row, violation.rule, violation.error)
```

`error.result` contains the rejected tables for diagnostics; it is not an accepted
dataset. To inspect existing data without generating or exporting anything, use
`ScenarioEngine.validate_causal_workflow(definition, tables)` to obtain check
results and structured violations.

The platform reports every evaluation and always keeps the generated files. A
failed **must-pass** evaluation marks the run **Failed**; any other failure marks
it "Needs review". By default referential integrity and scenario coverage must
pass; the others only report. A scenario's `evaluations` setting changes this per
evaluation key, e.g. `{"declared_rules": {"mustPass": true}, "privacy_leakage":
{"enabled": false}}`. Each metric in job stats carries `mustPass`, and
`filesKept` is true for runs that saved their files (runs from before this change
withheld them when a must-pass evaluation failed). The JSON/HTML report is at
`/api/evaluation/{job_id}/report`, and the run's Evaluation tab shows the rule,
table, instance, and reason.

The platform also verifies scenario path coverage against the deterministic plan.
`pathCounts` remains the planned allocation; `pathCoverage` in job stats and the
evaluation report lists each path's expected and observed instance counts, status,
and any missing or extra step rows. The observed counts come from generated
`scenario_instance_id` and `scenario_path` values. A mismatch fails this
must-pass evaluation and appears in the violation report. Every declared path needs at least one
instance. If a path was allocated zero instances, increase the batch size or
adjust the path weights. Runs without tracking fields report path coverage as
`not_evaluated`.

The privacy check looks for generated rows that copy a real row. Generation never
sees the reference sample, and without one every row is made up, so the check
reports "No real data used" and is not evaluated. With a reference sample, each
reference table is compared with the generated table of the same name on the
columns they share, ignoring IDs, keys and Syda's tracking columns. A generated
row counts as a copy when all of those columns match the same real row (values
are compared as text, numbers by value). The comparison needs at least three
shared columns, and the sample's rows must be at least 90% distinct on them;
otherwise a match would not single out anyone and the table is skipped.

### Schema semantic checks in the platform

The platform's semantic correctness metric audits the generated values against
declared field constraints before publishing dataset files:

- `not_null: true` or `nullable: false` rejects null values. Primary keys are
  also required and unique.
- `unique: true` flags every row sharing a non-null duplicate value. Nullable
  unique fields may contain multiple nulls. Numeric, boolean, and temporal
  values are compared in their declared type: integer `"01"` and `1` are
  duplicates, as are equivalent timestamps with different UTC offsets.
- `enum` restricts non-null values to the supplied list. Use it for allowed
  statuses or a bounded reference code list, for example:

```yaml
diagnosis_code_icd10:
  type: text
  constraints:
    not_null: true
    enum: ["E11.9", "I10"]
```

- `min` and `max` check numeric or date/datetime bounds, including their
  endpoints. Non-null values that cannot be parsed for their field type fail
  each declared bound. Datetimes are compared in UTC; date fields compare days.

The example list is a small test fixture; Syda does not supply or verify a
complete official medical code catalog. Callers supply the reference values.
Nested `constraints` override equivalent field-level shorthand declarations.
Boolean constraints accept standard boolean representations, such as `true`,
`"true"`, and `1`, and are normalized consistently for generation and evaluation.
Invalid boolean values, malformed or empty enum lists, invalid bounds, and
reversed bounds are rejected before a generation job is created.
Numeric enum lists are canonicalized and deduplicated using their field type.
Integer bounds retain exact integer precision, including values above `2**53`.
Fractional integer bounds are rounded inward (`min: 1.2`, `max: 3.8` becomes
`2..3`); a range containing no integer is rejected. Declared `decimals` must
normalize to an integer from 0 through 324. Canonical bounds and precision are
passed to generation so accepted numeric strings do not cause conversion errors.
Empty branch tables are handled by scenario coverage; a missing constrained
column in a populated table fails semantic evaluation.

Violations appear in existing JSON/HTML reports and the Evaluation tab with the
table, instance (or row index), field, and constraint, such as
`schema.diagnosis_code_icd10.enum`. Counts represent failed cell checks, so a
single row can contribute multiple violations. Evaluation never modifies data.
Schema diagnostics are limited to the first 1,000 entries across all fields.
The semantic metric keeps the exact violation total and includes
`omittedViolations` and explanatory text when more diagnostics were omitted.

Offline generation keeps counters and unique value pools on each generator
instance, scoped by table and field, across scenario enrichment batches.
Separate runs start with fresh state. Failed calls do not consume values or
advance counters. Unique numeric and enum pools fail with an exhaustion error
when no distinct values remain; they never wrap around and reuse earlier values.
Floating pools respect an explicit decimal precision, or choose precision from
the bounds when none is specified. Offline unique allocation supports numeric,
boolean, text, and email fields; unsupported unique field types produce an
explicit error. The final evaluation gate still checks provider output before
any dataset files are published.

Built-in previews, JSON downloads, database exports, and dataset queries read
CSV floats with round-trip precision so distinct validated values remain
distinct. When reading CSV files directly with pandas, use
`pd.read_csv(path, float_precision="round_trip")` to preserve the same values.

### Integrated synthetic claims check

The integration test submits a natural-language claims request to the scenario
agent using a deterministic test model. It saves and edits the resulting draft,
validates the schema, estimates cost, and runs the offline worker with a
synthetic reference sample. It verifies the persisted JSON and HTML reports
and checks the dataset download gate.

| Case | Paid / denied / review instances | Result |
| --- | --- | --- |
| Positive payments | 6 / 3 / 3 | Passed all seven metrics and produced 30 downloadable rows. |
| Zero payments | 6 / 3 / 3 | Failed schema semantics and the positive-payment rule. The report retained both violations. |
| One-instance batch | 1 / 0 / 0 | Failed scenario coverage and the privacy threshold. The two absent paths were recorded as failures. |

Run the three cases from the repository root with:

```sh
uv run --project platform/backend --extra test pytest -q -o addopts= \
  platform/backend/tests/test_generation_api.py -k claims_evaluation
```
