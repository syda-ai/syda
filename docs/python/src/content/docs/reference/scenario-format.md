---
title: Scenario format
description: Every field of a Syda scenario definition, its steps, paths, catalogs, bindings and checks, with the rules a valid scenario must follow.
---

A scenario is a `ScenarioDefinition`. You can build it in Python or load it from YAML or JSON. This page lists every field. For a walkthrough, see [Scenarios](../../guides/scenarios/).

## Load a scenario from a file

Field names work in camelCase (as below) or snake_case.

```yaml title="shop.yml"
name: Shop orders
description: Customers order products from one shared catalog.
rules:
  - Prices are in USD.
schemas:
  products:
    product_id: {type: integer, constraints: {primary_key: true}}
    name: text
    price: {type: float, constraints: {min: 1, max: 500}}
  customers:
    customer_id: {type: integer, constraints: {primary_key: true}}
    full_name: {type: text, generator: person.full_name}
    state: {type: text, generator: us_address.state}
  orders:
    order_id: {type: integer, constraints: {primary_key: true}}
    customer_id: {type: foreign_key, references: customers.customer_id}
    ordered_at: datetime
    status: {type: text, constraints: {enum: [placed, shipped, cancelled]}}
    total: float
    ship_state: text
  order_items:
    item_id: {type: integer, constraints: {primary_key: true}}
    order_id: {type: foreign_key, references: orders.order_id}
    product_id: {type: foreign_key, references: products.product_id}
    quantity: {type: integer, constraints: {min: 1, max: 5}}
    line_total: float
steps:
  - {name: customer, table: customers}
  - {name: order, table: orders, timestampField: ordered_at, recordsPerInstance: 1, maxRecordsPerInstance: 3}
  - {name: item, table: order_items, recordsPerInstance: 1, maxRecordsPerInstance: 4}
catalogs:
  - {table: products, rows: 50}
paths:
  - {name: regular, steps: [customer, order, item], weight: 3}
  - name: bulk
    steps: [customer, order, item]
    weight: 1
    recordsPerInstance: {order: {min: 5, max: 8}}
bindings:
  - {name: ship_to_home, source: customers.state, targets: [orders.ship_state]}
checks:
  - {name: total_adds_up, kind: sum_matches, total: orders.total, parts: order_items.line_total}
```

```python
import yaml
from syda import ScenarioDefinition

with open("shop.yml") as f:
    scenario = ScenarioDefinition.model_validate(yaml.safe_load(f))
```

Unknown fields are rejected, so a misspelled key fails at once. `scenario.model_dump()` turns a definition back into a dict (with camelCase keys).

## ScenarioDefinition

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `name` | text | required | Scenario name. Also the prefix of instance IDs (`shop-orders-000001`) and the seed for planned counts and times. |
| `description` | text | `""` | Context given to the model. |
| `secondaryMetric` | mapping | `{}` | A target given to the model as context, such as `{"label": "Denial rate", "value": "20%"}`. Only `label` and `value` are read. |
| `rules` | list of text | `[]` | Plain-language rules given to the model. Not checked. |
| `checks` | list of [checks](#checks) | `[]` | Rules Syda checks after generation. |
| `schemas` | mapping | required | Table name → [schema](../../guides/schemas/). |
| `steps` | list of [steps](#steps) | required | At least one. In workflow order. |
| `paths` | list of [paths](#paths) | `[]` | Routes through the steps. |
| `bindings` | list of [bindings](#bindings) | `[]` | Values copied between tables. |
| `catalogs` | list of [catalogs](#catalogs) | `[]` | Shared tables made once. |
| `instanceIdField` | text | `scenario_instance_id` | Name of the instance ID column added to every step table. |
| `pathField` | text | `scenario_path` | Name of the path column added to every step table. |

## Steps

`ScenarioStep`: one table-producing step.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `name` | text | required | Unique step name. |
| `table` | text | required | A key in `schemas`. Each table belongs to one step only. |
| `recordsPerInstance` | integer ≥ 1 | `1` | Rows per instance, or the minimum when `maxRecordsPerInstance` is set. |
| `maxRecordsPerInstance` | integer | none | Upper bound. Each instance gets a seeded count between the two. |
| `repeatWith` | step name | none | One row for every row of that earlier step in the same instance. Can't be combined with counts. |
| `timestampField` | column name | none | A column the plan fills with ordered times. Must exist in the table. |
| `timeOffsetDays` | integer | the step's position, counting from 0 | Days after the instance start, before each instance's own pace (1 to 3 times) is applied. |
| `values` | mapping | `{}` | Fixed values for every row of the step. |

## Paths

`ScenarioPath`: a weighted route through the steps.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `name` | text | required | Unique. Written to the path column of every row. |
| `steps` | list of step names | required | At least one, in workflow order, no repeats, including each step's parent step. |
| `weight` | number > 0 | `1.0` | Relative share of instances. |
| `overrides` | mapping | `{}` | Step name → values for this path, such as `{"claim": {"status": "denied"}}`. |
| `recordsPerInstance` | mapping | `{}` | Step name → `{min}` or `{min, max}` row counts for this path. Not for steps that use `repeatWith`. |

Counts are exact: each path gets its weighted share of instances, rounded so the total matches. When there are at least as many instances as paths, every path gets at least one.

Without `paths`, every instance takes one path named `default` through all steps. If there are no paths but there are `absence_by_value` checks, Syda makes two paths instead: `approved` with all steps (80%), and one named after the check's `value` without the absent tables and their children (20%, or the percentage in `secondaryMetric.value`).

## Catalogs

`ScenarioCatalog`: a table made once for the whole dataset.

| Field | Type | Meaning |
|-------|------|---------|
| `table` | text | A key in `schemas`, not used by any step. |
| `rows` | 1 to 100,000 | Total rows. |

Catalogs are made before the steps, in the order listed. A catalog can link only to catalogs listed before it. Catalog rows have no instance or path columns.

## Bindings

`ScenarioBinding`: copy one value to other columns in the same instance.

| Field | Type | Meaning |
|-------|------|---------|
| `name` | text | Unique. Used in error messages. |
| `source` | `table.column` | The value to copy. Its step must have one row per instance. |
| `targets` | list of `table.column` | Where to copy it. Each must be in a step table at or after the source's step, and every path with the target's step must also have the source's step. A column can be the target of one binding only. |

## Checks

`ScenarioCheck` lives in `syda.scenarios`:

```python
from syda.scenarios import ScenarioCheck
```

Every check has a unique `name` and a `kind`. The other fields depend on the kind:

| Kind | Required fields | Optional | Passes when |
|------|-----------------|----------|-------------|
| `allowed_values` | `table`, `field`, `values` | | Every value of the column is in `values`. |
| `temporal_order` | `before` and `after` as `table.column`, or `chain` (two or more) | `strict` | Each `before` time is not later than its `after` time (earlier, with `strict: true`). In one table, row by row; across tables, per instance: the latest earlier time is not after the earliest later time. |
| `absence_by_value` | `source` as `table.column`, `absent_table` | `value` | No `absent_table` rows exist for instances whose `source` equals `value`. |
| `state_transition` (or `state_machine`) | `table`, `field`, `transitions` | `initial_states`, `terminal_states`, `previous_field`, `order_by` | Each change of state is allowed by `transitions` (state → list of next states). Use `previous_field` for a row's own previous state, or `order_by` for a status history per instance. |
| `semantic_invariant` | `table`, and `expression` or both `condition` and `assertion` | | The expression is true, or wherever `condition` is true, so is `assertion`. |
| `custom_rule` | `table`, `expression` | | The expression is true for every row. |
| `sum_matches` | `total` as `table.column` or a formula; `parts` as `table.column` or a formula | `aggregate`, `where`, `compare`, `weight`, `empty` | Each total equals the sum of `parts` over the rows that link to it. When the rows have no amount column, `parts` is a formula over that one table's columns: numbers, `+ - * /`, brackets and `x if condition else y`, such as `OrderItem.quantity * OrderItem.unit_price` or `Txn.amount if Txn.kind == 'credit' else -Txn.amount`. `aggregate` is `sum` (the default), `count`, `min`, `max` or `avg`; a count's `parts` is the table whose rows it counts, such as `OrderItem`. `where` keeps only the rows meeting a condition on their own columns (`ClaimLine.status != 'denied'`; `== != < <= > >=`, `in`, `not in`, `is None`, `and`, `or`, `not`). `compare` is `==` (the default), `<=` or `>=` when the total is a limit rather than equal to the roll-up. `weight` makes an average weighted, such as `Enrollment.credits` for a GPA. `total` can be a formula over the parent's own columns when the roll-up is only part of it, such as `Account.current_balance - Account.opening_balance`; generation sets its first column. The parts table needs a foreign key to the total's table. Generation makes this true by setting each total from its rows; a limit keeps a total that's already within it. A parent with no rows sums and counts to 0; its lowest, highest and average aren't checked unless `empty` gives the value it takes then, such as `0`. |

```yaml
checks:
  - {name: status_values, kind: allowed_values, table: Claim, field: status, values: [approved, denied, pending]}
  - {name: paid_after_claim, kind: temporal_order, before: Claim.claim_date, after: Payment.payment_date}
  - {name: steps_in_order, kind: temporal_order, chain: [Claim.claim_date, Review.reviewed_at, Payment.payment_date]}
  - {name: no_payment_when_denied, kind: absence_by_value, source: Claim.status, value: denied, absent_table: Payment}
  - name: status_flow
    kind: state_transition
    table: ClaimHistory
    field: status
    order_by: changed_at
    transitions: {submitted: [in_review], in_review: [approved, denied], approved: [], denied: []}
    initial_states: [submitted]
    terminal_states: [approved, denied]
  - {name: paid_has_amount, kind: semantic_invariant, table: Claim, condition: "status == 'approved'", assertion: "amount > 0"}
  - {name: balance, kind: custom_rule, table: Claim, expression: "balance == total_billed - paid"}
  - {name: billed_adds_up, kind: sum_matches, total: Claim.total_billed, parts: ClaimLine.billed_amount}
  - {name: charges_add_up, kind: sum_matches, total: Claim.total_charge, parts: "ClaimLine.units * ClaimLine.unit_charge"}
  - {name: line_count, kind: sum_matches, total: Claim.line_count, parts: ClaimLine, aggregate: count}
  - {name: paid_within_allowed, kind: sum_matches, total: Claim.total_paid, parts: ClaimLine.allowed_amount,
     where: "ClaimLine.status != 'denied'", compare: "<="}
  - {name: balance, kind: sum_matches, total: Account.balance, parts: "Txn.amount if Txn.kind == 'credit' else -Txn.amount"}
  - {name: worst_grade, kind: sum_matches, total: Subject.worst_severity, parts: AdverseEvent.grade, aggregate: max, empty: 0}
  - {name: gpa, kind: sum_matches, total: Student.gpa, parts: Enrollment.grade_points, aggregate: avg, weight: Enrollment.credits}
  - {name: balance_reconciles, kind: sum_matches, total: "Account.current_balance - Account.opening_balance",
     parts: "Txn.amount if Txn.direction == 'credit' else -Txn.amount"}
```

Missing tables or columns count as violations, and so do timestamps that can't be read. Empty timestamps are skipped; add `custom_rule` with `not is_none(submitted_at)` when one must be present.

### Expressions

`custom_rule` and `semantic_invariant` use a small, safe expression language, not Python's `eval`:

- **Names**: the row's columns by name. Another table's columns by table name: `orders.status` reads the `orders` row of the same instance, and `unit_price == products.price` reads the catalog row this row's foreign key points at.
- **Operators**: comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in`, `is`, `is not`), `and`, `or`, `not`, arithmetic, and `x if cond else y`.
- **Functions**: `abs`, `min`, `max`, `round`, `len`, `str`, `int`, `float`, `bool`, `any`, `all`, `lower`, `upper`, `strip`, `is_none`.
- **Methods**: `lower`, `upper`, `strip`, `lstrip`, `rstrip`, `startswith`, `endswith`, `replace`, `split`, `isdigit`, `isalpha`, `isalnum`, `get`, `isoformat`.
- **Constants**: `none`, `null`, `true`, `false` (any case).
- **SQL habits are read too**: `IS NULL`, `IS NOT NULL`, `AND`, `OR`, `NOT`, `IN`, `<>` and a spaced `=` become their Python forms (outside quoted text).

`==` and `!=` treat two numbers within one millionth of each other as equal, so `total == subtotal + tax` isn't broken by rounding. An expression that raises an error counts as a violation. Expressions are checked when the scenario is defined: a syntax error, a function that isn't allowed, or a name that isn't a column or table fails right away.

### Check helpers

- `check.describe()` returns the check as a sentence: `Claim.claim_date comes before Payment.payment_date`.
- `check.tables()` returns the set of tables the check reads.

## Validation rules

A scenario fails to load, with a message naming the problem, when:

- Step names repeat, or two steps make the same table.
- A step names a table not in `schemas`, a `timestampField` not in its table, or values for unknown columns.
- `maxRecordsPerInstance` is below `recordsPerInstance`, or a step with `repeatWith` also sets counts.
- A `repeatWith` names a step that isn't earlier.
- Steps with a `timestampField` don't have increasing `timeOffsetDays` in workflow order.
- A foreign key points at a table or column that doesn't exist.
- A path names unknown steps, repeats a step, breaks workflow order, leaves out a step's parent step, or overrides or counts a step it doesn't include.
- A step, path or binding tries to set a value the plan owns: primary keys, keys other tables point at, foreign keys or timestamps.
- A schema uses `scenario_instance_id`, `scenario_path` (or the names you chose) or `syda_scenario_row_key` as a column, or `instanceIdField` and `pathField` are the same.
- A check names unknown tables or columns, or has an expression that can't be read.
- A `temporal_order` check names a column that isn't `date` or `datetime`, or a `sum_matches` check has columns that aren't numbers, has both columns in one table, has a parts formula that reads more than one table or uses anything but numbers, `+ - * /`, brackets and `x if condition else y`, has a `where` that reads another table's columns or uses anything but comparisons, `and`, `or` and `not`, counts a formula, or has a parts table with no foreign key to the total's table.
- A binding's source has several rows per instance or comes after a target, a target isn't in a step table, or two bindings set the same column.
- A catalog is also a step, is listed twice, or links to a later catalog.

## Results

`ScenarioEngine.generate` returns a `ScenarioGenerationResult`:

| Field | Meaning |
|-------|---------|
| `tables` | Table name → DataFrame. |
| `instance_count` | Number of instances. |
| `instance_ids` | Their IDs. |
| `path_counts` | Path name → instances. |
| `violations` | Check violations (empty on success). |
| `repairs` | Per table, with `repair_attempts`: `retried`, `fixed`, `stillFailing`. |
| `code_columns` | Per table, the columns code made in code-gen mode. |

`ScenarioEngine.plan` returns a `ScenarioPlan` (`tables`, `instance_count`, `instance_ids`, `path_counts`, `path_assignments`), and `ScenarioEngine.summarize` a `ScenarioPlanSummary` (`instance_count`, `path_counts`, `table_row_counts`, `path_table_row_counts`, `enrichment_fields`). A failed check raises `ScenarioValidationError`, whose `violations` lists `ViolationReport`s (`table`, `row`, `rule`, `error`) and whose `result` holds the rejected tables.
