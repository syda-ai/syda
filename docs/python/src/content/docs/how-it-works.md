---
title: How it works
description: The ideas behind Syda in plain words, from schemas and foreign keys to how values are made, documents, scenarios and checks.
---

Syda turns a description of your data into rows, files and documents. This page explains the parts so the guides make sense. Each section links to the page with the details.

## Schemas describe your tables

A **schema** describes one table: its columns, the type of each column, and optional notes such as a description, allowed values or a maximum length. You can write schemas as Python dictionaries, YAML or JSON files, or SQLAlchemy models, or read them from an existing database.

```yaml title="customer.yml"
__table_description__: Customers of an online store
id:
  type: integer
  primary_key: true
email:
  type: email
  unique: true
plan:
  type: text
  enum: [free, pro, enterprise]
```

Descriptions matter: the model reads them, so "Price in USD, between 5 and 500" gives better values than a bare `price` column.

More: [Describe your tables](../guides/schemas/), [Field types](../reference/field-types/).

## How values are made

Column values come from four places:

1. **The AI model.** By default Syda sends the schema and your prompt to the model and asks for rows in batches of up to 50, 100 or 200 rows, depending on how many rows you asked for. This is **direct mode**. It suits free text and anything that needs judgment.
2. **Code the model writes.** For big tables, asking for every row is slow and costly. In **code-gen mode** the model writes a small Python function per column (IDs, numbers, dates, codes), and Syda runs those functions locally for every row. Columns that need real writing, such as notes, still go to the model. In the default `auto` mode, tables over 500 rows use code-gen.
3. **Ready-made values.** Some values are hard to invent correctly: a city that matches its ZIP code, a valid NPI, an ICD-10 code with its description. Name a **ready-made generator** for a column (`generator: us_address.city`) and Syda fills it from bundled reference data, with no model call.
4. **Your own code.** A **custom generator** is a Python function you write for a column, for totals, distributions or anything with a fixed rule.

After the values arrive, Syda tidies them: text is cut to its maximum length, numbers are kept within `min` and `max`, whole-number primary keys count from 1, and repeated values in unique columns get a number added (still within the maximum length). Foreign key columns are then filled from the parent tables, as the next section explains.

More: [Large datasets](../guides/large-datasets/), [Ready-made values](../guides/ready-made-values/), [Custom generators](../guides/custom-generators/).

## Relationships decide the order

A **foreign key** says a column points at a column in another table, such as `orders.customer_id` → `customers.id`. Syda reads all foreign keys, makes parent tables first, and fills each foreign key column with values that exist in the parent. When a table has several foreign keys to the same parent, they all come from the same parent row. After generation, Syda checks every key and raises an error if one points nowhere.

Tables that don't depend on each other can be made at the same time with `max_workers`.

More: [Link tables](../guides/relationships/), [Foreign key syntax](../reference/foreign-keys/).

## Documents are tables with a template

A **document schema** is a table schema with an HTML template attached. Syda generates its rows like any table, then fills the template once per row and saves each result as a PDF or HTML file. Foreign keys pull values from other tables into the document, so a claim letter shows the same patient name as `patient.csv`.

More: [Make documents](../guides/documents/), [Tables and documents together](../guides/tables-and-documents/).

## Scenarios plan whole lifecycles

Plain generation makes each table on its own terms. A **scenario** describes a business process instead: a claim is submitted, then paid or denied. You list the **steps** (one table each), the **paths** through them with weights (75% approved, 25% denied), and how many rows each step gets.

Syda first builds a **plan** without calling any model: which instance takes which path, how many rows each table gets, every key and every timestamp in order. Then the model fills in the remaining columns. Each row is written knowing the rows from earlier steps of the same instance. Every workflow row carries `scenario_instance_id` and `scenario_path`, so you can follow one lifecycle across tables.

More: [Scenarios](../guides/scenarios/), [Scenario format](../reference/scenario-format/).

## Checks prove the rules hold

A scenario can declare **checks**: rules such as "payment date comes after claim date", "no payment when a claim is denied" or "the claim total is the sum of its lines". Syda runs them after generation. If any row breaks one, generation raises an error with each violation, before anything is saved. With `repair_attempts`, Syda first asks the model again for the rows that broke a check.

More: [Scenario checks](../guides/scenarios/#check-the-rules).

## Ways to run Syda

- **Python library**: `SyntheticDataGenerator` and `ScenarioEngine`. See the [Python API](../reference/python-api/).
- **Command line**: `syda generate` from YAML or JSON files, and `syda db` to work with a live database. See the [CLI](../reference/cli/).
- **MCP server**: `syda-mcp` lets AI assistants such as Claude Desktop design a schema and call Syda for you. See the [MCP server](../reference/mcp-server/).
