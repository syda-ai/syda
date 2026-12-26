---
title: Field types
description: Every column type a Syda schema accepts, what the model is asked for, and every constraint with where it can be written and whether it is enforced.
---

Every column in a schema has a `type`. This page lists the types Syda accepts and the constraints you can add. For how to write a schema, see [Describe your tables](../../guides/schemas/).

## Types

| Type | Aliases | The model returns | Use for |
|------|---------|-------------------|---------|
| `text` | `string` | Text | Names, descriptions, codes, anything textual. |
| `integer` | `int` | Whole number | Counts, IDs, ages. |
| `float` | | Decimal number | Prices, measurements. |
| `number` | | Decimal number (whole numbers are kept whole) | Any number. |
| `boolean` | `bool` | `True` or `False` | Flags. Text such as `yes`/`no` from the model is read too. |
| `date` | | Text | Dates. Say the format in the description, such as `YYYY-MM-DD`. |
| `datetime` | | Text | Dates with a time. |
| `email` | | Text | Email addresses. |
| `phone` | | Text | Phone numbers. |
| `address` | | Text | Postal addresses. |
| `url` | | Text | Web addresses. |
| `array` | | A list | Lists, often filled by a [custom generator](../../guides/custom-generators/). |
| `object` | | A dictionary | Nested values. |
| `foreign_key` | | Filled by Syda from the parent table | Links to another table. See [Foreign key syntax](../foreign-keys/). |

`email`, `phone`, `address` and `url` tell the model what kind of text to write. For real addresses, people and codes that agree with each other, add a [ready-made generator](../../guides/ready-made-values/) instead.

Any other type, such as `money`, fails schema validation of dict, YAML and JSON schemas.

## Constraints

Write a constraint next to `type` (shorthand) or in a `constraints` block. Some keys only work in the block.

```yaml
sku:
  type: text
  unique: true                 # shorthand
  constraints:
    pattern: '^P[A-Z]{2}-\d{5}$'   # block only
    max_length: 10
```

| Constraint | Applies to | Shorthand next to `type` | What Syda does |
|------------|-----------|:---:|----------------|
| `primary_key` | any | yes | Asks for unique values. Whole-number keys (`integer`, `int`, `number`, `float`) are numbered 1, 2, 3… in each table. Other keys are made unique as for `unique`. |
| `unique` | any | yes | Asks for unique values. Each repeat gets `_` and its row number, counting from 0 (`dup_3`), before the `@` in an email, and is shortened to stay within `max_length`; the first copy is kept. Repeated whole numbers move to the next free number. |
| `not_null` | any | yes | Asks for a value in every row. |
| `nullable` | any | yes | `false` asks for a value in every row, like `not_null: true`. |
| `enum` | text, numbers | yes | Asks for one of the listed values. Not enforced; add an `allowed_values` [scenario check](../scenario-format/#checks) when it must hold. Limits [ready-made](../../guides/ready-made-values/) places and countries. |
| `length` | text | yes | Asks for this length. Longer values are cut. |
| `min_length` | text | yes | Asks for at least this length. |
| `max_length` | text | yes | Asks for at most this length. Longer values are cut. |
| `min` | `integer`, `int`, `float`, `number` | no | Asks for at least this value. Smaller values are raised to it. |
| `max` | `integer`, `int`, `float`, `number` | no | Asks for at most this value. Larger values are lowered to it. |
| `min`, `max` | `date`, `datetime` | no | Asks for a date in the range. Not enforced. |
| `decimals` | `float`, `number` | no | Asks for this many decimal places. |
| `pattern` | text | no | Asks for values matching this regular expression. Not enforced. |
| `format` | text, dates | no | Asks for this format, such as `YYYY-MM-DD`. Not enforced. |

In direct mode, every constraint, including ones not listed here, is written into the request to the model as `name: value`. `primary_key`, `unique` and `not_null` are written only when they are `true`. In code-gen mode the model sees only `length`, `min_length`, `max_length`, `min`, `max`, `primary_key`, `unique`, `format` and `enum`.

Every constraint can be written next to `type` (`{type: integer, min: 0}`) or inside `constraints`; both mean the same. When both name the same constraint, the `constraints` block wins.

## Other column keys

| Key | What it does |
|-----|--------------|
| `description` | Plain words for the model. |
| `generator` | A ready-made generator such as `us_address.city`. See [Ready-made values](../../guides/ready-made-values/). |
| `force_llm` | `true` keeps the column with the model in code-gen mode. See [Large datasets](../../guides/large-datasets/#keep-a-column-with-the-model). |
| `references` | The parent of a `foreign_key` column. See [Foreign key syntax](../foreign-keys/). |

## Types from SQLAlchemy models

| SQLAlchemy column type | Syda type |
|------------------------|-----------|
| `Integer`, `BigInteger`, `SmallInteger` | `integer` |
| `Float`, `Numeric`, `DECIMAL` | `float` |
| `Boolean` | `boolean` |
| `Date` | `date` |
| `DateTime` | `datetime` |
| `String`, `Text`, `Unicode`, `VARCHAR` | `text` |
| `JSON` | `json` (asked for as text) |
| a column with a `ForeignKey` | `foreign_key` |
| anything else | `text` |

`primary_key`, `nullable=False`, `unique` and string lengths become constraints. `info={"min": ..., "max": ...}` on a column becomes `min` and `max`. A column `comment` becomes its description, and the class docstring the table description.

For types read from a live database, see [Load into a database](../../guides/databases/#type-mapping).
