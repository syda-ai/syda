---
title: Foreign key syntax
description: Every way to declare a foreign key in a Syda schema, on the column, in a __foreign_keys__ block, in SQLAlchemy, or read from a database.
---

A foreign key links a column to a column in another table. All the forms below mean the same thing: `orders.customer_id` holds values of `customers.id`. For what Syda does with links, see [Link tables](../../guides/relationships/).

## On the column

Add `references`, as a mapping (`schema` and `field`, or `table` and `column`) or as `"table.column"` text. The type is usually `foreign_key`:

```yaml
customer_id:
  type: foreign_key
  references:
    schema: customers
    field: id
```

```yaml
customer_id:
  type: foreign_key
  references: customers.id
```

```yaml
customer_id:
  type: integer
  references:
    table: customers
    column: id
```

`references` counts whatever the column's type.

## In a `__foreign_keys__` block

Map each column to its parent, as a two-item list, as `"table.column"` text, or as a mapping with `table` and `column`:

```yaml
__foreign_keys__:
  customer_id: [customers, id]
  product_id: products.id
  store_id: {table: stores, column: id}
customer_id: foreign_key
product_id: integer
store_id: integer
```

```python
"__foreign_keys__": {
    "customer_id": ["customers", "id"],
    "product_id": "products.id",
    "store_id": {"table": "stores", "column": "id"},
}
```

Every column named in the block must exist in the table. With the block, the column's own type can be `foreign_key` or anything else, such as `integer`.

## In a SQLAlchemy model

```python
customer_id = Column(Integer, ForeignKey("customers.id"), nullable=False)
```

The table name is the parent's `__tablename__`.

## From a database

`DatabaseSchemaLoader.load_schemas()` turns each database foreign key into the column form:

```python
"patient_id": {
    "type": "foreign_key",
    "references": {"schema": "patient", "field": "patient_id"},
}
```

## Rules

- A foreign key Syda can't read stops the run with a `ValueError` that names the column, instead of being skipped.
- `table` is the name the parent has in your `schemas` dict (or its `__tablename__`), and is case-sensitive.
- The parent column can be any column, not only the primary key.
- A table may point at itself (`employees.manager_id` → `employees.id`). See [Link tables](../../guides/relationships/#a-table-that-points-at-itself).
- Foreign keys between different tables must not form a circle; Syda raises `Circular dependencies detected in schemas`.

## In scenarios

[Scenario](../scenario-format/) schemas accept the same forms.
