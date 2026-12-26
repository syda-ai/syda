---
title: Foreign key syntax
description: Every way to declare a foreign key in a Syda schema, on the column, in a __foreign_keys__ block, in SQLAlchemy, or read from a database.
---

A foreign key links a column to a column in another table. All the forms below mean the same thing: `orders.customer_id` holds values of `customers.id`. For what Syda does with links, see [Link tables](../../guides/relationships/).

## On the column

Set the type to `foreign_key` and add `references`, as a mapping or as `"table.column"` text:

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

The column's type must be `foreign_key` for `references` to count in plain generation.

## In a `__foreign_keys__` block

Map each column to its parent, as a two-item list or as `"table.column"` text:

```yaml
__foreign_keys__:
  customer_id: [customers, id]
  product_id: products.id
customer_id: foreign_key
product_id: integer
```

```python
"__foreign_keys__": {
    "customer_id": ["customers", "id"],
    "product_id": "products.id",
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

- `table` is the name the parent has in your `schemas` dict (or its `__tablename__`), and is case-sensitive.
- The parent column can be any column, not only the primary key.
- A table may point at itself (`employees.manager_id` → `employees.id`). See [Link tables](../../guides/relationships/#a-table-that-points-at-itself).
- Foreign keys between different tables must not form a circle; Syda raises `Circular dependencies detected in schemas`.

## In scenarios

[Scenario](../scenario-format/) schemas accept the same forms. There, `references` counts on any column, whatever its type.
