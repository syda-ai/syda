---
title: Special field types
description: Table-level schema keys that start and end with two underscores, for descriptions, foreign keys, generation order and document templates.
---

Keys that start and end with two underscores describe the whole table, not a column. Syda never makes a column from them.

| Key | Value | What it does |
|-----|-------|--------------|
| `__table_description__` | text | What the table holds. Sent to the model with every request. |
| `__description__` | text | Same as `__table_description__`. If both are set, `__description__` wins. |
| `__foreign_keys__` | mapping | Links from columns to other tables. See [Foreign key syntax](../foreign-keys/). |
| `__depends_on__` | list of table names, or one name | Make these tables first, even without a foreign key. |
| `__template__` | `true` | The table is a set of documents. See [Make documents](../../guides/documents/). |
| `__template_source__` | path | The template file. Required when `__template__` is set. |
| `__input_file_type__` | `html`, `htm`, `rtf` or `txt` | The template's format. |
| `__output_file_type__` | `pdf`, `html`, `rtf` or `txt` | The format of each document. |
| `__name__` | text | Shown in validation errors for dict schemas. |

## Examples

### Description

```yaml
__table_description__: Insurance claims submitted by in-network providers in 2026
```

The model reads this together with each column's `description` and your prompt. A specific description gives more fitting values.

### Foreign keys

```yaml
__foreign_keys__:
  customer_id: [Customer, id]
  product_id: Product.id
```

Each column you name here must exist in the table.

### Generation order

```yaml
__depends_on__: [Product, Transaction]
```

Use this when a [custom generator](../../guides/custom-generators/) reads another table that this table has no foreign key to.

### Documents

```yaml
__template__: true
__template_source__: /path/to/templates/receipt.html
__input_file_type__: html
__output_file_type__: pdf
```

A relative template path is read from the folder you run Python in.

## In SQLAlchemy models

Set the same keys as class attributes: `__template__`, `__template_source__`, `__input_file_type__`, `__output_file_type__` and `__depends_on__`. The class docstring is the table description and `__tablename__` the table name. Foreign keys come from `ForeignKey(...)` on the columns.

```python
class ContractDocument(Base):
    """Contract document for a won opportunity."""
    __tablename__ = "contract_documents"
    __depends_on__ = ["opportunities"]
    __template__ = True
    __template_source__ = os.path.join(templates_dir, "contract.html")
    __input_file_type__ = "html"
    __output_file_type__ = "pdf"
```

## Keys Syda adds

These appear in schemas Syda writes. You can leave them in; generation ignores them.

| Key | Added by |
|-----|----------|
| `__table_name__` | Schemas made from SQLAlchemy models. |
| `__row_count__` | `DatabaseSchemaLoader.load_schemas(row_counts=True)`. See [Load into a database](../../guides/databases/#optional-extras). |
