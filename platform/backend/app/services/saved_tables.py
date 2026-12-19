"""Read a finished run's saved CSV tables with the types their schema declares."""
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from syda.scenarios._utils import _foreign_keys, _schema_fields

from .schema_evaluation import _TYPED_TYPES


def _field_type(schemas: Mapping[str, Any], table: str, field: str, seen: frozenset = frozenset()) -> str:
    """The declared type of a field; a foreign key has the type of the field it points to."""
    schema = schemas.get(table)
    if not isinstance(schema, Mapping) or (table, field) in seen:
        return ""
    target = _foreign_keys(schema).get(field)
    if target:
        return _field_type(schemas, *target, seen | {(table, field)})
    spec = _schema_fields(schema).get(field)
    kind = spec.get("type") if isinstance(spec, Mapping) else spec
    kind = str(kind or "").lower()
    return "" if kind == "foreign_key" else kind


def read_saved_table(path: Path, schemas: Optional[Mapping[str, Any]], **options: Any) -> pd.DataFrame:
    """One saved table. Text columns stay text: without this, pandas reads the ZIP code "02139" as 2139."""
    schemas = schemas or {}
    table = next((name for name in schemas if name.lower() == path.stem.lower()), None)
    dtype: Dict[str, Any] = {}
    if table is not None and isinstance(schemas[table], Mapping):
        for field in _schema_fields(schemas[table]):
            kind = _field_type(schemas, table, field)
            if kind and kind not in _TYPED_TYPES:
                dtype[field] = str
    dtype.update(options.pop("dtype", {}))
    return pd.read_csv(path, dtype=dtype, float_precision="round_trip", **options)
