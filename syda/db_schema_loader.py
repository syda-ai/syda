import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


# Columns whose values are likely about a person. Example values are never read from them.
_PERSONAL_COLUMN = re.compile(
    r"name|email|phone|mobile|fax|address|street|city|zip|postcode|postal|ssn|social|passport|licen[cs]e|"
    r"birth|dob|tax|iban|swift|account|card|password|secret|token|ip_?addr|latitude|longitude|note|comment|memo",
    re.IGNORECASE,
)
_ROW_COUNT_QUERIES = {
    # Approximate counts the database keeps about itself; no table is scanned.
    "postgresql": "SELECT c.relname, c.reltuples FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                  "WHERE n.nspname = current_schema() AND c.relkind IN ('r', 'p')",
    "mysql": "SELECT table_name, table_rows FROM information_schema.tables WHERE table_schema = DATABASE()",
    "mariadb": "SELECT table_name, table_rows FROM information_schema.tables WHERE table_schema = DATABASE()",
    "mssql": "SELECT t.name, SUM(p.rows) FROM sys.tables t JOIN sys.partitions p ON p.object_id = t.object_id "
             "AND p.index_id IN (0, 1) WHERE t.schema_id = SCHEMA_ID() GROUP BY t.name",
    "oracle": "SELECT table_name, num_rows FROM user_tables",
}
# When the database keeps no estimate for a table, its rows are counted, stopping here.
EXACT_COUNT_LIMIT = 100_000
_COMPARISON = re.compile(r"^(\w+)\s*(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)$")
_COMPARISON_REVERSED = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(>=|<=|>|<)\s*(\w+)$")
_BETWEEN = re.compile(r"^(\w+)\s+BETWEEN\s+(-?\d+(?:\.\d+)?)\s+AND\s+(-?\d+(?:\.\d+)?)$", re.IGNORECASE)



def _check_values(sqltext: str):
    """``(column, values)`` from a CHECK that lists allowed values, else None.

    Handles ``col IN ('a', 'b')`` and PostgreSQL's form for it,
    ``col = ANY (ARRAY['a', 'b'])``, including the casts PostgreSQL adds on
    VARCHAR columns: ``category::text = ANY (ARRAY['a'::character varying]::text[])``.
    """
    text = re.sub(r"::[a-z_][\w ]*?(\[\])?(?=[\s,)\]]|$)", "", sqltext, flags=re.IGNORECASE)
    text = re.sub(r"\((\w+)\)", r"\1", text)  # (category) -> category
    m = (re.match(r"^\s*\(?\s*(\w+)\s+IN\s*\((.+)\)\s*\)?\s*$", text, re.IGNORECASE | re.DOTALL)
         or re.match(r"^\s*\(?\s*(\w+)\s*=\s*ANY\s*\(+\s*ARRAY\s*\[(.+)\]\s*\)+\s*$", text, re.IGNORECASE | re.DOTALL))
    if not m:
        return None
    values = re.findall(r"'((?:[^']|'')*)'", m.group(2))
    return (m.group(1), [v.replace("''", "'") for v in values]) if values else None

def _check_ranges(sqltext: str) -> Dict[str, Dict[str, float]]:
    """Numeric bounds from a CHECK like ``amount > 0``, ``a >= 0 AND a <= 100`` or ``a BETWEEN 1 AND 5``.

    Anything with OR, functions or other columns gives nothing: only plain bounds are trusted.
    """
    text = re.sub(r"::[\w ]+", "", sqltext)  # PostgreSQL casts: (0)::numeric
    text = re.sub(r"[()`\"\[\]]", " ", text)
    text = " ".join(text.split())
    if not text or re.search(r"\bOR\b|\bNOT\b", text, re.IGNORECASE):
        return {}
    between = _BETWEEN.match(text)
    if between:
        return {between.group(1): {"min": float(between.group(2)), "max": float(between.group(3))}}
    bounds: Dict[str, Dict[str, float]] = {}
    for part in re.split(r"\s+AND\s+", text, flags=re.IGNORECASE):
        match = _COMPARISON.match(part.strip())
        if match:
            column, op, value = match.groups()
        else:
            match = _COMPARISON_REVERSED.match(part.strip())
            if not match:
                return {}
            value, op, column = match.groups()
            op = {">": "<", "<": ">", ">=": "<=", "<=": ">="}[op]
        side = "min" if op.startswith(">") else "max"
        number = float(value)
        if len(op) == 1:  # strict: > 0 on whole numbers means at least 1
            bounds.setdefault(column, {})["strict_" + side] = number
        else:
            bounds.setdefault(column, {})[side] = number
    return bounds


def _clean_default(default) -> Optional[str]:
    """A column default as a person would write it, or None for sequences and identity values."""
    if default is None:
        return None
    text = str(default).strip()
    if not text or re.search(r"nextval|identity|auto_increment|newid|uuid|gen_random", text, re.IGNORECASE):
        return None
    text = re.sub(r"::[\w ]+(\[\])?", "", text).strip()
    while text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if re.fullmatch(r"(now|current_timestamp|current_date|sysdate|getdate|systimestamp|localtimestamp)(\(\))?", text, re.IGNORECASE):
        return "the current date and time"
    return text[:80] or None


def _map_sql_type(sql_type) -> str:
    t = str(sql_type).lower()
    if "int" in t:
        return "integer"
    elif "char" in t or "text" in t or "varchar" in t or "clob" in t:
        return "string"
    elif "date" in t or "time" in t:
        return "date"
    elif "number" in t or "decimal" in t or "numeric" in t or "money" in t:
        # Scale 0 means whole numbers: Oracle NUMBER / NUMBER(10) / NUMBER(10,0), DECIMAL(10).
        whole = t == "number" or re.search(r"\(\s*\d+\s*(,\s*0\s*)?\)", t)
        return "integer" if whole else "float"
    elif "float" in t or "real" in t or "double" in t:
        return "float"
    elif "bool" in t or t == "bit":  # SQL Server BIT
        return "boolean"
    else:
        return "string"


class ValueTooLongError(ValueError):
    """A value is longer than its destination column allows. Raised before anything is written."""

    def __init__(self, table: str, column: str, limit: int, count: int, example: str):
        self.table, self.column, self.limit, self.count, self.example = table, column, limit, count, example
        shown = example if len(example) <= 60 else example[:57] + "..."
        values = "value is" if count == 1 else "values are"
        super().__init__(
            f"Column {table}.{column} allows {limit} characters, but {count} generated {values} "
            f"longer, such as {shown!r} ({len(example)} characters)"
        )


def _name_key(name: str) -> str:
    """"AdverseEvent", "adverse_events" and "ADVERSE_EVENT" all give "adverseevent"."""
    key = re.sub(r"[^a-z0-9]", "", str(name).lower())
    if key.endswith("ies") and len(key) > 4:
        return key[:-3] + "y"
    if key.endswith(("sses", "ches", "shes", "xes")):
        return key[:-2]
    if key.endswith("s") and not key.endswith("ss") and len(key) > 3:
        return key[:-1]
    return key


def _onto_existing(data: Dict[str, "pd.DataFrame"], existing: Set[str], inspector: Any) -> Tuple[Dict[str, "pd.DataFrame"], Dict[str, str]]:
    """The run's tables and columns renamed to the database's own, where only case, underscores or a plural differ.

    A name matching no existing one, or more than one, is kept as it is.
    """
    by_key: Dict[str, List[str]] = {}
    for table in existing:
        by_key.setdefault(_name_key(table), []).append(table)
    renamed: Dict[str, str] = {}
    result: Dict[str, "pd.DataFrame"] = {}
    for name, frame in data.items():
        target = name
        if name not in existing:
            matches = by_key.get(_name_key(name), [])
            if len(matches) == 1 and matches[0] not in data:
                target = matches[0]
                renamed[name] = target
        if target in existing:
            columns = [column["name"] for column in inspector.get_columns(target)]
            keys: Dict[str, List[str]] = {}
            for column in columns:
                keys.setdefault(re.sub(r"[^a-z0-9]", "", column.lower()), []).append(column)
            mapping = {}
            for column in frame.columns:
                if column in columns:
                    continue
                found = keys.get(re.sub(r"[^a-z0-9]", "", str(column).lower()), [])
                if len(found) == 1 and found[0] not in frame.columns:
                    mapping[column] = found[0]
            if mapping:
                frame = frame.rename(columns=mapping)
                renamed.update({f"{name}.{old}": f"{target}.{new}" for old, new in mapping.items()})
        result[target] = frame
    return result, renamed


def _check_lengths(table: str, frame: "pd.DataFrame", described: List[Dict]) -> None:
    """Raise ValueTooLongError for the first text column holding a value longer than it allows."""
    for column in described:
        name = column["name"]
        limit = getattr(column.get("type"), "length", None)
        if name not in frame.columns or not isinstance(limit, int) or limit <= 0:
            continue
        too_long = [value for value in frame[name].tolist() if isinstance(value, str) and len(value) > limit]
        if too_long:
            raise ValueTooLongError(table, name, limit, len(too_long), max(too_long, key=len))


class DatabaseSchemaLoader:
    """Load schemas from relational databases (SQLite, MySQL, PostgreSQL) via SQLAlchemy.

    Usage::

        from syda import SyntheticDataGenerator, DatabaseSchemaLoader, ModelConfig

        loader = DatabaseSchemaLoader("sqlite:///mydb.db")

        # Option A — pass schema dicts directly
        schemas = loader.load_schemas()
        results = generator.generate_for_schemas(schemas=schemas)

        # Option B — write schema files first, pass file paths
        schema_files = loader.save_schemas("schemas/")
        results = generator.generate_for_schemas(schemas=schema_files)

        # Write generated data back to the database
        loader.write_to_database(results)
    """

    def __init__(self, connection_string_or_engine: Union[str, object]):
        try:
            from sqlalchemy import create_engine, inspect as sa_inspect
        except ImportError:
            raise ImportError("SQLAlchemy is required: pip install sqlalchemy")

        if isinstance(connection_string_or_engine, str):
            self._engine = create_engine(connection_string_or_engine)
        else:
            self._engine = connection_string_or_engine

        from sqlalchemy import inspect as sa_inspect
        self._inspector = sa_inspect(self._engine)

    def load_schemas(
        self,
        table_names: Optional[List[str]] = None,
        *,
        row_counts: bool = False,
        example_values: bool = False,
    ) -> Dict[str, Dict]:
        """Return schema dicts keyed by table name, ready for generate_for_schemas(schemas=...).

        Structure is always read: types, keys, sizes, CHECK lists and ranges, defaults and comments
        (comments become ``__description__`` and column ``description``).

        Args:
            row_counts: Add ``__row_count__`` to each table: the database's own approximate row count,
                or, for a table it keeps no estimate for (never analysed, or a database without
                statistics such as SQLite), its rows counted up to ``EXACT_COUNT_LIMIT``. Only the
                number of rows is read, never their values.
            example_values: Read the values of short-list text columns (at most 30 distinct values in
                the first 10,000 rows, such as status or plan codes) and add them to the column's
                description. This reads data. Columns that look personal (names, emails, addresses,
                IDs, notes…) and key, unique or free-text columns are never read.
        """
        tables = self._resolve_tables(table_names)
        counts = self._row_counts(tables) if row_counts else {}
        schemas = {}
        for table in tables:
            schema = self._build_table_schema(table)
            if table in counts:
                schema = {"__row_count__": counts[table], **schema}
            if example_values:
                self._add_example_values(table, schema)
            schemas[table] = schema
        return schemas

    def _row_counts(self, tables: List[str]) -> Dict[str, int]:
        counts = self._approximate_row_counts(tables)
        for table_name in tables:
            if not counts.get(table_name):  # no estimate, or 0, which can also mean never analysed
                exact = self._bounded_row_count(table_name)
                if exact is not None:
                    counts[table_name] = exact
        return counts

    def _bounded_row_count(self, table_name: str) -> Optional[int]:
        from sqlalchemy import func, literal, select, table
        limited = select(literal(1)).select_from(table(table_name)).limit(EXACT_COUNT_LIMIT).subquery()
        try:
            with self._engine.connect() as connection:
                return int(connection.execute(select(func.count()).select_from(limited)).scalar() or 0)
        except Exception:
            return None

    def _approximate_row_counts(self, tables: List[str]) -> Dict[str, int]:
        query = _ROW_COUNT_QUERIES.get(self._engine.dialect.name)
        if not query:
            return {}
        from sqlalchemy import text
        try:
            with self._engine.connect() as connection:
                rows = connection.execute(text(query)).fetchall()
        except Exception:
            return {}
        wanted = {table.lower(): table for table in tables}
        counts: Dict[str, int] = {}
        for name, count in rows:
            table = wanted.get(str(name).lower())
            if table is None or count is None:
                continue
            count = int(float(count))
            if count >= 0:  # PostgreSQL reports -1 for a table it has never analysed
                counts[table] = count
        return counts

    def _add_example_values(self, table_name: str, schema: Dict, max_values: int = 30, sample_rows: int = 10_000) -> None:
        from sqlalchemy import column, func, select, table
        for name, field in schema.items():
            if (
                name.startswith("__") or not isinstance(field, dict) or field.get("type") != "string"
                or field.get("primary_key") or field.get("unique") or field.get("enum")
                or (field.get("max_length") or 0) > 100 or _PERSONAL_COLUMN.search(name)
                or re.search(r"(^|_)(id|uuid|guid|key)$", name, re.IGNORECASE)
            ):
                continue
            sample = select(column(name)).select_from(table(table_name)).limit(sample_rows).subquery()
            query = (
                select(sample.c[name], func.count().label("n")).where(sample.c[name].is_not(None))
                .group_by(sample.c[name]).order_by(func.count().desc()).limit(max_values + 1)
            )
            try:
                with self._engine.connect() as connection:
                    values = [row[0] for row in connection.execute(query)]
            except Exception:
                continue
            if not values or len(values) > max_values:
                continue  # empty, or too many distinct values to be a short list
            shown = ", ".join(str(value)[:60] for value in values)
            note = f"Values in the database, most common first: {shown}."
            field["description"] = f"{field['description']} {note}" if field.get("description") else note

    def save_schemas(
        self,
        output_dir: str,
        table_names: Optional[List[str]] = None,
        format: str = "yaml",
    ) -> Dict[str, str]:
        """Save one schema file per table; return {table_name: absolute_file_path}.

        The returned dict can be passed directly to generate_for_schemas(schemas=...).
        """
        if format not in ("yaml", "json"):
            raise ValueError(f"Unsupported format '{format}'. Use 'yaml' or 'json'.")

        os.makedirs(output_dir, exist_ok=True)
        result = {}
        for table_name in self._resolve_tables(table_names):
            schema = self._build_table_schema(table_name)
            file_path = os.path.abspath(os.path.join(output_dir, f"{table_name}.{format}"))
            self._write_schema_file(schema, file_path, format)
            result[table_name] = file_path
        return result

    def write_to_database(
        self,
        data: Dict[str, "pd.DataFrame"],
        if_exists: str = "append",
        dry_run: bool = False,
    ) -> Dict[str, object]:
        """Write generated DataFrames back to the database in FK-safe insertion order.

        Args:
            data: Dict of {table_name: DataFrame} as returned by generate_for_schemas().
            if_exists: Behaviour when the table already contains rows —
                ``"append"`` (default) adds rows, ``"replace"`` deletes rows without dropping tables,
                ``"fail"`` raises if a destination table exists.
            dry_run: Do every step inside the transaction, then roll it back, so the
                database's own rules (keys, CHECK rules, lengths, rights) are tested
                and nothing changes. Except on PostgreSQL and SQL Server, where
                CREATE TABLE can be rolled back, tables that don't exist yet are not
                created: they are listed in ``not_tested`` instead.

        A table or column whose name differs from an existing one only in case, underscores or a
        plural ``s`` (``AdverseEvent`` and ``adverse_events``) is written into the existing one.

        Returns ``{"tables": [...], "rows": n, "created": [...], "not_tested": [...], "dry_run": bool,
        "renamed": {run name: database name}}``.

        Row changes share one transaction. Creating new tables has dialect-specific
        DDL semantics, including implicit commits on MySQL and Oracle.
        """
        if if_exists not in ("append", "replace", "fail"):
            raise ValueError(f"if_exists must be 'append', 'replace', or 'fail', got '{if_exists}'")

        from sqlalchemy import MetaData, Table, inspect

        # Databases whose CREATE TABLE can be rolled back. (Python's sqlite3 driver
        # runs DDL outside the transaction, so SQLite is not one of them here.)
        transactional_ddl = self._engine.dialect.name in ("postgresql", "mssql")
        created: List[str] = []
        not_tested: List[str] = []
        with self._engine.connect() as connection:
            transaction = connection.begin()
            try:
                inspector = inspect(connection)
                existing = set(inspector.get_table_names())
                # A table the run calls "AdverseEvent" goes into the database's "adverse_events",
                # rather than becoming a second table next to it; its columns match the same way.
                data, renamed = _onto_existing(data, existing, inspector)
                # Validate every destination before the first write, including replace.
                for name, frame in data.items():
                    if name in existing:
                        if if_exists == "fail":
                            raise ValueError(f"Destination table '{name}' already exists")
                        described = inspector.get_columns(name)
                        columns = {column["name"] for column in described}
                        unknown = set(frame.columns) - columns
                        if unknown:
                            raise ValueError(f"Table '{name}' has no destination columns: {', '.join(sorted(unknown))}")
                        _check_lengths(name, frame, described)

                ordered = self._fk_insertion_order(list(data.keys()), inspector=inspector)
                if dry_run and not transactional_ddl:
                    not_tested = [name for name in ordered if name not in existing]
                    ordered = [name for name in ordered if name in existing]
                # Finish DDL before any row changes: some databases implicitly commit
                # CREATE TABLE. Failed exports may leave empty new tables, never rows
                # from an earlier table insert.
                for name in ordered:
                    if name not in existing:
                        data[name].head(0).to_sql(name, connection, if_exists="fail", index=False)
                        created.append(name)
                if if_exists == "replace":
                    # Delete children first, then insert parents first. Keep constraints.
                    metadata = MetaData()
                    for name in reversed(ordered):
                        if name in existing:
                            table = Table(name, metadata, autoload_with=connection)
                            connection.execute(table.delete())
                for name in ordered:
                    data[name].to_sql(name, connection, if_exists="append", index=False, chunksize=1000)
            except BaseException:
                transaction.rollback()
                raise
            if dry_run:
                transaction.rollback()
            else:
                transaction.commit()
        rows = sum(len(data[name]) for name in ordered)
        for name in ordered:
            print(f"  [{'TEST' if dry_run else 'OK'}] {'Would write' if dry_run else 'Wrote'} {len(data[name])} rows to {name}")
        return {"tables": ordered, "rows": rows, "created": created, "not_tested": not_tested, "dry_run": dry_run,
                "renamed": renamed}

    def _fk_insertion_order(self, table_names: List[str], inspector=None) -> List[str]:
        """Topologically sort tables so parent tables are inserted before children."""
        table_set = set(table_names)
        inspector = inspector if inspector is not None else self._inspector
        existing_tables = set(inspector.get_table_names())
        deps: Dict[str, set] = {t: set() for t in table_names}
        for table in table_names:
            if table in existing_tables:
                for fk in inspector.get_foreign_keys(table):
                    ref = fk["referred_table"]
                    if ref in table_set and ref != table:
                        deps[table].add(ref)

        order: List[str] = []
        visited: set = set()

        def visit(t: str) -> None:
            if t in visited:
                return
            visited.add(t)
            for dep in deps.get(t, set()):
                visit(dep)
            order.append(t)

        for t in table_names:
            visit(t)
        return order

    def _resolve_tables(self, table_names: Optional[List[str]]) -> List[str]:
        all_tables = self._inspector.get_table_names()
        if table_names is None:
            return all_tables
        missing = [t for t in table_names if t not in all_tables]
        if missing:
            raise ValueError(f"Tables not found in database: {missing}")
        return table_names

    def _build_table_schema(self, table_name: str) -> Dict:
        columns = self._inspector.get_columns(table_name)
        pk_cols = set(
            self._inspector.get_pk_constraint(table_name).get("constrained_columns", [])
        )
        try:
            table_comment = (self._inspector.get_table_comment(table_name) or {}).get("text")
        except Exception:  # not every dialect supports comments
            table_comment = None

        # Collect single-column UNIQUE constraints (multi-col unique indices are skipped)
        unique_cols: set = set()
        try:
            for uc in self._inspector.get_unique_constraints(table_name):
                if len(uc.get("column_names", [])) == 1:
                    unique_cols.add(uc["column_names"][0])
            for idx in self._inspector.get_indexes(table_name):
                if idx.get("unique") and len(idx.get("column_names", [])) == 1:
                    unique_cols.add(idx["column_names"][0])
        except Exception:
            pass

        # Parse CHECK constraints to extract per-column enum values.
        # Handles: col IN ('a','b') and col = ANY (ARRAY['a','b',...])
        col_enums: Dict[str, list] = {}
        col_ranges: Dict[str, Dict[str, float]] = {}
        try:
            for cc in self._inspector.get_check_constraints(table_name):
                sqltext = cc.get("sqltext", "")
                for range_column, bounds in _check_ranges(sqltext).items():
                    col_ranges.setdefault(range_column, {}).update(bounds)
                listed = _check_values(sqltext)
                if listed:
                    col_enums[listed[0]] = listed[1]
        except Exception:
            pass

        fk_map = {}
        for fk in self._inspector.get_foreign_keys(table_name):
            referred_cols = fk["referred_columns"]
            for i, col in enumerate(fk["constrained_columns"]):
                fk_map[col] = {
                    "referred_table": fk["referred_table"],
                    "referred_column": referred_cols[i] if i < len(referred_cols) else referred_cols[0],
                }

        schema = {"__description__": table_comment.strip()} if table_comment and table_comment.strip() else {}
        for col in columns:
            col_name = col["name"]
            is_pk = col_name in pk_cols

            if col_name in fk_map:
                col_def = {
                    "type": "foreign_key",
                    # "schema" is the key SchemaLoader._load_dict_schema() expects
                    "references": {
                        "schema": fk_map[col_name]["referred_table"],
                        "field": fk_map[col_name]["referred_column"],
                    },
                }
            else:
                col_def = {"type": _map_sql_type(col["type"])}

            if is_pk:
                col_def["primary_key"] = True
                col_def["not_null"] = True
            else:
                if col_name in unique_cols:
                    col_def["unique"] = True
                if not col.get("nullable", True):
                    col_def["not_null"] = True
                if col_name in col_enums:
                    col_def["enum"] = col_enums[col_name]
            self._add_size_and_range(col_def, col, col_ranges.get(col_name))

            notes = []
            if col.get("comment") and str(col["comment"]).strip():
                notes.append(str(col["comment"]).strip().rstrip(".") + ".")
            default = None if is_pk or col.get("autoincrement") is True else _clean_default(col.get("default"))
            if default:
                notes.append(f"Database default: {default}.")
            if notes:
                col_def["description"] = " ".join(notes)

            schema[col_name] = col_def

        return schema

    @staticmethod
    def _add_size_and_range(col_def: Dict, col: Dict, bounds: Optional[Dict[str, float]]) -> None:
        """Text length limits, decimal places and CHECK ranges, so generated values fit the column."""
        kind = col_def.get("type")
        sql_type = col.get("type")
        length = getattr(sql_type, "length", None)
        if kind == "string" and isinstance(length, int) and length > 0:
            col_def["max_length"] = length
        # min, max and decimals go under "constraints", where SchemaLoader reads them.
        constraints: Dict = {}
        scale = getattr(sql_type, "scale", None)
        if kind == "float" and isinstance(scale, int) and scale >= 0:
            constraints["decimals"] = scale
        if bounds and kind in ("integer", "float"):
            # A strict bound (amount > 0) excludes the value itself: step past it by
            # the column's smallest unit (1, or 10**-scale for decimals).
            step = 1 if kind == "integer" else (10 ** -scale if isinstance(scale, int) and scale >= 0 else 0.01)
            low = bounds.get("min", bounds["strict_min"] + step if "strict_min" in bounds else None)
            high = bounds.get("max", bounds["strict_max"] - step if "strict_max" in bounds else None)
            if low is None or high is None or low <= high:
                for key, value in (("min", low), ("max", high)):
                    if value is not None:
                        constraints[key] = int(value) if kind == "integer" else round(value, 10)
        if constraints:
            col_def["constraints"] = constraints

    def _write_schema_file(self, schema: Dict, file_path: str, format: str) -> None:
        if format == "json":
            with open(file_path, "w") as f:
                json.dump(schema, f, indent=2)
            return

        try:
            import yaml
            with open(file_path, "w") as f:
                yaml.dump(schema, f, default_flow_style=False, allow_unicode=True)
        except ImportError:
            lines = []
            for col_name, col_def in schema.items():
                lines.append(f"{col_name}:")
                for key, value in col_def.items():
                    if isinstance(value, dict):
                        lines.append(f"  {key}:")
                        for k, v in value.items():
                            lines.append(f"    {k}: {v}")
                    elif isinstance(value, bool):
                        lines.append(f"  {key}: {'true' if value else 'false'}")
                    else:
                        lines.append(f"  {key}: {value}")
            with open(file_path, "w") as f:
                f.write("\n".join(lines) + "\n")
