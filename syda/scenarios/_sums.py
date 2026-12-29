"""Keep totals equal to the sum of the rows below them, e.g. a claim's total and its lines."""

from __future__ import annotations

import ast
import math
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
import re
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ..schemas import field_constraints

from ._utils import (
    _field_type,
    _foreign_keys,
    _is_missing,
    _primary_key_fields,
    _split_reference,
)

if TYPE_CHECKING:
    from .models import ScenarioCheck, ScenarioDefinition

_WHOLE_TYPES = {"integer", "int"}
_NUMBER_TYPES = _WHOLE_TYPES | {"float", "number", "decimal", "numeric"}
Cell = Tuple[str, str]
_SIMPLE_REFERENCE = re.compile(r"^[A-Za-z_][\w]*\.[A-Za-z_][\w]*$")


AGGREGATES = ("sum", "count", "min", "max", "avg")
COMPARISONS = ("==", "<=", ">=")


class SumRule(NamedTuple):
    """A resolved ``sum_matches`` check: ``total`` of each parent row is the sum (or count, min, max,
    average) of ``part`` over its rows, optionally only the rows meeting ``where``."""

    name: str
    total_table: str
    total: str
    part_table: str
    part: str  # the field added up, or the formula's text, e.g. "quantity * unit_price"; "" counts rows
    link: str  # the part table's foreign key
    key: str  # the parent field it points at
    part_fields: Tuple[str, ...] = ()  # the part table's fields it reads, ``where`` included
    formula: Optional[ast.expr] = None  # set when each row's part is worked out from its fields
    aggregate: str = "sum"
    where: Optional[ast.expr] = None  # only rows meeting this count
    where_text: str = ""
    compare: str = "=="  # total == the roll-up, or at most (<=) / at least (>=) it
    weight: Optional[ast.expr] = None  # an average weighted by this, e.g. a GPA by course credits
    total_formula: Optional[ast.expr] = None  # set when the total side is a formula over the parent's fields
    total_text: str = ""  # the total as written, e.g. "Account.current_balance - Account.opening_balance"
    total_fields: Tuple[str, ...] = ()  # the parent's fields the total reads; the first is the one set
    empty: Optional[float] = None  # the total when no rows are picked

    @property
    def scalable(self) -> bool:
        """Whether rows can be scaled to add up to a fixed total."""
        return (
            self.aggregate == "sum" and self.formula is None and self.where is None and self.compare == "=="
            and self.total_formula is None
        )


_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_COMPARE_OPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)


class _Reader:
    """Checks a formula or condition over one table's fields and lists what it reads.

    Formulas: numbers, + - * /, brackets, fields written Table.field and ``a if condition else b``.
    Conditions: comparisons (== != < <= > >= in, not in, is None), and/or/not, strings and lists.
    """

    def __init__(self, text: str, what: str, table: Optional[str] = None):
        self.text, self.what, self.table = text, what, table
        self.tables: List[str] = []
        self.fields: List[str] = []
        self.numbers: List[str] = []  # fields used in arithmetic, which must be numbers

    def refuse(self) -> ValueError:
        if self.what == "parts":
            return ValueError(
                f"parts '{self.text}' can only use numbers, + - * /, brackets, fields written Table.field "
                "and 'x if condition else y'"
            )
        return ValueError(
            f"where '{self.text}' can only compare fields with values (== != < <= > >= in, not in, is None) "
            "joined by and, or, not"
        )

    def field(self, node: ast.AST, number: bool) -> bool:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            table, name = node.value.id, node.attr
        elif isinstance(node, ast.Name) and self.what == "where" and node.id not in ("None", "True", "False"):
            table, name = self.table or "", node.id
        else:
            return False
        self.tables.append(table)
        self.fields.append(name)
        if number:
            self.numbers.append(name)
        return True

    def number(self, node: ast.AST) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, _OPERATORS):
            self.number(node.left)
            self.number(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            self.number(node.operand)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return
        elif isinstance(node, ast.IfExp):
            self.condition(node.test)
            self.number(node.body)
            self.number(node.orelse)
        elif not self.field(node, number=True):
            raise self.refuse()

    def value(self, node: ast.AST) -> None:
        if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (str, int, float))):
            return
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if not all(isinstance(item, ast.Constant) for item in node.elts):
                raise self.refuse()
            return
        if not self.field(node, number=False):
            self.number(node)

    def condition(self, node: ast.AST) -> None:
        if isinstance(node, ast.BoolOp):
            for item in node.values:
                self.condition(item)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self.condition(node.operand)
        elif isinstance(node, ast.Compare) and all(isinstance(op, _COMPARE_OPS) for op in node.ops):
            for item in (node.left, *node.comparators):
                self.value(item)
        elif not self.field(node, number=False):  # a yes/no field on its own
            raise self.refuse()

    def parse(self, mode: str) -> ast.expr:
        try:
            body = ast.parse(self.text.strip(), mode="eval").body
        except SyntaxError as error:
            if self.what == "parts":
                raise ValueError(f"parts '{self.text}' isn't Table.field or a formula such as Line.quantity * Line.unit_price") from error
            raise ValueError(f"where '{self.text}' isn't a condition such as Line.status != 'denied'") from error
        self.number(body) if mode == "number" else self.condition(body)
        return body


def _part_formula(text: str) -> Tuple[str, ast.expr, List[str], List[str]]:
    """The table, parsed formula, fields read and fields used as numbers, of parts written as a formula.

    ``OrderItem.quantity * OrderItem.unit_price``, ``InvoiceLine.hours * InvoiceLine.rate + InvoiceLine.fee``
    or ``Txn.amount if Txn.kind == 'credit' else -Txn.amount``: the fields of a single table, each
    written ``Table.field``.
    """
    reader = _Reader(text, "parts")
    body = reader.parse("number")
    if not reader.fields:
        raise ValueError(f"parts '{text}' reads no field; write fields as Table.field")
    if len(set(reader.tables)) > 1:
        raise ValueError(f"parts '{text}' reads more than one table ({', '.join(sorted(set(reader.tables)))}); use the rows' own fields")
    return reader.tables[0], body, list(dict.fromkeys(reader.fields)), list(dict.fromkeys(reader.numbers))


def _where(text: str, table: str) -> Tuple[ast.expr, List[str], List[str]]:
    reader = _Reader(text, "where", table)
    body = reader.parse("condition")
    others = sorted({name for name in reader.tables if name != table})
    if others:
        raise ValueError(f"where '{text}' reads {', '.join(others)}; it can only read the {table} rows' own fields")
    return body, list(dict.fromkeys(reader.fields)), list(dict.fromkeys(reader.numbers))


def sum_rule(check: "ScenarioCheck", schemas: Mapping[str, Mapping[str, Any]]) -> SumRule:
    """The tables, fields and link a ``sum_matches`` check uses; ``ValueError`` if they don't fit."""
    aggregate = (check.aggregate or "sum").lower()
    compare = check.compare or "=="
    total_text = (check.total or "").strip()
    total_formula: Optional[ast.expr] = None
    if _SIMPLE_REFERENCE.match(total_text):
        total_table, total = _split_reference(total_text)
        total_fields = [total]
    else:
        # "Account.current_balance - Account.opening_balance": the first field is the one generation sets.
        reader = _Reader(total_text, "parts")
        try:
            total_formula = reader.parse("number")
        except ValueError:
            raise ValueError(f"total '{total_text}' isn't Table.field or a formula over one table's fields") from None
        if not reader.fields or len(set(reader.tables)) > 1 or any(isinstance(node, ast.IfExp) for node in ast.walk(total_formula)):
            raise ValueError(f"total '{total_text}' must read the fields of one table, with numbers, + - * / and brackets")
        total_table, total_fields = reader.tables[0], list(dict.fromkeys(reader.fields))
        total = total_fields[0]
    text = (check.parts or "").strip()
    formula: Optional[ast.expr] = None
    if aggregate == "count" and re.fullmatch(r"[A-Za-z_]\w*", text):
        part_table, part, part_fields, numeric = text, "", [], []
    elif _SIMPLE_REFERENCE.match(text):
        part_table, part = _split_reference(text)
        part_fields = [part]
        numeric = [] if aggregate == "count" else [part]
    else:
        if aggregate == "count":
            raise ValueError(f"a count's parts is the table whose rows it counts, such as OrderItem, or one Table.field; not '{text}'")
        part_table, formula, part_fields, numeric = _part_formula(text)
        part = text
    if part_table not in schemas:
        raise ValueError(f"unknown table '{part_table}'")
    where: Optional[ast.expr] = None
    where_text = (check.where or "").strip()
    if where_text:
        where, read, more = _where(where_text, part_table)
        part_fields = [*part_fields, *(name for name in read if name not in part_fields)]
        numeric = [*numeric, *more]
    weight: Optional[ast.expr] = None
    if check.weight:
        if aggregate != "avg":
            raise ValueError("weight only applies to an average (aggregate avg)")
        weight_table, weight, weight_fields, weight_numbers = _part_formula(check.weight)
        if weight_table != part_table:
            raise ValueError(f"weight '{check.weight}' must read the {part_table} rows' own fields")
        part_fields = [*part_fields, *(name for name in weight_fields if name not in part_fields)]
        numeric = [*numeric, *weight_numbers]
    totals = [(total_table, field) for field in total_fields]
    for table, field in (*totals, *((part_table, field) for field in part_fields)):
        if table not in schemas or field.startswith("__") or field not in schemas[table]:
            raise ValueError(f"unknown field '{table}.{field}'")
    for table, field in (*totals, *((part_table, field) for field in dict.fromkeys(numeric))):
        kind = _field_type(schemas[table][field])
        if kind not in _NUMBER_TYPES:
            raise ValueError(f"'{table}.{field}' is {kind}; expected a number")
    if total_table == part_table:
        raise ValueError("the total and the rows it adds up must be in different tables")
    for link, (parent, key) in _foreign_keys(schemas[part_table]).items():
        if parent == total_table:
            return SumRule(
                check.name, total_table, total, part_table, part, link, key, tuple(part_fields), formula,
                aggregate, where, where_text, compare, weight, total_formula, total_text, tuple(total_fields),
                None if check.empty is None else float(check.empty),
            )
    raise ValueError(f"'{part_table}' has no link to '{total_table}', so its rows can't be added up per {total_table}")


def _truthy(values: Any) -> pd.Series:
    if not isinstance(values, pd.Series):
        return values  # type: ignore[no-any-return]
    words = {"true": True, "yes": True, "y": True, "1": True, "false": False, "no": False, "n": False, "0": False, "": False}
    return values.map(
        lambda value: False if _is_missing(value)
        else words.get(value.strip().lower(), True) if isinstance(value, str) else bool(value)
    ).astype(bool)


def _compare(op: ast.cmpop, left: Any, right: Any, index: pd.Index) -> pd.Series:
    def series(value: Any) -> pd.Series:
        return value if isinstance(value, pd.Series) else pd.Series([value] * len(index), index=index, dtype=object)

    if isinstance(op, (ast.Is, ast.IsNot)) or (isinstance(op, (ast.Eq, ast.NotEq)) and (left is None or right is None)):
        other = right if left is None else left
        blank = series(other).map(_is_missing).astype(bool)
        return blank if isinstance(op, (ast.Is, ast.Eq)) else ~blank
    if isinstance(op, (ast.In, ast.NotIn)):
        choices = list(right) if isinstance(right, (list, tuple, set)) else []
        values = series(left)
        if choices and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in choices):
            found = _numbers(values).isin([float(item) for item in choices])
        else:
            found = values.map(lambda value: not _is_missing(value) and str(value) in {str(item) for item in choices}).astype(bool)
        return found if isinstance(op, ast.In) else ~found
    numeric = any(
        (isinstance(side, (int, float)) and not isinstance(side, bool))
        or (isinstance(side, pd.Series) and side.dtype.kind in "fi")
        for side in (left, right)
    )
    if any(isinstance(side, bool) for side in (left, right)):
        a, b = (_truthy(series(left)), _truthy(series(right)))
    elif numeric:
        a, b = _numbers(series(left)), _numbers(series(right))
    else:
        a = series(left).map(lambda value: None if _is_missing(value) else str(value))
        b = series(right).map(lambda value: None if _is_missing(value) else str(value))
    if isinstance(op, ast.Eq):
        result = a == b
    elif isinstance(op, ast.NotEq):
        result = a != b
    else:
        try:
            result = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}[type(op)] if numeric else (
                pd.Series([
                    x is not None and y is not None and {ast.Lt: x < y, ast.LtE: x <= y, ast.Gt: x > y, ast.GtE: x >= y}[type(op)]
                    for x, y in zip(a.tolist(), b.tolist())
                ], index=index)
            )
        except TypeError:
            result = pd.Series(False, index=index)
    return pd.Series(result, index=index).fillna(False).astype(bool)


def _evaluate(node: ast.AST, rows: pd.DataFrame, number: bool) -> Any:
    """A formula's numbers or a condition's yes/no for every row (blank numbers count as 0)."""
    if isinstance(node, ast.BinOp):
        left, right = _evaluate(node.left, rows, True), _evaluate(node.right, rows, True)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return ~_truthy(_evaluate(node.operand, rows, False))
        operand = _evaluate(node.operand, rows, True)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.IfExp):
        test = _truthy(_evaluate(node.test, rows, False))
        body = _evaluate(node.body, rows, True)
        orelse = _evaluate(node.orelse, rows, True)
        return pd.Series(np.where(test, body, orelse), index=rows.index, dtype=float)
    if isinstance(node, ast.BoolOp):
        parts = [_truthy(_evaluate(item, rows, False)) for item in node.values]
        result = parts[0]
        for item in parts[1:]:
            result = (result & item) if isinstance(node.op, ast.And) else (result | item)
        return result
    if isinstance(node, ast.Compare):
        result = pd.Series(True, index=rows.index)
        left = _evaluate(node.left, rows, False)
        for op, comparator in zip(node.ops, node.comparators):
            right = _evaluate(comparator, rows, False)
            result &= _compare(op, left, right, rows.index)
            left = right
        return result
    if isinstance(node, ast.Constant):
        return float(node.value) if number else node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [item.value for item in node.elts]  # type: ignore[attr-defined]
    name = node.attr if isinstance(node, ast.Attribute) else node.id  # type: ignore[attr-defined]
    return _numbers(rows[name]).fillna(0.0) if number else rows[name]


def part_values(rule: SumRule, rows: pd.DataFrame) -> pd.Series:
    """Each row's part: its field, or the formula worked out from its fields (blank fields count as 0)."""
    if rule.aggregate == "count":
        counted = rows[rule.part].map(lambda value: not _is_missing(value)) if rule.part else pd.Series(True, index=rows.index)
        return counted.astype(float)
    if rule.formula is None:
        values = _numbers(rows[rule.part])
        return values if rule.aggregate in ("min", "max", "avg") else values.fillna(0.0)
    result = _evaluate(rule.formula, rows, True)
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=rows.index, dtype=float)
    return result.astype(float).replace([math.inf, -math.inf], math.nan).fillna(0.0)


def selected(rule: SumRule, rows: pd.DataFrame) -> pd.Series:
    """Which rows the rule reads: those meeting its ``where``, or all of them."""
    if rule.where is None:
        return pd.Series(True, index=rows.index)
    return _truthy(_evaluate(rule.where, rows, False)).reindex(rows.index, fill_value=False)


def _constraints(spec: Any) -> Mapping[str, Any]:
    return field_constraints(spec)


def _decimals(spec: Any) -> int:
    if _field_type(spec) in _WHOLE_TYPES:
        return 0
    declared = _constraints(spec).get("decimals")
    try:
        return max(0, min(int(declared), 12)) if declared is not None else 2
    except (TypeError, ValueError):
        return 2


def _as_value(number: float, spec: Any) -> Any:
    # Halves round up, as databases and spreadsheets do (3.125 -> 3.13), not to even as round() does.
    places = _decimals(spec)
    try:
        rounded = float(Decimal(repr(float(number))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError, OverflowError):
        rounded = round(float(number), places)
    return int(rounded) if _field_type(spec) in _WHOLE_TYPES else rounded + 0.0


def _in_bounds(number: float, spec: Any) -> bool:
    limits = _constraints(spec)
    try:
        low, high = limits.get("min"), limits.get("max")
        return (low is None or number >= float(low)) and (high is None or number <= float(high))
    except (TypeError, ValueError):
        return True


def _numbers(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").astype(float)


def _sums(rule: SumRule, parts: pd.DataFrame) -> Dict[Any, float]:
    """Each parent key's roll-up over its rows. A parent whose rows all miss ``where`` sums and counts to 0
    and has no min, max or average."""
    linked = parts[parts[rule.link].notna()]
    values = part_values(rule, linked).where(selected(rule, linked))
    if rule.aggregate in ("sum", "count"):
        values = values.fillna(0.0)
    if rule.weight is not None:
        weights = pd.Series(_evaluate(rule.weight, linked, True), index=linked.index, dtype=float).where(values.notna())
        keys = linked[rule.link].tolist()
        totals = (values * weights).groupby(keys, sort=False).sum(min_count=1)
        sizes = weights.groupby(keys, sort=False).sum(min_count=1)
        return {
            key: total / sizes[key] for key, total in totals.to_dict().items()
            if not math.isnan(total) and not math.isnan(sizes[key]) and sizes[key] != 0
        }
    grouped = values.groupby(linked[rule.link].tolist(), sort=False)
    result = {"sum": grouped.sum, "count": grouped.sum, "min": grouped.min, "max": grouped.max, "avg": grouped.mean}[rule.aggregate]()
    return {key: value for key, value in result.to_dict().items() if not math.isnan(value)}


def expected(rule: SumRule, sums: Mapping[Any, float], key: Any) -> Optional[float]:
    """What a parent's total is checked against; None when there is nothing to check.

    A parent without rows below it sums and counts to 0, and has no lowest, highest or average.
    """
    if key in sums:
        return sums[key]
    if _is_missing(key):
        return None
    if rule.empty is not None:
        return rule.empty
    return 0.0 if rule.aggregate in ("sum", "count") else None


def total_values(rule: SumRule, parents: pd.DataFrame) -> pd.Series:
    """Each parent's total: its field, or the total's formula over its fields (NaN when the set field is blank)."""
    numbers = _numbers(parents[rule.total])
    if rule.total_formula is None:
        return numbers
    return pd.Series(_evaluate(rule.total_formula, parents, True), index=parents.index, dtype=float).where(numbers.notna())


def _meets(rule: SumRule, number: float, target: float, tolerance: float) -> bool:
    if math.isnan(number):
        return False
    if rule.compare == "<=":
        return number <= target + tolerance
    if rule.compare == ">=":
        return number >= target - tolerance
    return abs(number - target) <= tolerance


def _rollup_words(rule: SumRule, target: float) -> str:
    """The roll-up with its value, e.g. "its ClaimLine rows' billed_amount adds up to 120.5"."""
    rows = f"{rule.part_table} rows" + (f" where {rule.where_text}" if rule.where_text else "")
    number = _as_value(target, {"type": "integer" if rule.aggregate == "count" else "float"})
    if rule.aggregate == "count":
        return f"it has {number} {rows}" + (f" with a {rule.part}" if rule.part else "")
    if rule.aggregate in ("min", "max"):
        return f"the {'lowest' if rule.aggregate == 'min' else 'highest'} {rule.part} of its {rows} is {number}"
    return f"its {rows}' {rule.part} {'adds up to' if rule.aggregate == 'sum' else 'averages'} {number}"


def broken_sums(
    rule: SumRule, schemas: Mapping[str, Mapping[str, Any]], tables: Mapping[str, pd.DataFrame], row_id: str,
) -> List[Dict[str, Any]]:
    """Violations of one rule. A parent without any rows below it has nothing to add up and passes."""
    parents, parts = tables[rule.total_table], tables[rule.part_table]
    sums = _sums(rule, parts)
    spec = schemas[rule.total_table][rule.total]
    tolerance = 0.5 * 10 ** -_decimals(spec)
    ids = parents[row_id].tolist() if row_id in parents.columns else list(parents.index)
    broken = []
    for key, value, number, identifier in zip(
        parents[rule.key].tolist(), parents[rule.total].tolist(), total_values(rule, parents).tolist(), ids
    ):
        target = expected(rule, sums, key)
        if target is None:
            continue
        # A little slack for float error, which grows with the size of the sum.
        if not _meets(rule, number, target, tolerance + 1e-9 * max(1.0, abs(target))):
            shown = "missing" if _is_missing(value) else value if rule.total_formula is None else _as_value(number, spec)
            words = _rollup_words(rule, target)
            detail = {"==": f"but {words}", "<=": f"more than allowed: {words}", ">=": f"less than required: {words}"}[rule.compare]
            broken.append({
                "table": rule.total_table,
                "row": identifier,
                "rule": rule.name,
                "error": f"{rule.total_text or f'{rule.total_table}.{rule.total}'} is {shown}, {detail}.",
            })
    return broken


def _share(target: float, weights: Sequence[float], spec: Any) -> List[Any]:
    """Split ``target`` in proportion to ``weights`` so the rounded shares add up to it exactly."""
    unit = 10 ** _decimals(spec)
    whole = round(target * unit)
    base = sum(weights)
    if base <= 0 or any(weight < 0 for weight in weights):
        weights, base = [1.0] * len(weights), float(len(weights))
    exact = [whole * weight / base for weight in weights]
    shares = [math.floor(value) for value in exact]
    # The units lost by rounding down go to the rows that lost the most.
    for index in sorted(range(len(shares)), key=lambda i: shares[i] - exact[i])[: whole - sum(shares)]:
        shares[index] += 1
    return [_as_value(share / unit, spec) for share in shares]


class _Equation(NamedTuple):
    """A rule on one table's own numbers, e.g. ``total == subtotal + tax``."""

    check: "ScenarioCheck"
    difference: ast.expr
    condition: Optional[ast.expr]
    fields: List[str]  # in order of preference for which one to recalculate
    limit: Optional[str] = None  # "<=" or ">=": the difference only has to stay on that side of 0
    reads: Tuple[str, ...] = ()  # every field it reads, when more than ``fields``


def _band(node: ast.AST) -> Optional[ast.Compare]:
    """``x >= y - 0.01 and x <= y + 0.01`` (or ``y - 0.01 <= x <= y + 0.01``) read as ``x == y``."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And) and len(node.values) == 2 and all(
        isinstance(item, ast.Compare) and len(item.ops) == 1 for item in node.values
    ):
        pairs = [(item.left, item.ops[0], item.comparators[0]) for item in node.values]  # type: ignore[attr-defined]
    elif isinstance(node, ast.Compare) and len(node.ops) == 2:
        pairs = [(node.left, node.ops[0], node.comparators[0]), (node.comparators[0], node.ops[1], node.comparators[1])]
    else:
        return None
    flipped = {ast.Lt: ast.Gt, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.GtE: ast.LtE}
    bounds: Dict[str, Tuple[ast.expr, ast.expr]] = {}
    for left, op, right in pairs:
        if type(op) not in flipped:
            return None
        # Keep the bound on the right: x >= low, x <= high.
        if not (isinstance(right, ast.BinOp) and isinstance(right.op, (ast.Add, ast.Sub)) and isinstance(right.right, ast.Constant)):
            left, op, right = right, flipped[type(op)](), left
        side = "low" if isinstance(op, (ast.Gt, ast.GtE)) else "high"
        bounds[side] = (left, right)
    if set(bounds) != {"low", "high"}:
        return None
    (subject, low), (other, high) = bounds["low"], bounds["high"]
    if ast.dump(subject) != ast.dump(other):
        return None
    centres = []
    for bound, sign in ((low, ast.Sub), (high, ast.Add)):
        if not (isinstance(bound, ast.BinOp) and isinstance(bound.op, sign) and isinstance(bound.right, ast.Constant)
                and isinstance(bound.right.value, (int, float)) and 0 <= bound.right.value <= 1):
            return None
        centres.append(bound.left)
    if ast.dump(centres[0]) != ast.dump(centres[1]):
        return None
    return ast.Compare(left=subject, ops=[ast.Eq()], comparators=[centres[0]])


def _equations(definition: "ScenarioDefinition", table: str) -> List[_Equation]:
    from .engine import _parse_rule_expression

    own = [name for name in definition.schemas[table] if not name.startswith("__")]
    numeric = {name for name in own if _field_type(definition.schemas[table][name]) in _NUMBER_TYPES}
    found = []

    def own_field(node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id.lower() == table.lower():
            return node.attr
        return None

    def fields_in(node: ast.AST) -> Optional[List[str]]:
        """This table's fields in the node, or None when it reads anything else."""
        names: List[str] = []
        prefixes = {id(item.value) for item in ast.walk(node) if isinstance(item, ast.Attribute)}
        calls = {id(item.func) for item in ast.walk(node) if isinstance(item, ast.Call)}
        for item in ast.walk(node):
            if id(item) in prefixes or id(item) in calls or not isinstance(item, (ast.Name, ast.Attribute)):
                continue
            name = own_field(item)
            if name in own:
                names.append(str(name))
            elif not (isinstance(item, ast.Name) and item.id.lower() in ("none", "null", "true", "false")):
                return None
        return names

    for check in definition.checks:
        text = check.expression or check.assertion
        if check.kind not in ("custom_rule", "semantic_invariant") or (check.table or "").lower() != table.lower() or not text:
            continue
        try:
            body = _parse_rule_expression(text).body
            condition = _parse_rule_expression(check.condition).body if check.condition and not check.expression else None
        except ValueError:
            continue
        body = _band(body) or body
        if not isinstance(body, ast.Compare) or len(body.ops) != 1:
            continue
        left, right = body.left, body.comparators[0]
        limit: Optional[str] = None
        if isinstance(body.ops[0], ast.Eq):
            difference: ast.expr = ast.BinOp(left=left, op=ast.Sub(), right=right)
            alone = [own_field(left), own_field(right)]
        elif isinstance(body.ops[0], (ast.LtE, ast.GtE)) and own_field(left) in numeric:
            # total_paid <= total_allowed: when the right side moves, the field on the left follows it.
            difference = ast.BinOp(left=left, op=ast.Sub(), right=right)
            limit = "<=" if isinstance(body.ops[0], ast.LtE) else ">="
            alone = [own_field(left)]
        elif (  # abs(total - (subtotal + tax)) < 0.01
            isinstance(body.ops[0], (ast.Lt, ast.LtE)) and isinstance(left, ast.Call) and isinstance(left.func, ast.Name)
            and left.func.id == "abs" and len(left.args) == 1 and isinstance(left.args[0], ast.BinOp)
            and isinstance(left.args[0].op, ast.Sub) and isinstance(right, ast.Constant)
        ):
            difference = left.args[0]
            alone = [own_field(left.args[0].left), own_field(left.args[0].right)]
        else:
            continue
        names = fields_in(difference)
        if not names or not set(names) <= numeric or (condition is not None and fields_in(condition) is None):
            continue
        if limit:
            found.append(_Equation(check, difference, condition, [str(alone[0])], limit, tuple(dict.fromkeys(names))))
            continue
        order = [name for name in alone if name] + list(reversed(names))
        found.append(_Equation(check, difference, condition, list(dict.fromkeys(order))))
    return found


class SumKeeper:
    """Applies a scenario's ``sum_matches`` checks while its tables are being made.

    Totals are generated before the rows below them, so once those rows exist each total is set to
    their sum, and the numbers calculated from it (``total == subtotal + tax``) follow. Where the
    total is fixed by the plan, or the new one breaks another check or its limits, the rows are
    scaled to add up to the total instead.
    """

    def __init__(self, definition: "ScenarioDefinition", planned: Mapping[str, pd.DataFrame]):
        self.definition = definition
        self.rules = [sum_rule(check, definition.schemas) for check in definition.checks if check.kind == "sum_matches"]
        self.planned = planned
        self._fixed: Dict[Cell, pd.Series] = {}

    def fixed(self, table: str, field: str) -> pd.Series:
        """Rows whose value the plan set (keys, path values, dates)."""
        if (table, field) not in self._fixed:
            self._fixed[(table, field)] = self.planned[table][field].notna().reset_index(drop=True)
        return self._fixed[(table, field)]

    def apply(self, tables: Dict[str, pd.DataFrame], table: str, done: Set[str]) -> None:
        """Make the totals over ``table``, which was just generated, add up."""
        if not any(rule.part_table == table and rule.total_table in done for rule in self.rules):
            return
        instance = self.definition.instance_id_field
        before: Dict[Cell, pd.Series] = {}
        self._totals_from_rows(tables, table, done, before)
        touched = {*before, *((rule.part_table, field) for rule in self.rules if rule.part_table == table for field in rule.part_fields)}
        problems = self._problems(tables, done, touched)
        if not problems or instance not in tables[table].columns:
            return

        # Try the other way round, but only for the instances with a problem.
        def part_of(frame: pd.DataFrame) -> pd.DataFrame:
            return frame[frame[instance].astype(str).isin(set(problems))].copy() if instance in frame.columns else frame

        trial = {name: part_of(frame) for name, frame in tables.items() if name in done}
        for (name, field), original in before.items():
            if instance in trial[name].columns:
                trial[name][field] = original.loc[trial[name].index]
        changed = self._rows_from_totals(trial, table, done)
        after = self._problems(trial, done, touched | changed)
        better = {key for key, count in problems.items() if after.get(key, 0) < count}
        if not better:
            return
        for name, field in {*before, *changed}:
            if instance not in trial[name].columns:
                continue
            frame = trial[name]
            chosen = frame.index[frame[instance].astype(str).isin(better)]
            tables[name].loc[chosen, field] = frame.loc[chosen, field]

    def _totals_from_rows(
        self, tables: Dict[str, pd.DataFrame], table: str, done: Set[str], before: Dict[Cell, pd.Series],
    ) -> None:
        # Links can't go in a circle, so this ends at the topmost total.
        waiting = [table]
        for _ in range(4 * len(self.definition.schemas)):
            if not waiting:
                break
            current = waiting.pop(0)
            updated: Dict[str, Dict[str, Set[int]]] = {}
            for rule in self.rules:
                if rule.part_table != current or rule.total_table not in done:
                    continue
                parents = tables[rule.total_table]
                spec = self.definition.schemas[rule.total_table][rule.total]
                sums = _sums(rule, tables[current])
                targets = [expected(rule, sums, key) for key in parents[rule.key].tolist()]
                if rule.total_formula is not None:
                    targets = self._solved(rule, parents, targets, spec)
                new = [
                    value if fixed else self._settled(rule, value, target, spec)
                    for target, value, fixed in zip(targets, parents[rule.total].tolist(), self.fixed(rule.total_table, rule.total))
                ]
                rows = self._store(tables, rule.total_table, rule.total, new, before)
                if rows:
                    updated.setdefault(rule.total_table, {}).setdefault(rule.total, set()).update(rows)
            for parent, fields in updated.items():
                self._recalculate(tables, parent, fields, before)
                if parent not in waiting:
                    waiting.append(parent)

    @staticmethod
    def _solved(rule: SumRule, parents: pd.DataFrame, targets: List[Optional[float]], spec: Any) -> List[Optional[float]]:
        """For a total written as a formula, the value of its first field that makes the formula meet its target.

        ``Account.current_balance - Account.opening_balance`` == the signed sum of its transactions sets
        current_balance to opening_balance plus that sum. A limit that already holds keeps the value.
        """
        def at(value: float) -> pd.Series:
            trial = parents.copy()
            trial[rule.total] = value
            return pd.Series(_evaluate(rule.total_formula, trial, True), index=parents.index, dtype=float)  # type: ignore[arg-type]

        offset, slope = at(0.0), at(1.0) - at(0.0)
        current = total_values(rule, parents).tolist()
        tolerance = 0.5 * 10 ** -_decimals(spec)
        solved: List[Optional[float]] = []
        for target, base, step, now in zip(targets, offset.tolist(), slope.tolist(), current):
            if target is None or math.isnan(base) or math.isnan(step) or abs(step) < 1e-12:
                solved.append(None)
            elif rule.compare != "==" and _meets(rule, now, target, tolerance):
                solved.append(None)
            else:
                solved.append((target - base) / step)
        # The solved value is the field itself, so compare it as equal.
        return solved

    @staticmethod
    def _settled(rule: SumRule, value: Any, target: Optional[float], spec: Any) -> Any:
        """A total that meets its rule: the roll-up itself, or for a limit, the value when within it."""
        if target is None:
            return value
        new = _as_value(target, spec)
        if rule.compare == "==" or rule.total_formula is not None or _is_missing(value):
            return new
        try:
            number = float(value)
        except (TypeError, ValueError):
            return new
        if math.isnan(number):
            return new
        tolerance = 0.5 * 10 ** -_decimals(spec)
        return value if _meets(rule, number, target, tolerance) else new

    @staticmethod
    def _store(
        tables: Dict[str, pd.DataFrame], table: str, field: str, new: List[Any], before: Dict[Cell, pd.Series],
    ) -> Set[int]:
        """Write a column and return the positions that changed, keeping the first original."""
        old = tables[table][field]
        changed = {
            position for position, (a, b) in enumerate(zip(old.tolist(), new))
            if not (_is_missing(a) and _is_missing(b)) and (_is_missing(a) or _is_missing(b) or a != b)
        }
        if changed:
            before.setdefault((table, field), old.copy())
            tables[table][field] = pd.Series(new, index=old.index, dtype=object)
        return changed

    def _recalculate(
        self, tables: Dict[str, pd.DataFrame], table: str, updated: Dict[str, Set[int]], before: Dict[Cell, pd.Series],
    ) -> None:
        """Recalculate the numbers a rule derives from changed totals, e.g. the total after its subtotal."""
        from .engine import _RestrictedExpressionEvaluator

        schema = self.definition.schemas[table]
        equations = _equations(self.definition, table)
        keys = set(_primary_key_fields(schema)) | set(_foreign_keys(schema))
        # Totals with rows of their own are never recalculated: their rows decide them.
        owned = keys | {rule.total for rule in self.rules if rule.total_table == table and rule.compare == "=="}
        columns = {name: tables[table][name].tolist() for name in {f for eq in equations for f in (*eq.fields, *eq.reads)}}
        conditions = {
            name for eq in equations if eq.condition is not None
            for node in ast.walk(eq.condition)
            for name in [getattr(node, "attr", None) or getattr(node, "id", None)] if name in schema
        }
        columns.update({name: tables[table][name].tolist() for name in conditions - set(columns)})
        new: Dict[str, List[Any]] = {}
        for position in sorted(set().union(*updated.values())):
            values = {name: None if _is_missing(column[position]) else column[position] for name, column in columns.items()}
            moved = {name for name, rows in updated.items() if position in rows}
            left = list(equations)
            progress = True
            while progress:
                progress = False
                for equation in list(left):
                    if not moved & set(equation.reads or equation.fields):
                        continue
                    target = self._solve(equation, values, moved | owned, table, position, _RestrictedExpressionEvaluator)
                    left.remove(equation)
                    progress = True
                    if target is not None:
                        name, value = target
                        values[name] = value
                        moved.add(name)
                        new.setdefault(name, list(columns[name]))[position] = value
        for name, values_now in new.items():
            rows = self._store(tables, table, name, values_now, before)
            updated.setdefault(name, set()).update(rows)

    def _solve(
        self, equation: _Equation, values: Dict[str, Any], settled: Set[str], table: str, position: int, evaluator: Any,
    ) -> Optional[Tuple[str, Any]]:
        """The field to change, and its new value, so the equation holds; None if it holds or can't."""
        def gap(changes: Mapping[str, Any]) -> float:
            scope = {**values, **changes}
            return float(evaluator({**scope, table: scope}, table_name=table).visit(equation.difference))

        try:
            if equation.condition is not None and not evaluator({**values, table: values}, table_name=table).visit(equation.condition):
                return None
            current = gap({})
            if abs(current) < 1e-6 or (equation.limit == "<=" and current <= 0) or (equation.limit == ">=" and current >= 0):
                return None
        except (TypeError, ValueError, ArithmeticError, NameError):
            return None
        for name in equation.fields:
            if name in settled or values.get(name) is None or bool(self.fixed(table, name).iloc[position]):
                continue
            spec = self.definition.schemas[table][name]
            try:
                start = float(values[name])
                # Linear in this field: one step up gives the slope.
                slope = gap({name: start + 1000.0}) - current
                if abs(slope) < 1e-9:
                    continue
                value = _as_value(start - current * 1000.0 / slope, spec)
                if abs(gap({name: value})) > 10 ** -_decimals(spec) or not _in_bounds(value, spec) or (value < 0 <= start):
                    continue
            except (TypeError, ValueError, ArithmeticError, NameError):
                continue
            return name, value
        return None

    def _rows_from_totals(self, tables: Dict[str, pd.DataFrame], table: str, done: Set[str]) -> Set[Cell]:
        """Scale the rows of ``table`` so they add up to the totals above them."""
        changed: Set[Cell] = set()
        for rule in self.rules:
            # A formula's rows aren't scaled: which of its fields would change is a business choice.
            # Nor counts, averages, limits or rows picked by a condition.
            if rule.part_table != table or rule.total_table not in done or not rule.scalable:
                continue
            parents, rows = tables[rule.total_table], tables[table]
            totals = dict(zip(parents[rule.key].tolist(), _numbers(parents[rule.total]).tolist()))
            spec = self.definition.schemas[table][rule.part]
            fixed = self.fixed(table, rule.part).loc[rows.index].tolist()
            numbers = _numbers(rows[rule.part]).fillna(0.0).tolist()
            values = rows[rule.part].tolist()
            by_parent: Dict[Any, List[int]] = {}
            for position, key in enumerate(rows[rule.link].tolist()):
                by_parent.setdefault(key, []).append(position)
            for key, positions in by_parent.items():
                total = totals.get(key)
                free = [position for position in positions if not fixed[position]]
                if total is None or math.isnan(total) or not free:
                    continue
                rest = total - sum(numbers[position] for position in positions if fixed[position])
                for position, value in zip(free, _share(rest, [numbers[position] for position in free], spec)):
                    values[position] = value
            rows[rule.part] = pd.Series(values, index=rows.index, dtype=object)
            changed.add((table, rule.part))
        return changed

    def _problems(self, tables: Mapping[str, pd.DataFrame], done: Set[str], touched: Set[Cell]) -> Dict[str, int]:
        """Broken checks and limits per instance, counting only those that read a touched field."""
        from .engine import ScenarioEngine, _reads_any

        instance = self.definition.instance_id_field
        names = {
            check.name for check in self.definition.checks
            if check.tables() <= done and any(_reads_any(check, table, {field}) for table, field in touched)
        }
        counts: Dict[str, int] = {}
        ready = {name: frame for name, frame in tables.items() if name in done}
        for result in ScenarioEngine.evaluate_checks(self.definition, ready, only=names):
            for detail in result["details"]:
                if detail["row"] not in (None, "N/A"):
                    counts[str(detail["row"])] = counts.get(str(detail["row"]), 0) + 1
        for table, field in touched:
            spec = self.definition.schemas[table][field]
            frame = tables[table]
            if not {"min", "max"} & set(_constraints(spec)) or instance not in frame.columns:
                continue
            for row, number in zip(frame[instance].tolist(), _numbers(frame[field]).tolist()):
                if not math.isnan(number) and not _in_bounds(number, spec):
                    counts[str(row)] = counts.get(str(row), 0) + 1
        return counts
