"""Keep totals equal to the sum of the rows below them, e.g. a claim's total and its lines."""

from __future__ import annotations

import ast
import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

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


class SumRule(NamedTuple):
    """A resolved ``sum_matches`` check: ``total`` of each parent row is the sum of ``part`` over its rows."""

    name: str
    total_table: str
    total: str
    part_table: str
    part: str  # the field added up, or the formula's text, e.g. "quantity * unit_price"
    link: str  # the part table's foreign key
    key: str  # the parent field it points at
    part_fields: Tuple[str, ...] = ()  # the part table's fields it reads
    formula: Optional[ast.expr] = None  # set when each row's part is worked out from its fields


_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


def _part_formula(text: str) -> Tuple[str, ast.expr, List[str]]:
    """The table, parsed formula and fields of parts written as arithmetic over one table's fields.

    ``OrderItem.quantity * OrderItem.unit_price`` or ``InvoiceLine.hours * InvoiceLine.rate + InvoiceLine.fee``:
    numbers, + - * /, brackets and the fields of a single table, each written ``Table.field``.
    """
    try:
        body = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"parts '{text}' isn't Table.field or a formula such as Line.quantity * Line.unit_price") from error
    tables: List[str] = []
    fields: List[str] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, _OPERATORS):
            visit(node.left)
            visit(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            visit(node.operand)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            tables.append(node.value.id)
            fields.append(node.attr)
        else:
            raise ValueError(
                f"parts '{text}' can only use numbers, + - * /, brackets and fields written Table.field"
            )

    visit(body)
    if not fields:
        raise ValueError(f"parts '{text}' reads no field; write fields as Table.field")
    if len(set(tables)) > 1:
        raise ValueError(f"parts '{text}' reads more than one table ({', '.join(sorted(set(tables)))}); use the rows' own fields")
    return tables[0], body, list(dict.fromkeys(fields))


def sum_rule(check: "ScenarioCheck", schemas: Mapping[str, Mapping[str, Any]]) -> SumRule:
    """The tables, fields and link a ``sum_matches`` check uses; ``ValueError`` if they don't fit."""
    total_table, total = _split_reference(check.total or "")
    text = (check.parts or "").strip()
    formula: Optional[ast.expr] = None
    if _SIMPLE_REFERENCE.match(text):
        part_table, part = _split_reference(text)
        part_fields = [part]
    else:
        part_table, formula, part_fields = _part_formula(text)
        part = text
    for table, field in ((total_table, total), *((part_table, field) for field in part_fields)):
        if table not in schemas or field.startswith("__") or field not in schemas[table]:
            raise ValueError(f"unknown field '{table}.{field}'")
        kind = _field_type(schemas[table][field])
        if kind not in _NUMBER_TYPES:
            raise ValueError(f"'{table}.{field}' is {kind}; expected a number")
    if total_table == part_table:
        raise ValueError("the total and the rows it adds up must be in different tables")
    for link, (parent, key) in _foreign_keys(schemas[part_table]).items():
        if parent == total_table:
            return SumRule(check.name, total_table, total, part_table, part, link, key, tuple(part_fields), formula)
    raise ValueError(f"'{part_table}' has no link to '{total_table}', so its rows can't be added up per {total_table}")


def part_values(rule: SumRule, rows: pd.DataFrame) -> pd.Series:
    """Each row's part: its field, or the formula worked out from its fields (blank fields count as 0)."""
    if rule.formula is None:
        return _numbers(rows[rule.part]).fillna(0.0)

    def value(node: ast.AST) -> Any:
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        if isinstance(node, ast.UnaryOp):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.Constant):
            return float(node.value)
        return _numbers(rows[node.attr]).fillna(0.0)  # type: ignore[attr-defined]

    result = value(rule.formula)
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=rows.index, dtype=float)
    return result.replace([math.inf, -math.inf], math.nan).fillna(0.0)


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
    rounded = round(float(number), _decimals(spec))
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
    linked = parts[parts[rule.link].notna()]
    return part_values(rule, linked).groupby(linked[rule.link].tolist(), sort=False).sum().to_dict()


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
        parents[rule.key].tolist(), parents[rule.total].tolist(), _numbers(parents[rule.total]).tolist(), ids
    ):
        expected = sums.get(key)
        if expected is None:
            continue
        # A little slack for float error, which grows with the size of the sum.
        if math.isnan(number) or abs(number - expected) > tolerance + 1e-9 * max(1.0, abs(expected)):
            shown = "missing" if _is_missing(value) else value
            broken.append({
                "table": rule.total_table,
                "row": identifier,
                "rule": rule.name,
                "error": (
                    f"{rule.total_table}.{rule.total} is {shown}, but its {rule.part_table} rows' "
                    f"{rule.part} adds up to {_as_value(expected, {'type': 'float'})}."
                ),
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
        if not isinstance(body, ast.Compare) or len(body.ops) != 1:
            continue
        left, right = body.left, body.comparators[0]
        if isinstance(body.ops[0], ast.Eq):
            difference: ast.expr = ast.BinOp(left=left, op=ast.Sub(), right=right)
            alone = [own_field(left), own_field(right)]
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
                new = [
                    value if fixed or key not in sums else _as_value(sums[key], spec)
                    for key, value, fixed in zip(
                        parents[rule.key].tolist(), parents[rule.total].tolist(), self.fixed(rule.total_table, rule.total)
                    )
                ]
                rows = self._store(tables, rule.total_table, rule.total, new, before)
                if rows:
                    updated.setdefault(rule.total_table, {}).setdefault(rule.total, set()).update(rows)
            for parent, fields in updated.items():
                self._recalculate(tables, parent, fields, before)
                if parent not in waiting:
                    waiting.append(parent)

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
        owned = keys | {rule.total for rule in self.rules if rule.total_table == table}
        columns = {name: tables[table][name].tolist() for name in {f for eq in equations for f in eq.fields}}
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
                    if not moved & set(equation.fields):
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
            if abs(current) < 1e-6:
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
            if rule.part_table != table or rule.total_table not in done or rule.formula is not None:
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
