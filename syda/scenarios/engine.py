"""Scenario orchestration built on top of Syda's existing table generator.

The engine plans workflow structure deterministically, delegates unconstrained field
synthesis to the configured Syda provider, and validates the merged result.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import ast
from collections import Counter
import math
from numbers import Real
import random
import re
import pandas as pd

from ..codegen_sandbox import CodegenRunnerUnavailable
from .. import ready_made
from ..output import save_dataframes
from ..schemas import field_constraints, longest_allowed
from ._utils import (
    _ROW_KEY_FIELD,
    _allocate_path_counts,
    _build_assignments,
    _field_type,
    _foreign_keys,
    _identity_fields,
    _json_safe,
    _known_record,
    _planned_identity,
    _primary_key_fields,
    _scenario_enrichment_prompt,
    _scenario_prompt,
    _scenario_row_keys,
    _schema_fields,
    _slugify,
    _split_reference,
    _values_equal,
)
from ._sums import SumKeeper, broken_sums, sum_rule
from .models import (
    ScenarioCheck,
    ScenarioDefinition,
    ScenarioGenerationResult,
    ScenarioPath,
    ScenarioPlan,
    ScenarioPlanSummary,
    ViolationReport,
)


class TableGenerator(Protocol):
    """The existing Syda generator surface required by ``ScenarioEngine``."""

    def generate_for_schemas(
        self,
        schemas: Any,
        prompts: Optional[Dict[str, str]] = None,
        sample_sizes: Optional[Dict[str, int]] = None,
        **kwargs: Any,
    ) -> Dict[str, pd.DataFrame]: ...


def _is_missing(value: Any) -> bool:
    """Check scalar nulls without treating a collection as a Boolean array."""
    return value is None or (
        pd.api.types.is_scalar(value) and bool(pd.isna(value))
    )


class ScenarioValidationError(ValueError):
    """Generation failed causal validation; the rejected result is diagnostic only."""

    def __init__(self, result: ScenarioGenerationResult):
        self.result = result
        self.violations = result.violations
        super().__init__(
            f"Scenario failed causal validation with {len(self.violations)} violation(s)."
        )


def _reads_any(check: ScenarioCheck, table: str, fields: Set[str]) -> bool:
    """Whether a check reads one of ``table``'s ``fields``."""
    if check.kind in ("allowed_values", "state_machine", "state_transition"):
        return (check.table or "").lower() == table.lower() and check.field in fields
    if check.kind == "temporal_order":
        references = check.chain or [check.before, check.after]
        return any(
            reference and "." in reference and reference.split(".", 1)[0].lower() == table.lower()
            and reference.split(".", 1)[1] in fields
            for reference in references
        )
    if check.kind == "sum_matches":
        references = {
            *re.findall(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", check.total or ""),
            *re.findall(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", check.parts or ""),
            *re.findall(r"[A-Za-z_]\w*\.[A-Za-z_]\w*", check.weight or ""),
        }
        if check.where:
            rows = (check.parts or "").split(".", 1)[0].strip()
            # Bare names in ``where`` are the counted rows' own fields; words inside quotes are values.
            unquoted = re.sub(r"'[^']*'|\"[^\"]*\"", " ", check.where)
            references |= {
                name if "." in name else f"{rows}.{name}"
                for name in re.findall(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?", unquoted)
            }
        return any(f"{table}.{field}" in references for field in fields)
    text = " ".join(part for part in (check.expression, check.condition, check.assertion) if part)
    return any(re.search(rf"\b{re.escape(field)}\b", text) for field in fields)


def _same_value(left: Any, right: Any) -> bool:
    """Equality that ignores float error: 0.1 + 0.2 is 0.3 in a rule about amounts."""
    if isinstance(left, float) or isinstance(right, float):
        if isinstance(left, Real) and isinstance(right, Real):
            return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-6)
    return left == right


class _RestrictedExpressionEvaluator(ast.NodeVisitor):
    """Safely evaluates expressions for semantic invariants and custom rules without using eval().
    Prevents arbitrary code execution and restricts syntax to safe comparisons, logic, and arithmetic.
    """

    ALLOWED_BUILTINS: Dict[str, Callable[..., Any]] = {
        "abs": lambda x: abs(x) if not _is_missing(x) else None,
        "min": lambda *args: min([x for x in (args[0] if len(args) == 1 and isinstance(args[0], (list, tuple, set)) else args) if not _is_missing(x)]) if any(not _is_missing(x) for x in (args[0] if len(args) == 1 and isinstance(args[0], (list, tuple, set)) else args)) else None,
        "max": lambda *args: max([x for x in (args[0] if len(args) == 1 and isinstance(args[0], (list, tuple, set)) else args) if not _is_missing(x)]) if any(not _is_missing(x) for x in (args[0] if len(args) == 1 and isinstance(args[0], (list, tuple, set)) else args)) else None,
        "round": lambda x, n=0: round(x, n) if not _is_missing(x) else None,
        "len": lambda x: len(x) if not _is_missing(x) else 0,
        "str": lambda x: "" if _is_missing(x) else str(x),
        "int": lambda x: int(x) if not _is_missing(x) else 0,
        "float": lambda x: float(x) if not _is_missing(x) else 0.0,
        "bool": bool,
        "any": any,
        "all": all,
        "lower": lambda x: str(x).lower() if not _is_missing(x) else "",
        "upper": lambda x: str(x).upper() if not _is_missing(x) else "",
        "strip": lambda x: str(x).strip() if not _is_missing(x) else "",
        "is_none": lambda x: _is_missing(x),
    }

    SAFE_METHODS = {
        "lower", "upper", "strip", "lstrip", "rstrip",
        "startswith", "endswith", "replace", "split",
        "isdigit", "isalpha", "isalnum", "get", "isoformat"
    }

    def __init__(self, scope: Dict[str, Any], table_name: Optional[str] = None):
        self.scope = scope
        self.table_name = table_name

    def eval(self, expr: str) -> Any:
        return self.visit(_parse_rule_expression(expr).body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        name = node.id
        if name in self.scope:
            return self.scope[name]
        if name in self.ALLOWED_BUILTINS:
            return self.ALLOWED_BUILTINS[name]
        if name.lower() in _RULE_CONSTANTS:
            return _RULE_CONSTANTS[name.lower()]
        raise NameError(f"Field or identifier '{name}' is not defined")

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        if node.attr.startswith("_"):
            raise ValueError(f"Access to private attribute '{node.attr}' is forbidden")

        if isinstance(node.value, ast.Name):
            tbl = node.value.id
            col = node.attr
            for t_candidate in (tbl, tbl.lower()):
                if t_candidate in self.scope and isinstance(self.scope[t_candidate], (dict, Mapping)):
                    scope_dict = self.scope[t_candidate]
                    if col in scope_dict:
                        return scope_dict[col]
                    for k in scope_dict:
                        if k.lower() == col.lower():
                            return scope_dict[k]
            if self.table_name and tbl.lower() == self.table_name.lower():
                if col in self.scope:
                    return self.scope[col]
                for k in self.scope:
                    if k.lower() == col.lower():
                        return self.scope[k]
            for candidate in (f"{col}_{tbl}", f"{tbl}_{col}", f"{col}_{tbl.lower()}", f"{tbl.lower()}_{col}"):
                if candidate in self.scope:
                    return self.scope[candidate]

        val = self.visit(node.value)
        if isinstance(val, (dict, Mapping)):
            if node.attr in val:
                return val[node.attr]
            for k in val:
                if str(k).lower() == node.attr.lower():
                    return val[k]
            raise KeyError(f"Key '{node.attr}' not found")
        if hasattr(val, node.attr):
            return getattr(val, node.attr)
        raise AttributeError(f"Attribute '{node.attr}' not found")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.Not):
            return not bool(operand)
        elif isinstance(node.op, ast.USub):
            return -operand if operand is not None and not pd.isna(operand) else None
        elif isinstance(node.op, ast.UAdd):
            return +operand if operand is not None and not pd.isna(operand) else None
        elif isinstance(node.op, ast.Invert):
            return ~operand if operand is not None and not pd.isna(operand) else None
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if left is None or right is None or pd.isna(left) or pd.isna(right):
            return None
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if right == 0 or right == 0.0:
                raise ValueError("Division by zero in rule expression")
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            elif isinstance(node.op, ast.Sub):
                return left - right
            elif isinstance(node.op, ast.Mult):
                return left * right
            elif isinstance(node.op, ast.Div):
                return left / right
            elif isinstance(node.op, ast.FloorDiv):
                return left // right
            elif isinstance(node.op, ast.Mod):
                return left % right
            elif isinstance(node.op, ast.Pow):
                return left ** right
        except TypeError as e:
            raise ValueError(f"Type error in binary operation ({type(node.op).__name__}): {e}")
        raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        if isinstance(node.op, ast.And):
            val = True
            for val_node in node.values:
                val = self.visit(val_node)
                if not val:
                    return val
            return val
        elif isinstance(node.op, ast.Or):
            val = False
            for val_node in node.values:
                val = self.visit(val_node)
                if val:
                    return val
            return val
        raise ValueError(f"Unsupported boolean operator: {type(node.op).__name__}")

    def visit_Compare(self, node: ast.Compare) -> Any:
        left = self.visit(node.left)
        for op, comparator_node in zip(node.ops, node.comparators):
            right = self.visit(comparator_node)
            res = False

            # Normalize date vs datetime / Timestamp / ISO date string comparisons
            norm_left, norm_right = left, right
            if (
                isinstance(left, (date, datetime, pd.Timestamp))
                or isinstance(right, (date, datetime, pd.Timestamp))
            ):
                if isinstance(left, str) or isinstance(right, str) or type(left) is not type(right):
                    ts_l = pd.to_datetime(left, errors="coerce", utc=True)
                    ts_r = pd.to_datetime(right, errors="coerce", utc=True)
                    if (
                        pd.notna(ts_l) and pd.notna(ts_r)
                        and isinstance(ts_l, pd.Timestamp) and isinstance(ts_r, pd.Timestamp)
                    ):
                        norm_left, norm_right = ts_l, ts_r

            if isinstance(op, ast.Eq):
                res = _same_value(norm_left, norm_right)
            elif isinstance(op, ast.NotEq):
                res = not _same_value(norm_left, norm_right)
            elif isinstance(op, ast.Lt):
                if norm_left is None or norm_right is None or pd.isna(norm_left) or pd.isna(norm_right):
                    res = False
                else:
                    res = (norm_left < norm_right)
            elif isinstance(op, ast.LtE):
                if norm_left is None or norm_right is None or pd.isna(norm_left) or pd.isna(norm_right):
                    res = False
                else:
                    res = (norm_left <= norm_right)
            elif isinstance(op, ast.Gt):
                if norm_left is None or norm_right is None or pd.isna(norm_left) or pd.isna(norm_right):
                    res = False
                else:
                    res = (norm_left > norm_right)
            elif isinstance(op, ast.GtE):
                if norm_left is None or norm_right is None or pd.isna(norm_left) or pd.isna(norm_right):
                    res = False
                else:
                    res = (norm_left >= norm_right)
            elif isinstance(op, ast.Is):
                res = (left is right)
            elif isinstance(op, ast.IsNot):
                res = (left is not right)
            elif isinstance(op, ast.In):
                if left is None or pd.isna(left) or right is None:
                    res = False
                else:
                    try:
                        res = (left in right)
                    except TypeError:
                        res = False
            elif isinstance(op, ast.NotIn):
                if left is None or pd.isna(left) or right is None:
                    res = True
                else:
                    try:
                        res = (left not in right)
                    except TypeError:
                        res = True
            else:
                raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
            if not res:
                return False
            left = right
        return True

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        test_val = self.visit(node.test)
        if bool(test_val):
            return self.visit(node.body)
        else:
            return self.visit(node.orelse)

    def visit_Call(self, node: ast.Call) -> Any:
        args = [self.visit(arg) for arg in node.args]
        kwargs: Dict[str, Any] = {
            kw.arg: self.visit(kw.value) for kw in node.keywords if kw.arg is not None
        }
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name not in self.ALLOWED_BUILTINS:
                raise ValueError(f"Calling function '{func_name}' is not permitted in rules")
            func = self.ALLOWED_BUILTINS[func_name]
            return func(*args, **kwargs)
        elif isinstance(node.func, ast.Attribute):
            method_name = node.func.attr
            if method_name.startswith("_") or method_name not in self.SAFE_METHODS:
                raise ValueError(f"Method '{method_name}' is not permitted in rules")
            obj = self.visit(node.func.value)
            if obj is None or (isinstance(obj, float) and pd.isna(obj)):
                return None
            if hasattr(obj, method_name):
                method = getattr(obj, method_name)
                return method(*args, **kwargs)
            return None
        raise ValueError("Only whitelisted standalone functions and safe methods may be called")

    def visit_JoinedStr(self, node: ast.JoinedStr) -> str:
        return "".join(str(self.visit(val)) for val in node.values)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> Any:
        return self.visit(node.value)

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        val = self.visit(node.value)
        slice_val = self.visit(node.slice)
        if val is None:
            return None
        if isinstance(val, (dict, Mapping)):
            return val.get(slice_val)
        if isinstance(val, (list, tuple)) and isinstance(slice_val, int):
            if 0 <= slice_val < len(val):
                return val[slice_val]
            return None
        return val[slice_val]

    def visit_List(self, node: ast.List) -> List[Any]:
        return [self.visit(elt) for elt in node.elts]

    def visit_Tuple(self, node: ast.Tuple) -> Tuple[Any, ...]:
        return tuple(self.visit(elt) for elt in node.elts)

    def visit_Set(self, node: ast.Set) -> Set[Any]:
        return {self.visit(elt) for elt in node.elts}

    def visit_Dict(self, node: ast.Dict) -> Dict[Any, Any]:
        return {self.visit(k): self.visit(v) for k, v in zip(node.keys, node.values) if k is not None}

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Disallowed expression syntax in rule: {type(node).__name__}")


_RULE_CONSTANTS: Dict[str, Any] = {
    "none": None, "null": None, "true": True, "false": False,
}

# Rule text outside string literals; SQL habits such as ``amount IS NOT NULL``,
# ``AND`` or ``<>`` are rewritten to the Python forms the evaluator reads.
_STRING_LITERAL = re.compile(r"""('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
_SQL_REWRITES = (
    (re.compile(r"\bIS\s+NOT\s+NULL\b", re.IGNORECASE), "is not None"),
    (re.compile(r"\bIS\s+NULL\b", re.IGNORECASE), "is None"),
    (re.compile(r"\b(AND|OR|NOT|IS|IN)\b"), lambda match: match.group(1).lower()),
    (re.compile(r"<>"), "!="),
    # A spaced single "=" is SQL equality; "n=2" stays a keyword argument.
    (re.compile(r"(?<=\s)=(?!=)"), "=="),
)


def normalize_rule_expression(expression: str) -> str:
    """Rewrite common SQL spellings in a rule expression to Python syntax."""
    parts = _STRING_LITERAL.split(expression.strip())
    for index in range(0, len(parts), 2):
        for pattern, replacement in _SQL_REWRITES:
            parts[index] = pattern.sub(replacement, parts[index])
    return "".join(parts)


def _parse_rule_expression(expression: str) -> ast.Expression:
    try:
        return ast.parse(normalize_rule_expression(expression), mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Syntax error in expression '{expression}': {error.msg}") from None


def check_rule_expression(expression: str, schemas: Dict[str, Dict[str, Any]]) -> None:
    """Raise ``ValueError`` if a rule expression can't be evaluated.

    Catches syntax errors, unsupported syntax, functions that aren't allowed
    and names that are neither a field, a table nor a constant, so a scenario
    fails validation instead of every generated row failing the rule.
    """
    tree = _parse_rule_expression(expression)
    known = set(_RULE_CONSTANTS) | set(_RestrictedExpressionEvaluator.ALLOWED_BUILTINS)
    for table, schema in schemas.items():
        known.update({table, table.lower()})
        for field in _schema_fields(schema):
            known.update({field, f"{field}_{table}", f"{field}_{table.lower()}"})
    for node in ast.walk(tree):
        handler = getattr(_RestrictedExpressionEvaluator, f"visit_{type(node).__name__}", None)
        allowed_part = isinstance(
            node, (ast.expr_context, ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.keyword, ast.Expression)
        )
        if handler is None and not allowed_part:
            raise ValueError(f"'{expression}' uses syntax rules can't contain ({type(node).__name__})")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _RestrictedExpressionEvaluator.ALLOWED_BUILTINS:
                raise ValueError(f"'{expression}' calls '{node.func.id}', which rules can't use")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr not in _RestrictedExpressionEvaluator.SAFE_METHODS:
                raise ValueError(f"'{expression}' calls '.{node.func.attr}()', which rules can't use")
        if isinstance(node, ast.Name) and node.id not in known and node.id.lower() not in _RULE_CONSTANTS:
            raise ValueError(f"'{expression}' names '{node.id}', which isn't a field or table")


def _instance_record_counts(
    definition: ScenarioDefinition,
    assignments: List[ScenarioPath],
) -> Dict[str, List[int]]:
    """Rows each instance gets for each step, keyed by step name.

    A path's ``records_per_instance`` replaces the step's own count for
    instances on that path. Ranged counts draw from a generator seeded by the
    scenario and step names, so ``plan`` and ``summarize`` agree and a plan is
    reproducible.
    """
    counts: Dict[str, List[int]] = {}
    for step in definition.steps:
        if step.repeat_with is not None:
            counts[step.name] = list(counts[step.repeat_with])
            continue
        default = (
            step.records_per_instance,
            step.max_records_per_instance or step.records_per_instance,
        )
        ranges = []
        for path in assignments:
            custom = path.records_per_instance.get(step.name)
            ranges.append((custom.min, custom.max or custom.min) if custom else default)
        if all(low == high for low, high in ranges) and _step_parent(definition, step) is None:
            counts[step.name] = [low for low, _ in ranges]
            continue
        rng = random.Random(f"{definition.name}|{step.name}|records")
        parent = _step_parent(definition, step)
        # Below a step with several rows in an instance, the count is per parent row: 1-6 lines per claim.
        counts[step.name] = [
            sum(rng.randint(low, high) for _ in range(parents)) if parents > 1
            else rng.randint(low, high) if high != low else low
            for (low, high), parents in zip(ranges, counts[parent] if parent else [1] * len(ranges))
        ]
    return counts


def _step_parent(definition: ScenarioDefinition, step: ScenarioStep) -> Optional[str]:
    """The one earlier step whose rows this step's rows link to, if there is exactly one."""
    tables = {other.table: other.name for other in definition.steps}
    catalogs = set(definition.catalog_tables())
    parents = {
        tables[parent_table] for parent_table, _ in _foreign_keys(definition.schemas[step.table]).values()
        if parent_table in tables and parent_table not in catalogs and parent_table != step.table
    }
    return parents.pop() if len(parents) == 1 else None


def _per_parent(count: int, parents: int, low: int, high: int, rng: random.Random) -> List[int]:
    """Split ``count`` rows over ``parents`` so each gets between ``low`` and ``high`` where it can."""
    if parents <= 0:
        return []
    if count < parents * low or count > parents * high:
        return [count // parents + (1 if index < count % parents else 0) for index in range(parents)]
    split = [low] * parents
    for _ in range(count - parents * low):
        room = [index for index in range(parents) if split[index] < high]
        split[rng.choice(room)] += 1
    return split


# One model request asks for at most this many values (rows x fields), so the
# answer for a wide table fits in the model's output limit: 50 rows of up to
# 20 fields, 10 rows of 100 fields. A batch_size the caller sets is kept.
_REQUEST_VALUES = 1000
_REQUEST_ROWS = 50


# A table made with code gets at most this many rows from the model itself: free text is written
# for this many rows and reused for the others like them, and repairs stop there. Row by row, one
# text column of a 50,000-row table took 1,000 requests.
_MODEL_ROWS_PER_CODE_TABLE = 200
# Rows with the same path and coded values share text; at most this many kinds of row.
_REUSE_GROUPS = 40
_REUSE_NOTE = (
    "\n\nEach row's text is reused for other rows with the same path and status, so keep it true "
    "for all of them: don't mention exact names, places, ids, amounts or dates."
)


class CodeGenerationFailed(ValueError):
    """No usable code for a table too large for the model to write row by row."""

    @property
    def public_message(self) -> str:
        return str(self)


def _request_rows(schema: Mapping[str, Any], requested: Optional[int]) -> int:
    """Rows per model request for ``schema``: ``requested``, or what its width allows."""
    if requested is not None:
        return requested
    fields = max(1, len(_schema_fields(schema)))
    return max(1, min(_REQUEST_ROWS, _REQUEST_VALUES // fields))


# A record of another table in a row's context shows at most this many of its
# fields: keys, fields the checks and paths name, dates and coded values first.
# Wide records in full would fill the model's context window (a claim line's
# context held seven 100-field records); with 30 fields each, a local model
# answered a claim line request only after retries (25 min), with 15 at once.
_CONTEXT_RECORD_FIELDS = 15


def _context_fields(definition: ScenarioDefinition, table: str) -> Optional[Set[str]]:
    """The fields of ``table`` that other rows' contexts show, or None for all of them."""
    schema = definition.schemas.get(table) or {}
    fields = _schema_fields(schema)
    if len(fields) <= _CONTEXT_RECORD_FIELDS:
        return None
    keys = set(_foreign_keys(schema)) | set(_primary_key_fields(schema))
    named: Set[str] = set()
    for check in definition.checks:
        if table in check.tables():
            named.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", check.model_dump_json()))
    for step in definition.steps:
        if step.table == table:
            if step.timestamp_field:
                named.add(step.timestamp_field)
            for path in definition.paths:
                named.update((path.overrides or {}).get(step.name, {}))

    def rank(item: Tuple[int, Tuple[str, Any]]) -> Tuple[int, int]:
        index, (name, spec) = item
        constraints = field_constraints(spec)
        if name in keys or name in named or name.endswith("_id"):
            return (0, index)
        if _field_type(spec) in ("date", "datetime") or (isinstance(constraints, Mapping) and constraints.get("enum")):
            return (1, index)
        return (2, index)

    chosen = sorted(enumerate(fields.items()), key=rank)[:_CONTEXT_RECORD_FIELDS]
    return {name for _, (name, _) in chosen}


class _ContextRecords:
    """Records as row contexts show them, trimmed to ``_context_fields`` (each record once)."""

    def __init__(self, definition: ScenarioDefinition):
        self.definition = definition
        self.fields: Dict[str, Optional[Set[str]]] = {}
        self.trimmed: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}

    def fields_of(self, table: str) -> Optional[Set[str]]:
        if table not in self.fields:
            self.fields[table] = _context_fields(self.definition, table)
        return self.fields[table]

    def __call__(self, table: str, record: Dict[str, Any]) -> Dict[str, Any]:
        fields = self.fields_of(table)
        if fields is None:
            return record
        cached = self.trimmed.get(id(record))
        if cached is None or cached[0] is not record:
            cached = (record, {name: value for name, value in record.items() if name in fields})
            self.trimmed[id(record)] = cached
        return cached[1]


def _catalog_prompt(definition: ScenarioDefinition, table: str, rows: int) -> str:
    """Prompt for a shared table: made once, so every row must be a different item."""
    summary = definition.description or definition.name
    rules = "; ".join(definition.rules)
    checks = "; ".join(check.describe() for check in definition.checks if table in check.tables())
    rule_context = f" Business rules: {rules}." if rules else ""
    check_context = f" Every row must pass these checks: {checks}." if checks else ""
    return (
        f"Generate realistic synthetic data for the shared '{table}' table of the "
        f"'{definition.name}' business scenario. Scenario: {summary}.{rule_context}{check_context} "
        f"This table is made once ({rows} rows in total) and every scenario instance picks "
        "from it, so each row must be a distinct, realistic item: no two rows alike. "
        "Structural identifiers and foreign keys are preserved by the ledger."
    )


def _first_text_field(schema: Mapping[str, Any], skip: Set[str]) -> Optional[str]:
    """A descriptive text field (such as a name) used to tell the model what it already made."""
    for field, field_definition in _schema_fields(schema).items():
        if field not in skip and _field_type(field_definition) in {"text", "string"}:
            return field
    return None


def _pick_catalog_rows(values: List[Any], instances: List[Any], rng: random.Random) -> List[Any]:
    """A shared row for each workflow row, at random; one instance's rows pick different ones when they can.

    So one customer's three order items are three different products.
    """
    used: Dict[Any, Set[Any]] = {}
    picks = []
    for instance in instances:
        taken = used.setdefault(instance, set())
        if len(taken) >= len(values):
            taken.clear()
        choice = rng.choice(values)
        for _ in range(20):
            if choice not in taken:
                break
            choice = rng.choice(values)
        taken.add(choice)
        picks.append(choice)
    return picks


def _join_linked_catalogs(
    definition: ScenarioDefinition,
    eval_df: pd.DataFrame,
    table_name: str,
    tables: Mapping[str, pd.DataFrame],
    cleaned_expr: str,
    own_columns: Sequence[str],
    joined_tables: Set[str],
) -> pd.DataFrame:
    """Join the shared tables a rule mentions through this table's links to them.

    Shared tables have no scenario instance to join on, so ``order_items.unit_price ==
    products.price`` joins each order item to the product it points at.
    """
    catalogs = set(definition.catalog_tables())
    schema = definition.schemas.get(table_name) or next(
        (value for name, value in definition.schemas.items() if name.lower() == table_name.lower()),
        {},
    )
    for child_field, (parent_table, parent_field) in _foreign_keys(schema).items():
        parent = tables.get(parent_table)
        if (
            parent_table not in catalogs or parent_table in joined_tables or parent is None
            or child_field not in eval_df or parent_field not in parent
        ):
            continue
        mentioned = re.search(rf"\b{re.escape(parent_table)}\b", cleaned_expr, re.IGNORECASE) or any(
            re.search(rf"\b{re.escape(str(column))}\b", cleaned_expr)
            for column in parent.columns
            if column not in own_columns
        )
        if not mentioned:
            continue
        right = parent.drop_duplicates(subset=[parent_field])
        if parent_field == child_field:
            eval_df = eval_df.merge(right, how="left", on=child_field, suffixes=("", f"_{parent_table}"))
        else:
            eval_df = eval_df.merge(
                right, how="left", left_on=child_field, right_on=parent_field,
                suffixes=("", f"_{parent_table}"),
            )
        joined_tables.add(parent_table)
    return eval_df


class ScenarioEngine:
    """Plan deterministic lifecycles, then enrich them with an existing generator."""

    def __init__(self, generator: Optional[TableGenerator] = None):
        """Initialize the scenario engine.

        Args:
            generator: Table generator used to enrich ledger-owned rows.
        """
        self.generator = generator

    def generate(
        self,
        definition: ScenarioDefinition,
        instance_count: int,
        *,
        start_at: Optional[Union[date, datetime]] = None,
        prompts: Optional[Dict[str, str]] = None,
        output_dir: Optional[str | Path] = None,
        output_format: str = "csv",
        generation_kwargs: Optional[Dict[str, Any]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        repair_attempts: int = 0,
    ) -> ScenarioGenerationResult:
        """Generate ``instance_count`` complete workflows.

        ``instance_count`` counts business lifecycles, not rows. A step with one
        record per instance therefore receives ``instance_count`` rows, while a
        step with cardinality two receives twice that number.

        Args:
            definition: Scenario workflow to generate.
            instance_count: Number of complete workflow instances to generate.
            start_at: Optional date or datetime for the first workflow instance.
            prompts: Optional enrichment prompts keyed by table name.
            output_dir: Optional directory in which to save generated tables.
            output_format: Output format passed to Syda's table writer.
            generation_kwargs: Additional arguments for the table generator.
            repair_attempts: After each table is generated, rows that break a
                check (on that table and the tables before it) are generated
                again up to this many times, with the broken checks given to
                the model. 0 (the default) turns this off. The result's
                ``repairs`` says how many rows were retried and fixed.

        Returns:
            Generated tables and their scenario allocation metadata.

        Raises:
            ValueError: If generation violates the scenario plan or integrity rules.
        """
        if self.generator is None:
            raise ValueError(
                "A TableGenerator must be provided to ScenarioEngine to generate data."
            )
        plan = self.plan(
            definition,
            instance_count,
            start_at=start_at,
        )
        enrichment_schemas = self.enrichment_schemas(definition, plan)
        kwargs = dict(generation_kwargs or {})
        kwargs.pop("output_dir", None)
        kwargs.pop("output_format", None)
        requested_batch_size = kwargs.pop("batch_size", None)
        if requested_batch_size is not None and requested_batch_size < 1:
            raise ValueError("generation batch_size must be at least 1.")
        # None: each request's size follows its table's width (see _request_rows).
        context_batch_size: Optional[int] = requested_batch_size

        tables = {
            table: frame.copy().reset_index(drop=True).astype(object)
            for table, frame in plan.tables.items()
        }
        total_enrichment_rows = sum(
            len(plan.tables[table]) for table in enrichment_schemas
        )
        progress = {"done": 0}

        def advance(rows: int, table: str) -> None:
            progress["done"] += rows
            if progress_callback:
                progress_callback(progress["done"], total_enrichment_rows, table)

        sums = SumKeeper(definition, plan.tables)
        finished: Set[str] = set()
        repairs: Dict[str, Dict[str, int]] = {}
        code_columns: Dict[str, List[str]] = {}

        # Shared tables come first: workflow rows are generated knowing the catalog row they pick.
        for catalog in definition.catalogs:
            finished.add(catalog.table)
            schema = enrichment_schemas.get(catalog.table)
            if not schema:
                continue
            ledger = tables[catalog.table]
            row_keys = [f"{_slugify(catalog.table)}:{index + 1:06d}" for index in range(len(ledger))]
            contexts = self._catalog_contexts(definition, tables, catalog.table, row_keys)
            base_prompt = (
                prompts[catalog.table]
                if prompts and catalog.table in prompts
                else _catalog_prompt(definition, catalog.table, catalog.rows)
            )
            generated = self._enrich_rows(
                catalog.table, schema, contexts, base_prompt, kwargs, context_batch_size,
                advance, code_columns, shared=True, shown=_context_fields(definition, catalog.table),
            )
            tables[catalog.table] = self._merge_enrichment_table(
                definition, catalog.table, ledger, schema, row_keys, generated, metadata=[],
            )
            sums.apply(tables, catalog.table, finished)

        for step_index, step in enumerate(definition.steps):
            finished.add(step.table)
            schema = enrichment_schemas.get(step.table)
            if not schema:
                sums.apply(tables, step.table, finished)
                continue

            row_keys = _scenario_row_keys(
                step.table,
                tables[step.table],
                definition.instance_id_field,
            )
            contexts = self._build_row_contexts(
                definition,
                tables,
                step_index,
                step.table,
                row_keys,
            )
            base_prompt = (
                prompts[step.table]
                if prompts and step.table in prompts
                else _scenario_prompt(definition, step.table, plan.path_counts)
            )
            generated = self._enrich_rows(
                step.table, schema, contexts, base_prompt, kwargs, context_batch_size,
                advance, code_columns, shown=_context_fields(definition, step.table),
            )
            ledger = tables[step.table]
            tables[step.table] = self._merge_enrichment_table(
                definition,
                step.table,
                ledger,
                schema,
                row_keys,
                generated,
            )
            if repair_attempts > 0:
                base_prompt = (
                    prompts[step.table]
                    if prompts and step.table in prompts
                    else _scenario_prompt(definition, step.table, plan.path_counts)
                )
                self._repair_rows(
                    definition, step_index, tables, ledger, schema, row_keys, contexts, generated,
                    base_prompt, kwargs, context_batch_size, repair_attempts, repairs,
                    coded=step.table in code_columns,
                )
            sums.apply(tables, step.table, finished)

        self._apply_bindings(definition, tables)
        self._validate_result(definition, plan, tables)
        _, violations = self.validate_causal_workflow(definition, tables)

        result = ScenarioGenerationResult(
            tables=tables,
            instanceCount=plan.instance_count,
            instanceIds=plan.instance_ids,
            pathCounts=plan.path_counts,
            violations=violations,
            repairs=repairs,
            code_columns=code_columns,
        )
        if violations:
            raise ScenarioValidationError(result)

        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            populated_tables = {
                table: frame for table, frame in tables.items() if not frame.empty
            }
            save_dataframes(populated_tables, str(output_dir), format=output_format)

        return result

    def _failing_rows(
        self,
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
        table: str,
        done: Set[str],
        generated_fields: Set[str],
    ) -> Dict[str, List[str]]:
        """Scenario instances whose rows in ``table`` break a check that generating them again could fix.

        Only checks on tables already generated that read at least one of this table's generated
        fields count: values set by the plan (paths, timestamps, keys) and missing rows can't change.
        """
        fixable = {
            check.name for check in [*definition.checks, *self.infer_causal_checks(definition)]
            if check.kind not in ("absence_by_value", "sum_matches") and check.tables() <= done and _reads_any(check, table, generated_fields)
        }
        failing: Dict[str, List[str]] = {}
        if not fixable:
            return failing
        for result in self.evaluate_checks(definition, tables, only=fixable):
            for detail in result.get("details", []):
                row = detail.get("row")
                if str(detail.get("table", "")).lower() == table.lower() and row not in (None, "N/A"):
                    failing.setdefault(str(row), []).append(str(detail.get("error")))
        return failing

    def _repair_rows(
        self,
        definition: ScenarioDefinition,
        step_index: int,
        tables: Dict[str, pd.DataFrame],
        ledger: pd.DataFrame,
        schema: Dict[str, Any],
        row_keys: List[str],
        contexts: List[Dict[str, Any]],
        generated: pd.DataFrame,
        base_prompt: str,
        kwargs: Dict[str, Any],
        batch_size: Optional[int],
        attempts: int,
        repairs: Dict[str, Dict[str, int]],
        coded: bool = False,
    ) -> None:
        """Generate again the rows of this step that break checks, telling the model what to fix.

        A table made with code (``coded``) with more failing rows than the model should write
        gets its code written again, with the broken checks in the request.
        """
        assert self.generator is not None
        step = definition.steps[step_index]
        full_schema = schema
        schema = {name: value for name, value in schema.items() if name not in _ready_made_fields(schema)}
        if not _schema_fields(schema):
            return
        batch_size = _request_rows(schema, batch_size)
        done = {item.table for item in definition.steps[: step_index + 1]} | set(definition.catalog_tables())
        instance_field = definition.instance_id_field
        generated_fields = set(_schema_fields(schema))
        first: Optional[Set[str]] = None
        retried = 0
        failing = self._failing_rows(definition, tables, step.table, done, generated_fields)
        for _ in range(attempts):
            if not failing:
                break
            instances = [str(value) for value in tables[step.table][instance_field].tolist()]
            keys = {key for key, instance in zip(row_keys, instances) if instance in failing}
            if first is None:
                first = set(keys)
            by_key = dict(zip(row_keys, instances))
            retry = [{**context, "fix": failing[by_key[context["rowKey"]]]} for context in contexts if context["rowKey"] in keys]
            replaced: List[pd.DataFrame] = []
            too_many = coded and len(retry) > _MODEL_ROWS_PER_CODE_TABLE
            if too_many:
                broken = list(dict.fromkeys(str(fix) for item in retry[:500] for fix in _as_list(item["fix"])))[:5]
                part, _ = self._fill_with_code(step.table, schema, retry, base_prompt + (
                    "\n\nEarlier functions for these rows broke these checks; write functions whose "
                    "values always pass them:\n" + "\n".join(f"- {fix}" for fix in broken)
                ))
                if part is None:
                    break
                generated[_ROW_KEY_FIELD] = generated[_ROW_KEY_FIELD].astype(str)
                rest = [c for c in generated.columns if c not in part.columns]
                replaced.append(part.merge(generated[[_ROW_KEY_FIELD, *rest]], on=_ROW_KEY_FIELD, how="left"))
                retry = []
            try:
                for start in range(0, len(retry), batch_size):
                    chunk = retry[start : start + batch_size]
                    chunk_keys = [item["rowKey"] for item in chunk]
                    request_schema = {
                        _ROW_KEY_FIELD: {
                            "type": "text",
                            "description": "Copy the rowKey from the matching context exactly.",
                            "constraints": {"enum": chunk_keys},
                        },
                        **schema,
                    }
                    prompt = _scenario_enrichment_prompt(base_prompt, chunk) + (
                        "\n\nThese rows were generated before and broke the checks listed under 'fix'. "
                        "Generate new values that pass every check."
                    )
                    enriched = self.generator.generate_for_schemas(
                        schemas={step.table: request_schema},
                        prompts={step.table: prompt},
                        sample_sizes={step.table: len(chunk)},
                        **self._row_request_kwargs(kwargs, len(chunk)),
                    )
                    part = enriched.get(step.table)
                    self._validate_enrichment_chunk(step.table, schema, chunk_keys, part)
                    replaced.append(part)
            except Exception:  # A failed repair keeps the rows as they were; the checks report them.
                break
            retried += len(keys)
            fresh = pd.concat(replaced, ignore_index=True)
            fresh[_ROW_KEY_FIELD] = fresh[_ROW_KEY_FIELD].astype(str)
            generated[_ROW_KEY_FIELD] = generated[_ROW_KEY_FIELD].astype(str)
            kept = generated[~generated[_ROW_KEY_FIELD].isin(set(fresh[_ROW_KEY_FIELD]))]
            missing = [column for column in kept.columns if column not in fresh.columns]
            if missing:  # ready-made fields keep their values
                fresh = fresh.merge(generated[[_ROW_KEY_FIELD, *missing]], on=_ROW_KEY_FIELD, how="left")
            generated = pd.concat([kept, fresh[kept.columns]], ignore_index=True)
            tables[step.table] = self._merge_enrichment_table(definition, step.table, ledger, full_schema, row_keys, generated)
            failing = self._failing_rows(definition, tables, step.table, done, generated_fields)
        if first:
            instances = [str(value) for value in tables[step.table][instance_field].tolist()]
            remaining = {key for key, instance in zip(row_keys, instances) if instance in failing} & first
            repairs[step.table] = {"retried": retried, "fixed": len(first - remaining), "stillFailing": len(remaining)}

    def plan(
        self,
        definition: ScenarioDefinition,
        instance_count: int,
        *,
        start_at: Optional[Union[date, datetime]] = None,
    ) -> ScenarioPlan:
        """Build the deterministic scenario ledger without invoking a generator.

        Args:
            definition: Scenario workflow to plan.
            instance_count: Number of complete workflow instances to allocate.
            start_at: Optional date or datetime for the first workflow instance.

        Returns:
            A deterministic plan containing every ledger-owned value.

        Raises:
            ValueError: If ``instance_count`` is less than one.
        """
        if instance_count < 1:
            raise ValueError("instance_count must be at least 1.")

        paths = definition.resolved_paths()
        path_counts = _allocate_path_counts(paths, instance_count)
        assignments = _build_assignments(paths, path_counts)
        slug = _slugify(definition.name)
        instance_ids = [f"{slug}-{index + 1:06d}" for index in range(instance_count)]
        steps_by_name = {step.name: step for step in definition.steps}
        row_plans: Dict[str, List[Tuple[int, ScenarioPath, int]]] = {
            step.table: [] for step in definition.steps
        }
        record_counts = _instance_record_counts(definition, assignments)
        for instance_index, path in enumerate(assignments):
            for step_name in path.steps:
                step = steps_by_name[step_name]
                for ordinal in range(record_counts[step_name][instance_index]):
                    row_plans[step.table].append((instance_index, path, ordinal))

        tables: Dict[str, pd.DataFrame] = {}
        for step in definition.steps:
            fields = list(_schema_fields(definition.schemas[step.table]))
            frame = pd.DataFrame(
                pd.NA,
                index=range(len(row_plans[step.table])),
                columns=[
                    *fields,
                    definition.instance_id_field,
                    definition.path_field,
                ],
                dtype=object,
            )
            frame[definition.instance_id_field] = [
                instance_ids[item[0]] for item in row_plans[step.table]
            ]
            frame[definition.path_field] = [
                item[1].name for item in row_plans[step.table]
            ]
            tables[step.table] = frame

        for catalog in definition.catalogs:
            tables[catalog.table] = pd.DataFrame(
                pd.NA,
                index=range(catalog.rows),
                columns=list(_schema_fields(definition.schemas[catalog.table])),
                dtype=object,
            )

        self._apply_identifiers(definition, tables)
        self._apply_values(definition, tables, row_plans)
        self._apply_timestamps(
            definition,
            tables,
            row_plans,
            start_at=start_at,
            instance_count=instance_count,
        )
        self._align_foreign_keys(definition, tables, row_plans)

        return ScenarioPlan(
            tables=tables,
            instanceCount=instance_count,
            instanceIds=instance_ids,
            pathCounts=path_counts,
            pathAssignments=[path.name for path in assignments],
            row_plans=row_plans,
        )

    @staticmethod
    def summarize(
        definition: ScenarioDefinition,
        instance_count: int,
    ) -> ScenarioPlanSummary:
        """Compute plan sizes and provider-owned fields without allocating rows.

        Args:
            definition: Scenario workflow to summarize.
            instance_count: Number of complete workflow instances to estimate.

        Returns:
            Allocation, row-count, and enrichment-field totals.

        Raises:
            ValueError: If ``instance_count`` is less than one.
        """
        if instance_count < 1:
            raise ValueError("instance_count must be at least 1.")

        paths = definition.resolved_paths()
        path_counts = _allocate_path_counts(paths, instance_count)
        identity_fields = _identity_fields(definition)
        binding_targets: Dict[str, Set[str]] = {}
        for binding in definition.bindings:
            for target in binding.targets:
                table, field = _split_reference(target)
                binding_targets.setdefault(table, set()).add(field)

        assignments = _build_assignments(paths, path_counts)
        record_counts = _instance_record_counts(definition, assignments)
        path_table_row_counts: Dict[str, Dict[str, int]] = {
            path.name: {} for path in paths
        }
        for instance_index, path in enumerate(assignments):
            per_table = path_table_row_counts[path.name]
            for step in definition.steps:
                if step.name in path.steps:
                    per_table[step.table] = (
                        per_table.get(step.table, 0)
                        + record_counts[step.name][instance_index]
                    )

        table_row_counts: Dict[str, int] = {}
        enrichment_fields: Dict[str, List[str]] = {}
        for step in definition.steps:
            active_paths = [
                path
                for path in paths
                if path_counts[path.name] > 0 and step.name in path.steps
            ]
            table_row_counts[step.table] = sum(
                path_table_row_counts[path.name].get(step.table, 0)
                for path in active_paths
            )

            planned = set(identity_fields[step.table])
            planned.update(_foreign_keys(definition.schemas[step.table]))
            planned.update(step.values)
            planned.update(binding_targets.get(step.table, set()))
            if step.timestamp_field:
                planned.add(step.timestamp_field)
            for field in _schema_fields(definition.schemas[step.table]):
                if active_paths and all(
                    field in step.values or field in path.overrides.get(step.name, {})
                    for path in active_paths
                ):
                    planned.add(field)
            enrichment_fields[step.table] = [
                field
                for field in _schema_fields(definition.schemas[step.table])
                if field not in planned and table_row_counts[step.table] > 0
            ]

        for catalog in definition.catalogs:
            schema = definition.schemas[catalog.table]
            table_row_counts[catalog.table] = catalog.rows
            planned = set(identity_fields[catalog.table]) | set(_foreign_keys(schema))
            enrichment_fields[catalog.table] = [
                field for field in _schema_fields(schema) if field not in planned
            ]

        return ScenarioPlanSummary(
            instanceCount=instance_count,
            pathCounts=path_counts,
            tableRowCounts=table_row_counts,
            pathTableRowCounts=path_table_row_counts,
            enrichmentFields=enrichment_fields,
        )

    @staticmethod
    def _apply_identifiers(
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
    ) -> None:
        identity_fields = _identity_fields(definition)

        scenario_slug = _slugify(definition.name)
        for table, fields in identity_fields.items():
            frame = tables[table]
            for field in fields:
                field_definition = definition.schemas[table].get(field, "text")
                frame[field] = [
                    _planned_identity(
                        field_definition,
                        scenario_slug,
                        table,
                        field,
                        row_index,
                    )
                    for row_index in range(len(frame))
                ]

    @staticmethod
    def enrichment_schemas(
        definition: ScenarioDefinition,
        plan: ScenarioPlan,
    ) -> Dict[str, Dict[str, Any]]:
        """Return fields that still require provider-generated enrichment.

        Args:
            definition: Scenario workflow associated with the plan.
            plan: Deterministic plan whose missing values require enrichment.

        Returns:
            Reduced schemas keyed by table name.
        """
        binding_targets: Dict[str, Set[str]] = {}
        for binding in definition.bindings:
            for target in binding.targets:
                table, field = _split_reference(target)
                binding_targets.setdefault(table, set()).add(field)

        schemas: Dict[str, Dict[str, Any]] = {}
        for table in [*definition.catalog_tables(), *(step.table for step in definition.steps)]:
            ledger = plan.tables[table]
            if ledger.empty:
                continue
            source_schema = definition.schemas[table]
            fields: Dict[str, Any] = {
                field: field_definition
                for field, field_definition in _schema_fields(source_schema).items()
                if field not in binding_targets.get(table, set())
                and ledger[field].isna().any()
            }
            if not fields:
                continue
            metadata = {
                key: value
                for key, value in source_schema.items()
                if key in {"__description__", "__table_description__"}
            }
            for check in definition.checks:
                if check.kind != "allowed_values" or check.table != table or not check.field:
                    continue
                field_name = check.field
                field_schema = fields.get(field_name)
                if field_schema is None:
                    continue
                schema_dict: Dict[str, Any]
                if isinstance(field_schema, str):
                    schema_dict = {"type": field_schema}
                elif isinstance(field_schema, Mapping):
                    schema_dict = dict(field_schema)
                else:
                    schema_dict = {"type": "text"}
                raw_constraints = schema_dict.get("constraints")
                constraints: Dict[str, Any] = dict(raw_constraints) if isinstance(raw_constraints, Mapping) else {}
                constraints["enum"] = list(check.values)
                schema_dict["constraints"] = constraints
                fields[field_name] = schema_dict
            schemas[table] = {**metadata, **fields}
        return schemas

    @classmethod
    def infer_causal_checks(
        cls,
        definition: ScenarioDefinition,
    ) -> List[ScenarioCheck]:
        """Automatically infer causal integrity rules, temporal sequences, and semantic invariants from schemas and workflow.

        Enables non-technical users to get comprehensive causal workflow validation without
        having to manually write rule syntax.
        """
        inferred: List[ScenarioCheck] = []
        existing_names = {c.name for c in definition.checks}
        existing_temporal_tables: Set[str] = set()
        for c in definition.checks:
            if c.kind == "temporal_order":
                if c.table:
                    existing_temporal_tables.add(c.table)
                    existing_temporal_tables.add(c.table.lower())
                if c.chain:
                    for ref in c.chain:
                        if "." in ref:
                            tbl, _ = _split_reference(ref)
                            existing_temporal_tables.add(tbl)
                            existing_temporal_tables.add(tbl.lower())
                if c.before and "." in c.before:
                    tbl, _ = _split_reference(c.before)
                    existing_temporal_tables.add(tbl)
                    existing_temporal_tables.add(tbl.lower())
                if c.after and "." in c.after:
                    tbl, _ = _split_reference(c.after)
                    existing_temporal_tables.add(tbl)
                    existing_temporal_tables.add(tbl.lower())
        existing_fsm = {(c.table, c.field) for c in definition.checks if c.kind in ("state_machine", "state_transition")}
        existing_invariants = {c.table for c in definition.checks if c.kind in ("semantic_invariant", "custom_rule") and c.table}
        schemas = definition.schemas or {}

        # 1. Automatic temporal ordering across workflow steps
        for i in range(len(definition.steps) - 1):
            s_current = definition.steps[i]
            s_next = definition.steps[i + 1]
            if s_current.timestamp_field and s_next.timestamp_field:
                rule_name = f"auto_temporal_{s_current.table}_{s_next.table}"
                if rule_name not in existing_names:
                    inferred.append(
                        ScenarioCheck(
                            name=rule_name,
                            kind="temporal_order",
                            before=f"{s_current.table}.{s_current.timestamp_field}",
                            after=f"{s_next.table}.{s_next.timestamp_field}",
                            strict=False,
                        )
                    )

        # 2. Automatic temporal lifecycle chain within single tables
        phase_keywords = [
            ("initial", ("diagnosis", "admit", "admission", "intake", "start", "order", "application", "visit", "encounter")),
            ("service", ("service", "procedure", "treatment", "prescription", "submission", "submit", "claim", "processing")),
            ("review", ("adjudication", "adjudicate", "review", "decision", "approval", "approve", "dispatch", "ship")),
            ("settlement", ("payment", "paid", "settle", "discharge", "delivery", "deliver", "completion", "close")),
        ]

        # Scope single-table checks to tables present in the scenario steps (if defined)
        step_tables = {s.table for s in definition.steps if s.table}
        target_schemas = {
            t: f for t, f in schemas.items()
            if (not step_tables or t in step_tables)
        }

        for table_name, schema_fields in target_schemas.items():
            if not isinstance(schema_fields, dict):
                continue
            date_cols: List[str] = []
            non_event_dates = {"birth_date", "date_of_birth", "dob", "created_at", "updated_at"}
            for f_name, f_def in schema_fields.items():
                if f_name.startswith("__") or f_name.lower() in non_event_dates:
                    continue
                f_type = f_def if isinstance(f_def, str) else str(f_def.get("type", "")).lower() if isinstance(f_def, dict) else ""
                if f_type in ("date", "datetime"):
                    date_cols.append(f_name)

            if len(date_cols) >= 2 and table_name not in existing_temporal_tables:
                ranked_cols: List[Tuple[int, str]] = []
                for col in date_cols:
                    col_lower = col.lower()
                    assigned_rank = None
                    for rank, (_, keywords) in enumerate(phase_keywords):
                        if any(kw in col_lower for kw in keywords):
                            assigned_rank = rank
                            break
                    if assigned_rank is not None:
                        ranked_cols.append((assigned_rank, col))

                seen_ranks = set()
                sorted_by_rank: List[str] = []
                for rank, col in sorted(ranked_cols, key=lambda x: x[0]):
                    if rank not in seen_ranks:
                        seen_ranks.add(rank)
                        sorted_by_rank.append(col)

                if len(sorted_by_rank) >= 2:
                    chain_name = f"auto_lifecycle_{table_name.lower()}"
                    if chain_name not in existing_names:
                        inferred.append(
                            ScenarioCheck(
                                name=chain_name,
                                kind="temporal_order",
                                table=table_name,
                                chain=sorted_by_rank,
                                strict=False,
                            )
                        )

        return inferred

    @classmethod
    def evaluate_checks(
        cls,
        definition: ScenarioDefinition,
        tables: Mapping[str, pd.DataFrame],
        only: Optional[Set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Evaluate declared executable checks against generated table frames.

        ``only`` limits the run to checks with these names; every check runs by default.

        Returns a list of check results containing check name, violation count,
        and structured violation details: [{"table": ..., "row": ..., "rule": ..., "error": ...}].
        """
        results: List[Dict[str, Any]] = []
        instance_field = definition.instance_id_field

        checks_to_run = list(definition.checks)
        existing_names = {c.name for c in checks_to_run}
        for inf in cls.infer_causal_checks(definition):
            if inf.name not in existing_names:
                checks_to_run.append(inf)
        if only is not None:
            checks_to_run = [check for check in checks_to_run if check.name in only]

        def _resolve_table(t_name: Optional[str]) -> Tuple[Optional[str], Optional[pd.DataFrame]]:
            if not t_name:
                return None, None
            if t_name in tables:
                return t_name, tables[t_name]
            for real_t, df in tables.items():
                if real_t.lower() == t_name.lower():
                    return real_t, df
            return t_name, None

        def _resolve_col(frame: Optional[pd.DataFrame], col_name: Optional[str]) -> Optional[str]:
            if frame is None or not col_name:
                return None
            if col_name in frame.columns:
                return col_name
            for c in frame.columns:
                if c.lower() == col_name.lower():
                    return c
            return None

        for check in checks_to_run:
            is_auto = check.name.startswith("auto_")
            violations_list: List[Dict[str, Any]] = []

            # 1. ALLOWED VALUES
            if check.kind == "allowed_values":
                table_name = check.table or ""
                real_table_name, frame = _resolve_table(table_name)
                table_name = real_table_name or table_name
                field_col = _resolve_col(frame, check.field)
                if frame is None or field_col is None:
                    if not is_auto:
                        violations_list.append({
                            "table": table_name,
                            "row": "N/A",
                            "rule": check.name,
                            "error": f"Table '{table_name}' or field '{check.field}' is missing from generated data.",
                        })
                else:
                    invalid_mask = ~frame[field_col].isin(check.values)
                    if invalid_mask.any():
                        for idx, row in frame[invalid_mask].iterrows():
                            row_id = row.get(instance_field, idx)
                            val = row.get(field_col)
                            violations_list.append({
                                "table": table_name,
                                "row": row_id,
                                "rule": check.name,
                                "error": f"Value '{val}' in column '{check.field}' is not in allowed values: {check.values}.",
                            })

            # 2. TEMPORAL ORDER (chain or pairwise before/after)
            elif check.kind == "temporal_order":
                # A non-null but malformed date must not silently disappear from
                # comparisons after conversion to NaT. Nulls remain optional;
                # a separate presence rule can require them for a given path.
                references = check.chain or [check.before, check.after]
                for reference in dict.fromkeys(references):
                    if not reference:
                        continue
                    table, field = (
                        _split_reference(reference) if "." in reference
                        else (check.table or "", reference)
                    )
                    real_table, frame = _resolve_table(table)
                    column = _resolve_col(frame, field)
                    if frame is None or column is None:
                        continue
                    # Only this column is read: walking whole rows is slow for wide tables.
                    row_ids = (
                        frame[instance_field].tolist() if instance_field in frame.columns
                        else list(frame.index)
                    )
                    parsed: Dict[Any, bool] = {}
                    for row_id, value in zip(row_ids, frame[column].tolist()):
                        if _is_missing(value):
                            continue
                        if not pd.api.types.is_scalar(value):
                            invalid = True
                        else:
                            if value not in parsed:
                                parsed[value] = bool(pd.isna(pd.to_datetime(value, errors="coerce", utc=True)))
                            invalid = parsed[value]
                        if invalid:
                            violations_list.append({
                                "table": real_table or table,
                                "row": row_id,
                                "rule": check.name,
                                "error": f"Invalid timestamp in '{table}.{field}': {value!r}.",
                            })
                if check.chain:
                    resolved_chain: List[Tuple[str, str]] = []
                    for ref in check.chain:
                        if "." in ref:
                            t_name, f_name = _split_reference(ref)
                        else:
                            t_name, f_name = check.table or "", ref
                        real_t, df = _resolve_table(t_name)
                        col = _resolve_col(df, f_name) or f_name
                        resolved_chain.append((real_t or t_name, col))

                    missing = [
                        f"{t}.{f}" for t, f in resolved_chain
                        if t not in tables or f not in tables[t]
                    ]
                    if missing:
                        if not is_auto:
                            violations_list.append({
                                "table": resolved_chain[0][0],
                                "row": "N/A",
                                "rule": check.name,
                                "error": f"Missing references for temporal chain: {', '.join(missing)}.",
                            })
                    else:
                        unique_tables = {t for t, _ in resolved_chain}
                        if len(unique_tables) == 1:
                            tbl = next(iter(unique_tables))
                            df = tables[tbl]
                            for idx, row in df.iterrows():
                                row_id = row.get(instance_field, idx)
                                non_null_timestamps: List[Tuple[str, pd.Timestamp, Any]] = []
                                for _, col in resolved_chain:
                                    raw_val = row.get(col)
                                    ts_val = pd.to_datetime(raw_val, errors="coerce", utc=True)
                                    if pd.notna(ts_val) and isinstance(ts_val, pd.Timestamp):
                                        non_null_timestamps.append((col, ts_val, raw_val))
                                for i in range(len(non_null_timestamps) - 1):
                                    col_a, val_a, raw_a = non_null_timestamps[i]
                                    col_b, val_b, raw_b = non_null_timestamps[i + 1]
                                    is_violation = (val_a > val_b) if not check.strict else (val_a >= val_b)
                                    if is_violation:
                                        op_str = "<" if check.strict else "<="
                                        violations_list.append({
                                            "table": tbl,
                                            "row": row_id,
                                            "rule": check.name,
                                            "error": f"Temporal violation: '{col_a}' ({raw_a}) must be {op_str} '{col_b}' ({raw_b}).",
                                        })
                                        break
                        else:
                            instance_timestamps: Dict[Any, Dict[str, Dict[str, pd.Timestamp]]] = {}
                            for t_name, f_name in resolved_chain:
                                df = tables.get(t_name)
                                if df is None or instance_field not in df:
                                    continue
                                for _, row in df.iterrows():
                                    inst_id = row[instance_field]
                                    ts = pd.to_datetime(row.get(f_name), errors="coerce", utc=True)
                                    if pd.notna(ts) and isinstance(ts, pd.Timestamp):
                                        ref_key = f"{t_name}.{f_name}"
                                        inst_dict = instance_timestamps.setdefault(inst_id, {})
                                        if ref_key not in inst_dict:
                                            inst_dict[ref_key] = {"min": ts, "max": ts}
                                        else:
                                            if ts < inst_dict[ref_key]["min"]:
                                                inst_dict[ref_key]["min"] = ts
                                            if ts > inst_dict[ref_key]["max"]:
                                                inst_dict[ref_key]["max"] = ts

                            for inst_id, ts_map in instance_timestamps.items():
                                active_steps = [
                                    (t, f) for t, f in resolved_chain if f"{t}.{f}" in ts_map
                                ]
                                for i in range(len(active_steps) - 1):
                                    (t_a, f_a), (t_b, f_b) = active_steps[i], active_steps[i + 1]
                                    ref_a = f"{t_a}.{f_a}"
                                    ref_b = f"{t_b}.{f_b}"
                                    if t_a.lower() == t_b.lower():
                                        # Scope same-table checks within chain strictly per-record
                                        df_same = tables.get(t_a)
                                        if df_same is not None:
                                            inst_rows = df_same[df_same[instance_field] == inst_id]
                                            violation_found = False
                                            for idx, s_row in inst_rows.iterrows():
                                                ts_a = pd.to_datetime(s_row.get(f_a), errors="coerce", utc=True)
                                                ts_b = pd.to_datetime(s_row.get(f_b), errors="coerce", utc=True)
                                                if pd.notna(ts_a) and pd.notna(ts_b):
                                                    is_viol = (ts_a > ts_b) if not check.strict else (ts_a >= ts_b)
                                                    if is_viol:
                                                        op_str = "<" if check.strict else "<="
                                                        violations_list.append({
                                                            "table": t_b,
                                                            "row": s_row.get(instance_field, idx),
                                                            "rule": check.name,
                                                            "error": f"Temporal violation: '{f_a}' ({s_row.get(f_a)}) must be {op_str} '{f_b}' ({s_row.get(f_b)}).",
                                                        })
                                                        violation_found = True
                                                        break
                                            if violation_found:
                                                break
                                    else:
                                        earlier_max = ts_map[ref_a]["max"]
                                        later_min = ts_map[ref_b]["min"]
                                        is_violation = (earlier_max > later_min) if not check.strict else (earlier_max >= later_min)
                                        if is_violation:
                                            op_str = "<" if check.strict else "<="
                                            violations_list.append({
                                                "table": t_b,
                                                "row": inst_id,
                                                "rule": check.name,
                                                "error": f"Temporal chain violation: '{ref_a}' ({earlier_max.isoformat()}) must be {op_str} '{ref_b}' ({later_min.isoformat()}).",
                                            })
                                            break
                else:
                    before_table, before_field = _split_reference(check.before or "")
                    after_table, after_field = _split_reference(check.after or "")
                    real_before_name, before = _resolve_table(before_table)
                    real_after_name, after = _resolve_table(after_table)
                    col_before = _resolve_col(before, before_field)
                    col_after = _resolve_col(after, after_field)
                    if (
                        before is None or after is None
                        or instance_field not in before or instance_field not in after
                        or col_before is None or col_after is None
                    ):
                        if not is_auto:
                            violations_list.append({
                                "table": real_after_name or after_table or check.table or "",
                                "row": "N/A",
                                "rule": check.name,
                                "error": f"Temporal check references missing table or field: {check.before} -> {check.after}.",
                            })
                    elif (real_before_name or before_table).lower() == (real_after_name or after_table).lower():
                        for idx, row in before.iterrows():
                            row_id = row.get(instance_field, idx)
                            val_before = pd.to_datetime(row.get(col_before), errors="coerce", utc=True)
                            val_after = pd.to_datetime(row.get(col_after), errors="coerce", utc=True)
                            if pd.notna(val_before) and pd.notna(val_after):
                                is_violation = (val_before > val_after) if not check.strict else (val_before >= val_after)
                                if is_violation:
                                    op_str = "<" if check.strict else "<="
                                    violations_list.append({
                                        "table": real_before_name or before_table,
                                        "row": row_id,
                                        "rule": check.name,
                                        "error": f"Temporal violation: '{before_field}' ({row.get(col_before)}) must be {op_str} '{after_field}' ({row.get(col_after)}).",
                                    })
                    else:
                        before_values = before[[instance_field, col_before]].copy()
                        after_values = after[[instance_field, col_after]].copy()
                        before_values[col_before] = pd.to_datetime(
                            before_values[col_before], errors="coerce", utc=True
                        )
                        after_values[col_after] = pd.to_datetime(
                            after_values[col_after], errors="coerce", utc=True
                        )
                        # Latest "before" and earliest "after" per instance, in one pass each.
                        latest_before = before_values.groupby(instance_field)[col_before].max()
                        earliest_after = after_values.groupby(instance_field)[col_after].min()
                        for instance_id, earliest in earliest_after.items():
                            latest = latest_before.get(instance_id)
                            if latest is None or pd.isna(latest) or pd.isna(earliest):
                                continue
                            is_violation = (latest > earliest) if not check.strict else (latest >= earliest)
                            if is_violation:
                                op_str = "<" if check.strict else "<="
                                violations_list.append({
                                    "table": real_after_name or after_table,
                                    "row": instance_id,
                                    "rule": check.name,
                                    "error": f"Temporal violation: '{check.before}' ({latest.isoformat()}) must be {op_str} '{check.after}' ({earliest.isoformat()}).",
                                })

            # 3. ABSENCE BY VALUE
            elif check.kind == "absence_by_value":
                source_table, source_field = _split_reference(check.source or "")
                real_source_name, source = _resolve_table(source_table)
                real_absent_name, absent = _resolve_table(check.absent_table or "")
                field_match = _resolve_col(source, source_field)
                if (
                    source is None or absent is None
                    or instance_field not in source or instance_field not in absent
                    or field_match is None
                ):
                    if not is_auto:
                        violations_list.append({
                            "table": real_absent_name or check.absent_table or "",
                            "row": "N/A",
                            "rule": check.name,
                            "error": f"Missing tables or fields for check: {check.source} absent {check.absent_table}.",
                        })
                else:
                    source_field = field_match
                    val = check.value
                    if val is None:
                        match_mask = source[source_field].isna()
                    elif isinstance(val, bool):
                        is_bool_col = pd.api.types.is_bool_dtype(source[source_field])
                        if is_bool_col:
                            match_mask = source[source_field] == val
                        else:
                            match_mask = (
                                (source[source_field].apply(lambda x: isinstance(x, bool) and x == val))
                                | (source[source_field].astype(str).str.strip().str.lower() == str(val).strip().lower())
                            )
                    elif isinstance(val, (int, float)):
                        is_bool_col = pd.api.types.is_bool_dtype(source[source_field])
                        if is_bool_col:
                            match_mask = pd.Series(False, index=source.index)
                        else:
                            match_mask = (
                                (source[source_field].apply(lambda x: not isinstance(x, bool) and x == val))
                                | (source[source_field].astype(str).str.strip() == str(val))
                            )
                    else:
                        match_mask = (
                            (source[source_field] == val)
                            | (source[source_field].astype(str).str.strip().str.lower() == str(val).strip().lower())
                        )
                    matching_source = source[match_mask]
                    source_instances = set(matching_source[instance_field].tolist())
                    forbidden_instances = sorted(source_instances & set(absent[instance_field].tolist()))
                    for inst_id in forbidden_instances:
                        violations_list.append({
                            "table": real_absent_name or check.absent_table,
                            "row": inst_id,
                            "rule": check.name,
                            "error": f"Forbidden record in '{check.absent_table}' for scenario instance '{inst_id}' when {check.source} == '{check.value}'.",
                        })

            # 4. STATE TRANSITION / STATE MACHINE
            elif check.kind in ("state_transition", "state_machine"):
                table_name = check.table or ""
                real_table_name, df = _resolve_table(table_name)
                table_name = real_table_name or table_name
                raw_transitions = check.transitions or {}
                transitions: Dict[str, List[str]] = {
                    k.strip(): [x.strip() for x in v]
                    for k, v in raw_transitions.items()
                }

                field_col = _resolve_col(df, check.field)
                if df is None or field_col is None:
                    if not is_auto:
                        violations_list.append({
                            "table": table_name,
                            "row": "N/A",
                            "rule": check.name,
                            "error": f"Table '{table_name}' or field '{check.field}' is missing for state transition check.",
                        })
                else:
                    all_states = set(transitions.keys())
                    for targets in transitions.values():
                        all_states.update(targets)
                    initial_states_set = {s.strip() for s in (check.initial_states or [])}
                    terminal_states_set = {s.strip() for s in (check.terminal_states or [])}
                    if initial_states_set:
                        all_states.update(initial_states_set)
                    if terminal_states_set:
                        all_states.update(terminal_states_set)

                    def _get_allowed(s_val: str) -> List[str]:
                        if s_val in transitions:
                            return transitions[s_val]
                        for tk, tv in transitions.items():
                            if tk.lower() == s_val.lower():
                                return tv
                        return []

                    prev_col = _resolve_col(df, check.previous_field)
                    if check.previous_field:
                        if prev_col is None:
                            if not is_auto:
                                violations_list.append({
                                    "table": table_name,
                                    "row": "N/A",
                                    "rule": check.name,
                                    "error": f"Table '{table_name}' is missing previous_field '{check.previous_field}' for state transition check.",
                                })
                        else:
                            for idx, row in df.iterrows():
                                row_id = row.get(instance_field, idx)
                                from_val = row.get(prev_col)
                                to_val = row.get(field_col)
                                from_s = str(from_val).strip() if pd.notna(from_val) else None
                                to_s = str(to_val).strip() if pd.notna(to_val) else None

                                if to_s is not None and to_s not in all_states:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": row_id,
                                        "rule": check.name,
                                        "error": f"Unknown state '{to_val}' not part of declared state machine.",
                                    })
                                if from_s is not None and from_s not in all_states:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": row_id,
                                        "rule": check.name,
                                        "error": f"Unknown state '{from_val}' not part of declared state machine.",
                                    })
                                if from_s is None and to_s is not None and initial_states_set:
                                    if to_s not in initial_states_set:
                                        violations_list.append({
                                            "table": table_name,
                                            "row": row_id,
                                            "rule": check.name,
                                            "error": f"Initial state '{to_val}' not in allowed initial states: {check.initial_states}.",
                                        })
                                if from_s is not None and to_s is not None:
                                    allowed = _get_allowed(from_s)
                                    if to_s not in allowed:
                                        violations_list.append({
                                            "table": table_name,
                                            "row": row_id,
                                            "rule": check.name,
                                            "error": f"Illegal state transition from '{from_val}' to '{to_val}'. Allowed transitions from '{from_val}': {allowed}.",
                                        })
                    elif instance_field in df:
                        order_col = _resolve_col(df, check.order_by)
                        if not order_col:
                            for s in definition.steps:
                                if s.table.lower() == table_name.lower() and s.timestamp_field:
                                    order_col = _resolve_col(df, s.timestamp_field)
                                    if order_col:
                                        break
                        if check.order_by and _resolve_col(df, check.order_by) is None:
                            if not is_auto:
                                violations_list.append({
                                    "table": table_name,
                                    "row": "N/A",
                                    "rule": check.name,
                                    "error": f"Table '{table_name}' is missing order_by field '{check.order_by}' for state transition check.",
                                })
                        for inst_id, group in df.groupby(instance_field, sort=False):
                            if order_col:
                                try:
                                    order_series = pd.Series(
                                        pd.to_datetime(group[order_col], errors="coerce", utc=True),
                                        index=group.index,
                                    )
                                    if bool(order_series.notna().any()):
                                        group = group.iloc[order_series.argsort(kind="stable")]
                                    else:
                                        group = group.sort_values(order_col, kind="stable")
                                except Exception:
                                    group = group.sort_values(order_col, kind="stable")

                            raw_states = group[field_col].dropna().tolist()
                            states: List[str] = [str(s).strip() for s in raw_states]
                            if not states:
                                continue

                            if initial_states_set and states[0] not in initial_states_set:
                                violations_list.append({
                                    "table": table_name,
                                    "row": inst_id,
                                    "rule": check.name,
                                    "error": f"Initial state '{states[0]}' not in allowed initial states: {check.initial_states}.",
                                })
                            if terminal_states_set and states[-1] not in terminal_states_set:
                                violations_list.append({
                                    "table": table_name,
                                    "row": inst_id,
                                    "rule": check.name,
                                    "error": f"Terminal state '{states[-1]}' not in allowed terminal states: {check.terminal_states}.",
                                })

                            for s in set(states):
                                if s not in all_states:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": inst_id,
                                        "rule": check.name,
                                        "error": f"Unknown state '{s}' not part of declared state machine.",
                                    })

                            if len(states) > 1:
                                for i in range(len(states) - 1):
                                    curr_s = states[i]
                                    next_s = states[i + 1]
                                    allowed_next: List[str] = _get_allowed(curr_s)
                                    if next_s not in allowed_next:
                                        violations_list.append({
                                            "table": table_name,
                                            "row": inst_id,
                                            "rule": check.name,
                                            "error": f"Illegal transition sequence from '{curr_s}' to '{next_s}'. Allowed: {allowed_next}.",
                                        })
                    else:
                        for idx, row in df.iterrows():
                            val = row.get(field_col)
                            if pd.notna(val):
                                s_val = str(val).strip()
                                if s_val not in all_states:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": idx,
                                        "rule": check.name,
                                        "error": f"State '{val}' is not in known states: {sorted(all_states)}.",
                                    })

            # 5. SEMANTIC INVARIANT
            elif check.kind == "semantic_invariant":
                table_name = check.table or ""
                if table_name not in tables:
                    for t in tables:
                        if t.lower() == table_name.lower():
                            table_name = t
                            break
                df = tables.get(table_name)
                if df is None:
                    if not is_auto:
                        violations_list.append({
                            "table": table_name,
                            "row": "N/A",
                            "rule": check.name,
                            "error": f"Table '{table_name}' is missing for semantic invariant check.",
                        })
                else:
                    eval_df = df.copy()
                    expr_text = f"{check.condition or ''} {check.assertion or ''} {check.expression or ''}"
                    cleaned_expr = re.sub(r"'[^']*'|\"[^\"]*\"", "", expr_text)
                    words = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", cleaned_expr)) - {
                        "or", "and", "not", "True", "False", "None", "abs", "min", "max", "len", "str", "int", "float", "bool", "is_none"
                    }
                    if is_auto and not words.issubset(set(eval_df.columns)):
                        continue

                    joined_tables: Set[str] = set()
                    for other_name, other_df in tables.items():
                        if other_name.lower() != table_name.lower() and instance_field in eval_df and instance_field in other_df:
                            is_referenced = bool(
                                re.search(rf"\b{re.escape(other_name)}\b", cleaned_expr, re.IGNORECASE)
                                or any(
                                    re.search(rf"\b{re.escape(col)}\b", cleaned_expr)
                                    for col in other_df.columns
                                    if col not in df.columns
                                )
                            )
                            if is_referenced:
                                eval_df = eval_df.merge(
                                    other_df,
                                    on=instance_field,
                                    how="left",
                                    suffixes=("", f"_{other_name}"),
                                )
                                joined_tables.add(other_name)
                    eval_df = _join_linked_catalogs(
                        definition, eval_df, table_name, tables, cleaned_expr, list(df.columns), joined_tables,
                    )

                    empty_scopes: Dict[str, Dict[str, Any]] = {}
                    # Column names listed once: iterating a pandas Index for every row is
                    # slow for wide tables.
                    own_columns = list(df.columns)
                    other_columns = {name: list(frame.columns) for name, frame in tables.items()}
                    for idx, row in eval_df.iterrows():
                        row_id = row.get(instance_field, idx)
                        row_dict = {}
                        for k, v in row.items():
                            col_str = str(k)
                            row_dict[col_str] = None if _is_missing(v) else v
                        row_dict["row"] = row_dict
                        row_dict["record"] = row_dict

                        # Provide table-level scoping for prefixes like Claim.status or Claim['status']
                        if table_name:
                            primary_scope = {
                                col: row_dict.get(col)
                                for col in own_columns
                                if col in row_dict
                            }
                            row_dict[table_name] = primary_scope
                            row_dict[table_name.lower()] = primary_scope

                        for other_name, other_df in tables.items():
                            if other_name.lower() != table_name.lower():
                                other_scope = {}
                                if other_name in joined_tables:
                                    for c in other_columns[other_name]:
                                        suffixed = f"{c}_{other_name}"
                                        if suffixed in row_dict:
                                            other_scope[c] = row_dict[suffixed]
                                        elif c not in df.columns and c in row_dict:
                                            other_scope[c] = row_dict[c]
                                        else:
                                            other_scope[c] = None
                                else:
                                    # Read-only and the same for every row: built once per check.
                                    if other_name not in empty_scopes:
                                        empty_scopes[other_name] = {c: None for c in other_columns[other_name]}
                                    other_scope = empty_scopes[other_name]
                                row_dict[other_name] = other_scope
                                row_dict[other_name.lower()] = other_scope

                        evaluator = _RestrictedExpressionEvaluator(row_dict, table_name=table_name)

                        if check.expression:
                            try:
                                passed = bool(evaluator.eval(check.expression))
                            except Exception as e:
                                violations_list.append({
                                    "table": table_name,
                                    "row": row_id,
                                    "rule": check.name,
                                    "error": f"Failed to evaluate semantic invariant '{check.expression}': {e}",
                                })
                                continue
                            if not passed:
                                violations_list.append({
                                    "table": table_name,
                                    "row": row_id,
                                    "rule": check.name,
                                    "error": f"Semantic invariant '{check.expression}' failed for row data.",
                                })
                        elif check.condition and check.assertion:
                            try:
                                cond_met = bool(evaluator.eval(check.condition))
                            except Exception as e:
                                violations_list.append({
                                    "table": table_name,
                                    "row": row_id,
                                    "rule": check.name,
                                    "error": f"Failed to evaluate semantic condition '{check.condition}': {e}",
                                })
                                continue

                            if cond_met:
                                try:
                                    assert_met = bool(evaluator.eval(check.assertion))
                                except Exception as e:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": row_id,
                                        "rule": check.name,
                                        "error": f"Failed to evaluate semantic assertion '{check.assertion}': {e}",
                                    })
                                    continue
                                if not assert_met:
                                    violations_list.append({
                                        "table": table_name,
                                        "row": row_id,
                                        "rule": check.name,
                                        "error": f"Semantic invariant violation: when '{check.condition}', expected '{check.assertion}'.",
                                    })

            # 6. CUSTOM RULE
            elif check.kind == "custom_rule":
                table_name = check.table or ""
                if table_name not in tables:
                    for t in tables:
                        if t.lower() == table_name.lower():
                            table_name = t
                            break
                df = tables.get(table_name)
                if df is None:
                    violations_list.append({
                        "table": table_name,
                        "row": "N/A",
                        "rule": check.name,
                        "error": f"Table '{table_name}' is missing for custom rule check.",
                    })
                elif check.expression:
                    eval_df = df.copy()
                    cleaned_expr = re.sub(r"'[^']*'|\"[^\"]*\"", "", check.expression)
                    joined_tables = set()
                    for other_name, other_df in tables.items():
                        if other_name.lower() != table_name.lower() and instance_field in eval_df and instance_field in other_df:
                            is_referenced = bool(
                                re.search(rf"\b{re.escape(other_name)}\b", cleaned_expr, re.IGNORECASE)
                                or any(
                                    re.search(rf"\b{re.escape(col)}\b", cleaned_expr)
                                    for col in other_df.columns
                                    if col not in df.columns
                                )
                            )
                            if is_referenced:
                                eval_df = eval_df.merge(
                                    other_df,
                                    on=instance_field,
                                    how="left",
                                    suffixes=("", f"_{other_name}"),
                                )
                                joined_tables.add(other_name)
                    eval_df = _join_linked_catalogs(
                        definition, eval_df, table_name, tables, cleaned_expr, list(df.columns), joined_tables,
                    )

                    empty_scopes: Dict[str, Dict[str, Any]] = {}
                    # Column names listed once: iterating a pandas Index for every row is
                    # slow for wide tables.
                    own_columns = list(df.columns)
                    other_columns = {name: list(frame.columns) for name, frame in tables.items()}
                    for idx, row in eval_df.iterrows():
                        row_id = row.get(instance_field, idx)
                        row_dict = {}
                        for k, v in row.items():
                            col_str = str(k)
                            row_dict[col_str] = None if _is_missing(v) else v
                        row_dict["row"] = row_dict
                        row_dict["record"] = row_dict
                        if table_name:
                            primary_scope = {
                                col: row_dict.get(col)
                                for col in own_columns
                                if col in row_dict
                            }
                            row_dict[table_name] = primary_scope
                            row_dict[table_name.lower()] = primary_scope

                        for other_name, other_df in tables.items():
                            if other_name.lower() != table_name.lower():
                                other_scope = {}
                                if other_name in joined_tables:
                                    for c in other_columns[other_name]:
                                        suffixed = f"{c}_{other_name}"
                                        if suffixed in row_dict:
                                            other_scope[c] = row_dict[suffixed]
                                        elif c not in df.columns and c in row_dict:
                                            other_scope[c] = row_dict[c]
                                        else:
                                            other_scope[c] = None
                                else:
                                    # Read-only and the same for every row: built once per check.
                                    if other_name not in empty_scopes:
                                        empty_scopes[other_name] = {c: None for c in other_columns[other_name]}
                                    other_scope = empty_scopes[other_name]
                                row_dict[other_name] = other_scope
                                row_dict[other_name.lower()] = other_scope

                        evaluator = _RestrictedExpressionEvaluator(row_dict, table_name=table_name)
                        try:
                            passed = bool(evaluator.eval(check.expression))
                        except Exception as e:
                            violations_list.append({
                                "table": table_name,
                                "row": row_id,
                                "rule": check.name,
                                "error": f"Failed to evaluate custom rule '{check.expression}': {e}",
                            })
                            continue
                        if not passed:
                            violations_list.append({
                                "table": table_name,
                                "row": row_id,
                                "rule": check.name,
                                "error": f"Custom rule '{check.expression}' failed for row data.",
                            })

            # 7. A TOTAL AND THE ROWS IT ADDS UP
            elif check.kind == "sum_matches":
                rule = sum_rule(check, definition.schemas)
                missing_fields = [
                    f"{table}.{column}"
                    for table, columns in (
                        (rule.total_table, (*(rule.total_fields or (rule.total,)), rule.key)), (rule.part_table, (*rule.part_fields, rule.link)),
                    )
                    for column in columns
                    if tables.get(table) is None or column not in tables[table].columns
                ]
                if missing_fields:
                    violations_list.append({
                        "table": rule.total_table,
                        "row": "N/A",
                        "rule": check.name,
                        "error": f"{', '.join(missing_fields)} is missing from generated data.",
                    })
                else:
                    violations_list.extend(broken_sums(rule, definition.schemas, tables, instance_field))

            results.append({
                "name": check.name,
                "violations": len(violations_list),
                "details": violations_list,
            })

        return results

    @classmethod
    def validate_causal_workflow(
        cls,
        definition: ScenarioDefinition,
        tables: Mapping[str, pd.DataFrame],
    ) -> Tuple[List[Dict[str, Any]], List[ViolationReport]]:
        """Run post-generation causal integrity pass and return both metrics and structured violations."""
        check_results = cls.evaluate_checks(definition, tables)
        violations: List[ViolationReport] = []
        for result in check_results:
            for detail in result.get("details", []):
                violations.append(
                    ViolationReport(
                        table=detail["table"],
                        row=detail["row"],
                        rule=detail["rule"],
                        error=detail["error"],
                    )
                )
        return check_results, violations

    @staticmethod
    def _build_row_contexts(
        definition: ScenarioDefinition,
        tables: Mapping[str, pd.DataFrame],
        step_index: int,
        table: str,
        row_keys: Sequence[str],
    ) -> List[Dict[str, Any]]:
        instance_field = definition.instance_id_field
        path_field = definition.path_field
        frame = tables[table]
        contexts: List[Dict[str, Any]] = []
        records_by_table: Dict[str, Dict[Any, List[Dict[str, Any]]]] = {}
        shown = _ContextRecords(definition)

        for context_step in definition.steps[: step_index + 1]:
            context_frame = tables[context_step.table]
            by_instance: Dict[Any, List[Dict[str, Any]]] = {}
            # One to_dict for the whole table: per-instance groups cost a pandas
            # call per column each, which is slow for wide tables. Only the
            # fields contexts show are converted.
            fields = shown.fields_of(context_step.table)
            if fields is not None:
                context_frame = context_frame[[
                    column for column in context_frame.columns
                    if column in fields or column in (instance_field, path_field)
                ]]
            for record in context_frame.to_dict(orient="records"):
                instance_id = record[instance_field]
                if _is_missing(instance_id):
                    continue
                by_instance.setdefault(instance_id, []).append(
                    _known_record(record, instance_field, path_field)
                )
            records_by_table[context_step.table] = by_instance

        # Shared rows by key, and which fields of each table point at them.
        catalogs = set(definition.catalog_tables())
        catalog_rows: Dict[Tuple[str, str], Dict[Any, Dict[str, Any]]] = {}
        catalog_links: Dict[str, List[Tuple[str, str, str]]] = {}
        for linked_table in [*(item.table for item in definition.steps[: step_index + 1])]:
            for child_field, (parent_table, parent_field) in _foreign_keys(
                definition.schemas[linked_table]
            ).items():
                if parent_table not in catalogs:
                    continue
                catalog_links.setdefault(linked_table, []).append((child_field, parent_table, parent_field))
                if (parent_table, parent_field) not in catalog_rows:
                    catalog_rows[(parent_table, parent_field)] = {
                        _json_safe(record[parent_field]): _known_record(record, instance_field, path_field)
                        for record in tables[parent_table].to_dict(orient="records")
                    }

        for row_key, row in zip(row_keys, frame.to_dict(orient="records")):
            instance_id = row[instance_field]
            known_records: Dict[str, List[Dict[str, Any]]] = {}
            for context_step in definition.steps[: step_index + 1]:
                records = records_by_table[context_step.table].get(instance_id, [])
                if records:
                    known_records[context_step.table] = records
            linked: Dict[str, List[Dict[str, Any]]] = {}
            sources = [(table, [_known_record(row, instance_field, path_field)]), *known_records.items()]
            for source_table, records in sources:
                for child_field, parent_table, parent_field in catalog_links.get(source_table, []):
                    for record in records:
                        found = catalog_rows[(parent_table, parent_field)].get(record.get(child_field))
                        if found is not None and found not in linked.setdefault(parent_table, []):
                            linked[parent_table].append(found)
            for parent_table, records in linked.items():
                if records:
                    known_records[parent_table] = records[:20]

            contexts.append(
                {
                    "rowKey": row_key,
                    "scenarioInstanceId": instance_id,
                    "scenarioPath": row[path_field],
                    "currentTable": table,
                    "currentRow": _known_record(row, instance_field, path_field),
                    "knownRecords": {
                        name: [shown(name, record) for record in records]
                        for name, records in known_records.items()
                    },
                }
            )
        return contexts

    def _row_request_kwargs(self, kwargs: Mapping[str, Any], rows: int) -> Dict[str, Any]:
        """Arguments for one request of row contexts, which the model always answers directly.

        Code-gen for a table, when wanted, runs before these requests (see
        ``_enrich_rows``); a request must not start code-gen again on its own.
        """
        request = {**kwargs, "batch_size": rows}
        if callable(getattr(self.generator, "generate_columns_with_code", None)):
            request["generation_mode"] = "direct"
        return request

    def _wants_code(self, rows: int) -> bool:
        """Whether a table of ``rows`` rows gets model-written code (generation mode / threshold)."""
        if not callable(getattr(self.generator, "generate_columns_with_code", None)):
            return False
        config = getattr(self.generator, "model_config", None)
        mode = getattr(config, "generation_mode", "direct")
        if mode == "codegen":
            return True
        if mode == "auto":
            threshold = getattr(config, "codegen_threshold", 500)
            return isinstance(threshold, int) and rows > threshold
        return False

    def _fill_with_code(
        self,
        table: str,
        schema: Mapping[str, Any],
        contexts: Sequence[Mapping[str, Any]],
        base_prompt: str,
    ) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
        """Fill what code can fill; returns (row key + those fields, the schema left for the model)."""
        fields = list(_schema_fields(schema))
        rows = _code_context_frame(contexts, fields)
        if "record_number" in rows.columns:
            base_prompt += (
                f"\n\nrecord_number is the row's position (1, 2, 3...) among the {table} rows of the same "
                "parent and record_count is how many there are: use them for line and sequence numbers."
            )
        try:
            frame, left, _ = self.generator.generate_columns_with_code(  # type: ignore[union-attr]
                table, dict(schema), rows, prompt=base_prompt,
            )
        except CodegenRunnerUnavailable as error:
            # The code runner itself is down: not the model's fault. Small tables
            # can still be written row by row; large ones fail with the real reason.
            if len(contexts) > _MODEL_ROWS_PER_CODE_TABLE:
                raise CodeGenerationFailed(
                    f"Syda's code runner wasn't available, so the code for '{table}' couldn't run "
                    f"({error}). This isn't a problem with the AI model. Run it again in a minute; "
                    "if it keeps happening, check that the code runner service is up."
                ) from None
            print(f"[syda] Code runner unavailable for '{table}' ({error}); the model fills it row by row.")
            return None, dict(schema)
        except Exception as error:  # the model or the sandbox failed: fall back to the model
            print(f"[syda] Code-gen for '{table}' failed ({error}); the model fills it row by row.")
            return None, dict(schema)
        accepted = [
            field for field in fields
            if field not in left and field in frame.columns
            and _code_values_usable(frame[field], schema[field])
        ]
        if not accepted:
            return None, dict(schema)
        part = frame[accepted].copy()
        for field in accepted:
            if _is_unique(schema[field]):
                part[field] = _distinct(part[field].tolist(), schema[field])
        part.insert(0, _ROW_KEY_FIELD, [str(item["rowKey"]) for item in contexts])
        return part, {name: value for name, value in schema.items() if name not in accepted}

    def _enrich_with_ready_made(
        self,
        table: str,
        schema: Mapping[str, Any],
        ready: Dict[str, str],
        contexts: List[Dict[str, Any]],
        base_prompt: str,
        kwargs: Mapping[str, Any],
        batch_size: Optional[int],
        advance: Callable[[int, str], None],
        code_columns: Dict[str, List[str]],
        *,
        shared: bool,
        shown: Optional[Set[str]],
    ) -> pd.DataFrame:
        """Fill the fields that name a ready-made generator, then the rest as usual.

        The ready-made values join each row's context, so the code and the model
        write the other fields to match them (a note about the member's city).
        """
        known = [dict(item.get("currentRow") or {}) for item in contexts]
        constraints = {
            name: field_constraints(schema[name]) for name in ready if isinstance(schema[name], Mapping)
        }
        values = ready_made.fill(ready, len(contexts), constraints=constraints, known=known, salt=table)
        part = pd.DataFrame({_ROW_KEY_FIELD: [str(item["rowKey"]) for item in contexts], **values})
        print(f"[syda] '{table}': {', '.join(ready)} filled by ready-made generators, {len(contexts):,} rows")
        rest = {name: value for name, value in schema.items() if name not in ready}
        if not _schema_fields(rest):
            advance(len(contexts), table)
            return part
        visible = [name for name in ready if shown is None or name in shown]
        enriched_contexts = [
            {**item, "currentRow": {**(item.get("currentRow") or {}),
                                     **{name: _json_safe(values[name][i]) for name in visible}}}
            for i, item in enumerate(contexts)
        ]
        others = self._enrich_rows(
            table, rest, enriched_contexts, base_prompt, kwargs, batch_size, advance, code_columns,
            shared=shared, shown=shown, row_specific=set(ready),
        )
        others = others.copy()
        others[_ROW_KEY_FIELD] = others[_ROW_KEY_FIELD].astype(str)
        return part.merge(others, on=_ROW_KEY_FIELD, how="left")

    def _enrich_rows(
        self,
        table: str,
        schema: Mapping[str, Any],
        contexts: List[Dict[str, Any]],
        base_prompt: str,
        kwargs: Mapping[str, Any],
        batch_size: Optional[int],
        advance: Callable[[int, str], None],
        code_columns: Dict[str, List[str]],
        *,
        shared: bool = False,
        shown: Optional[Set[str]] = None,
        row_specific: Optional[Set[str]] = None,
    ) -> pd.DataFrame:
        """The row key and ``schema``'s fields for each row context.

        Large tables (see ``_wants_code``) get model-written code for the fields
        code can fill; the rest (free text) go to the model in chunks, with the
        code's values added to each row's context so the text matches them
        (only the fields in ``shown``, when given: a wide row in full would
        make each request many times larger).
        """
        ready = _ready_made_fields(schema)
        if ready and contexts:
            return self._enrich_with_ready_made(
                table, schema, ready, contexts, base_prompt, kwargs, batch_size, advance, code_columns,
                shared=shared, shown=shown,
            )
        code_part: Optional[pd.DataFrame] = None
        model_schema: Dict[str, Any] = dict(schema)
        everything = contexts
        donors: Optional[List[int]] = None
        if contexts and self._wants_code(len(contexts)):
            code_part, model_schema = self._fill_with_code(table, schema, contexts, base_prompt)
            if code_part is None and len(contexts) > _MODEL_ROWS_PER_CODE_TABLE:
                raise CodeGenerationFailed(
                    f"The AI couldn't write working code for '{table}', and {len(contexts):,} rows are too "
                    "many for it to write one by one. Run it again, or try another model."
                )
        if code_part is not None:
            code_columns[table] = [c for c in code_part.columns if c != _ROW_KEY_FIELD]
            if _schema_fields(model_schema) and len(contexts) > _MODEL_ROWS_PER_CODE_TABLE:
                values = code_part.drop(columns=[_ROW_KEY_FIELD])
                known = _code_context_frame(contexts, list(_schema_fields(schema)))
                chosen, donors = _rows_to_reuse(pd.concat([known, values.reset_index(drop=True)], axis=1), table)
                contexts = [contexts[position] for position in chosen]
                if row_specific:  # text reused for other rows mustn't name this row's place or person
                    contexts = [
                        {**item, "currentRow": {k: v for k, v in (item.get("currentRow") or {}).items() if k not in row_specific}}
                        for item in contexts
                    ]
                base_prompt += _REUSE_NOTE
                print(
                    f"[syda] '{table}': the model writes {', '.join(_schema_fields(model_schema))} for "
                    f"{len(chosen)} rows, reused for {len(everything):,}."
                )
            wanted = {str(item["rowKey"]) for item in contexts}
            by_key = (
                code_part[code_part[_ROW_KEY_FIELD].isin(wanted)].set_index(_ROW_KEY_FIELD).to_dict(orient="index")
                if _schema_fields(model_schema) else {}
            )
            contexts = [
                {**item, "currentRow": {**item.get("currentRow", {}), **{
                    k: _json_safe(v) for k, v in by_key.get(str(item["rowKey"]), {}).items() if not _is_missing(v) and (shown is None or k in shown)
                }}}
                for item in contexts
            ]

        if not _schema_fields(model_schema):
            advance(len(contexts), table)
            return cast(pd.DataFrame, code_part)
        batch_size = _request_rows(model_schema, batch_size)

        label_field = _first_text_field(model_schema, set()) if shared else None
        made: List[str] = []
        parts: List[pd.DataFrame] = []
        for start in range(0, len(contexts), batch_size):
            chunk_contexts = contexts[start : start + batch_size]
            chunk_keys = [item["rowKey"] for item in chunk_contexts]
            request_schema = {
                _ROW_KEY_FIELD: {
                    "type": "text",
                    "description": "Copy the rowKey from the matching context exactly.",
                    "constraints": {"enum": chunk_keys},
                },
                **model_schema,
            }
            already = (
                f"\n\nRows already made (don't repeat them): {'; '.join(made[-150:])}"
                if made else ""
            )
            request_kwargs = self._row_request_kwargs(kwargs, len(chunk_contexts))
            enriched = self.generator.generate_for_schemas(  # type: ignore[union-attr]
                schemas={table: request_schema},
                prompts={table: _scenario_enrichment_prompt(base_prompt, chunk_contexts) + already},
                sample_sizes={table: len(chunk_contexts)},
                **request_kwargs,
            )
            if table not in enriched:
                kind = "shared table" if shared else "scenario table"
                raise ValueError(f"Generator did not return {kind} '{table}'.")
            part = self._settle_chunk(
                table, model_schema, chunk_contexts, enriched[table], base_prompt, request_kwargs,
                reused=code_part is not None and donors is not None,
            )
            self._validate_enrichment_chunk(table, model_schema, chunk_keys, part)
            parts.append(part)
            if label_field:
                made.extend(str(value) for value in part[label_field].tolist() if not _is_missing(value))
            advance(len(chunk_contexts), table)

        model_part = pd.concat(parts, ignore_index=True)
        if code_part is None:
            return model_part
        model_part = model_part[[_ROW_KEY_FIELD, *_schema_fields(model_schema)]].copy()
        model_part[_ROW_KEY_FIELD] = model_part[_ROW_KEY_FIELD].astype(str)
        if donors is not None:
            model_part = _reuse_rows(model_part, contexts, everything, donors, model_schema)
            advance(len(everything) - len(contexts), table)
        return code_part.merge(model_part, on=_ROW_KEY_FIELD, how="left")

    @staticmethod
    def _catalog_contexts(
        definition: ScenarioDefinition,
        tables: Mapping[str, pd.DataFrame],
        table: str,
        row_keys: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Contexts for a shared table: each row and the shared rows it links to."""
        instance_field = definition.instance_id_field
        path_field = definition.path_field
        links = _foreign_keys(definition.schemas[table])
        parents = {
            (parent_table, parent_field): {
                _json_safe(record[parent_field]): _known_record(record, instance_field, path_field)
                for record in tables[parent_table].to_dict(orient="records")
            }
            for parent_table, parent_field in links.values()
        }
        contexts = []
        shown = _ContextRecords(definition)
        for row_key, row in zip(row_keys, tables[table].to_dict(orient="records")):
            current = _known_record(row, instance_field, path_field)
            known: Dict[str, List[Dict[str, Any]]] = {}
            for child_field, target in links.items():
                found = parents[target].get(current.get(child_field))
                if found is not None:
                    known.setdefault(target[0], []).append(shown(target[0], found))
            contexts.append({"rowKey": row_key, "currentTable": table, "currentRow": current, "knownRecords": known})
        return contexts

    def _settle_chunk(
        self,
        table: str,
        schema: Mapping[str, Any],
        chunk_contexts: List[Dict[str, Any]],
        part: pd.DataFrame,
        base_prompt: str,
        request_kwargs: Mapping[str, Any],
        *,
        reused: bool,
    ) -> pd.DataFrame:
        """The model's rows for a chunk, one per row key, as far as they can be had.

        Models sometimes repeat a row key or skip one, most often when the rows look
        alike. Repeats and keys that weren't asked for are dropped and the missing
        rows asked for once more. Text that is reused for many rows anyway (``reused``)
        fills a row still missing from another row of the chunk. Anything else left
        over leaves the first answer for ``_validate_enrichment_chunk`` to report.
        """
        expected = [str(item["rowKey"]) for item in chunk_contexts]
        if _ROW_KEY_FIELD not in part.columns or not set(_schema_fields(schema)) <= set(part.columns):
            return part

        def clean(frame: pd.DataFrame) -> pd.DataFrame:
            frame = frame.copy()
            frame[_ROW_KEY_FIELD] = frame[_ROW_KEY_FIELD].astype(str)
            frame = frame[frame[_ROW_KEY_FIELD].isin(set(expected))]
            return frame.drop_duplicates(subset=[_ROW_KEY_FIELD], keep="first")

        original = part
        part = clean(part)
        missing = [key for key in expected if key not in set(part[_ROW_KEY_FIELD])]
        if missing:
            again = [item for item in chunk_contexts if str(item["rowKey"]) in set(missing)]
            request_schema = {
                _ROW_KEY_FIELD: {
                    "type": "text",
                    "description": "Copy the rowKey from the matching context exactly.",
                    "constraints": {"enum": missing},
                },
                **schema,
            }
            try:
                retry = self.generator.generate_for_schemas(  # type: ignore[union-attr]
                    schemas={table: request_schema},
                    prompts={table: _scenario_enrichment_prompt(base_prompt, again)},
                    sample_sizes={table: len(again)},
                    **self._row_request_kwargs(dict(request_kwargs), len(again)),
                ).get(table)
            except Exception:  # the first answer still stands; what's missing is handled below
                retry = None
            if retry is not None and _ROW_KEY_FIELD in retry.columns and set(_schema_fields(schema)) <= set(retry.columns):
                part = clean(pd.concat([part, retry[[c for c in part.columns if c in retry.columns]]], ignore_index=True))
            missing = [key for key in expected if key not in set(part[_ROW_KEY_FIELD])]
        if missing and reused and len(part):
            copies = part.iloc[[i % len(part) for i in range(len(missing))]].copy()
            copies[_ROW_KEY_FIELD] = missing
            part = pd.concat([part, copies], ignore_index=True)
            print(f"[syda] '{table}': the model skipped {len(missing)} row(s); they reuse another row's text.")
        elif missing:
            return original  # its own words say what went wrong
        order = {key: position for position, key in enumerate(expected)}
        return part.sort_values(_ROW_KEY_FIELD, key=lambda keys: keys.map(order)).reset_index(drop=True)

    @staticmethod
    def _validate_enrichment_chunk(
        table: str,
        schema: Mapping[str, Any],
        expected_keys: Sequence[str],
        frame: pd.DataFrame,
    ) -> None:
        required_fields = {_ROW_KEY_FIELD, *_schema_fields(schema)}
        missing_fields = required_fields - set(frame.columns)
        if missing_fields:
            raise ValueError(
                f"Generator omitted fields from '{table}': "
                f"{', '.join(sorted(missing_fields))}."
            )
        if len(frame) != len(expected_keys):
            raise ValueError(
                f"Generator returned {len(frame)} rows for '{table}', "
                f"expected {len(expected_keys)}."
            )

        actual_keys: List[str] = [str(k) for k in frame[_ROW_KEY_FIELD].tolist()]
        duplicate_keys: List[str] = sorted(
            {key for key in actual_keys if actual_keys.count(key) > 1}
        )
        if duplicate_keys:
            raise ValueError(
                f"Generator returned duplicate row keys for '{table}': "
                f"{', '.join(duplicate_keys)}."
            )
        if set(actual_keys) != set(expected_keys):
            missing: List[str] = sorted(set(expected_keys) - set(actual_keys))
            unexpected: List[str] = sorted(set(actual_keys) - set(expected_keys))
            details: List[str] = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if unexpected:
                details.append(f"unexpected {', '.join(unexpected)}")
            raise ValueError(
                f"Generator returned invalid row keys for '{table}': "
                f"{'; '.join(details)}."
            )

    @staticmethod
    def _merge_enrichment_table(
        definition: ScenarioDefinition,
        table: str,
        ledger: pd.DataFrame,
        schema: Mapping[str, Any],
        row_keys: Sequence[str],
        generated: pd.DataFrame,
        metadata: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        indexed = generated.copy().set_index(_ROW_KEY_FIELD, drop=True)
        indexed.index = indexed.index.astype(str)
        indexed = indexed.loc[list(row_keys)].reset_index(drop=True).astype(object)
        frame = ledger.copy().reset_index(drop=True).astype(object)

        for column in _schema_fields(schema):
            mask = frame[column].isna()
            frame.loc[mask, column] = getattr(indexed.loc[mask, column], "values", indexed.loc[mask, column])

        declared = list(_schema_fields(definition.schemas[table]))
        if metadata is None:
            metadata = [definition.instance_id_field, definition.path_field]
        cols: List[str] = [*declared, *metadata]
        return pd.DataFrame(frame[cols])

    @staticmethod
    def _apply_values(
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
        row_plans: Mapping[str, Sequence[Tuple[int, ScenarioPath, int]]],
    ) -> None:
        for step in definition.steps:
            frame = tables[step.table]
            rows = row_plans[step.table]
            # A list means "one of these": each row on the path gets one, spread
            # evenly and in a repeatable order.
            row_count_by_path: Dict[str, int] = {}
            for _, path, _ in rows:
                row_count_by_path[path.name] = row_count_by_path.get(path.name, 0) + 1
            picks: Dict[Tuple[str, str], List[Any]] = {}
            for row_index, (_, path, _) in enumerate(rows):
                values = dict(step.values)
                values.update(path.overrides.get(step.name, {}))
                for field, value in values.items():
                    if field not in definition.schemas[step.table]:
                        raise ValueError(
                            f"Scenario value targets unknown field "
                            f"'{step.table}.{field}'."
                        )
                    if isinstance(value, (list, tuple)):
                        key = (path.name, field)
                        if key not in picks:
                            picks[key] = _spread_choices(
                                list(value),
                                row_count_by_path[path.name],
                                f"{definition.name}|{step.name}|{path.name}|{field}|choices",
                            )
                        value = picks[key].pop()
                    frame.at[row_index, field] = value

    @staticmethod
    def _apply_timestamps(
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
        row_plans: Mapping[str, Sequence[Tuple[int, ScenarioPath, int]]],
        *,
        start_at: Optional[Union[date, datetime]],
        instance_count: int,
    ) -> None:
        """Spread instances over the period and space each instance's steps.

        Instances start at irregular, increasing times across the period (the
        last year by default, or one day per instance after ``start_at``). Each instance moves
        through its steps at its own pace of one to three times the step
        offsets. Rows of a repeated step are staggered inside the gap before the
        next step, so every row of one step precedes every row of the next.
        """
        offsets = {
            step.name: (
                step.time_offset_days
                if step.time_offset_days is not None
                else step_index
            )
            for step_index, step in enumerate(definition.steps)
            if step.timestamp_field
        }
        max_pace = 3.0
        max_workflow_offset = max(offsets.values(), default=0)
        # Days after an instance starts by which its last row has happened.
        latest_step_days = int(max_workflow_offset * max_pace + max_pace) + 1
        if start_at is None:
            # Spread instances over about the last year, however many there are.
            span_days = max(364 - (latest_step_days - max_workflow_offset), 0)
            base = date.today() - timedelta(days=span_days + latest_step_days)
        else:
            span_days = max(instance_count - 1, 0)
            base = start_at
        if isinstance(base, date) and not isinstance(base, datetime):
            base_datetime = datetime.combine(base, time.min)
        else:
            base_datetime = base

        rng = random.Random(f"{definition.name}|{instance_count}|timeline")
        span_minutes = span_days * 24 * 60
        starts = sorted(rng.uniform(0, span_minutes) for _ in range(instance_count))
        if start_at is not None and starts:
            starts[0] = 0.0
        paces = [rng.uniform(1.0, max_pace) for _ in range(instance_count)]

        for step_index, step in enumerate(definition.steps):
            if not step.timestamp_field:
                continue
            field_type = _field_type(
                definition.schemas[step.table][step.timestamp_field]
            )
            offset_days = offsets[step.name]
            plans = row_plans[step.table]
            rows_per_instance: Dict[int, int] = {}
            for instance_index, _, _ in plans:
                rows_per_instance[instance_index] = (
                    rows_per_instance.get(instance_index, 0) + 1
                )
            values: List[str] = []
            for instance_index, _, ordinal in plans:
                pace = paces[instance_index]
                # Repeated rows share 90% of the one-day gap (scaled by pace)
                # before the next step's offset.
                stagger_days = 0.9 * pace * ordinal / rows_per_instance[instance_index]
                value = base_datetime + timedelta(
                    minutes=starts[instance_index],
                    days=offset_days * pace + stagger_days,
                )
                values.append(
                    value.date().isoformat()
                    if field_type == "date"
                    else value.replace(microsecond=0).isoformat()
                )
            tables[step.table][step.timestamp_field] = values

    @staticmethod
    def _align_foreign_keys(
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
        row_plans: Mapping[str, Sequence[Tuple[int, ScenarioPath, int]]],
    ) -> None:
        instance_field = definition.instance_id_field
        catalogs = set(definition.catalog_tables())
        # Shared tables link to earlier shared tables: spread over all their rows.
        for catalog in definition.catalog_tables():
            child = tables[catalog]
            for child_field, (parent_table, parent_field) in _foreign_keys(
                definition.schemas[catalog]
            ).items():
                values = tables[parent_table][parent_field].tolist()
                rng = random.Random(f"{definition.name}|{catalog}|{child_field}|catalog")
                child[child_field] = [rng.choice(values) for _ in range(len(child))]
        for step in definition.steps:
            child = tables[step.table]
            for child_field, (parent_table, parent_field) in _foreign_keys(
                definition.schemas[step.table]
            ).items():
                if parent_table in catalogs:
                    child[child_field] = _pick_catalog_rows(
                        tables[parent_table][parent_field].tolist(),
                        child[instance_field].tolist(),
                        random.Random(f"{definition.name}|{step.table}|{child_field}|catalog"),
                    )
                    continue
                parent = tables.get(parent_table)
                if parent is None:
                    raise ValueError(
                        f"Scenario table '{step.table}' references missing parent "
                        f"table '{parent_table}'."
                    )
                if child_field not in child or parent_field not in parent:
                    raise ValueError(
                        f"Foreign key {step.table}.{child_field} -> "
                        f"{parent_table}.{parent_field} is missing from generated data."
                    )
                parent_rows = {
                    instance_id: group[parent_field].tolist()
                    for instance_id, group in parent.groupby(instance_field, sort=False)
                }
                if _step_parent(definition, step) is not None:
                    # Each parent row gets its own block of rows, within the step's range where possible.
                    plans = row_plans[step.table]
                    rng = random.Random(f"{definition.name}|{step.table}|{child_field}|blocks")
                    rows_of: Dict[str, List[int]] = {}
                    for row_index, instance_id in enumerate(child[instance_field]):
                        rows_of.setdefault(instance_id, []).append(row_index)
                    for instance_id, rows in rows_of.items():
                        candidates = parent_rows.get(instance_id, [])
                        if not candidates:
                            raise ValueError(
                                f"Scenario instance '{instance_id}' has a '{step.table}' "
                                f"record without a '{parent_table}' parent."
                            )
                        path = plans[rows[0]][1]
                        custom = path.records_per_instance.get(step.name)
                        low, high = (
                            (custom.min, custom.max or custom.min) if custom
                            else (step.records_per_instance, step.max_records_per_instance or step.records_per_instance)
                        )
                        split = _per_parent(len(rows), len(candidates), low, high, rng)
                        targets = [key for key, size in zip(candidates, split) for _ in range(size)]
                        for row_index, key in zip(rows, targets):
                            child.at[row_index, child_field] = key
                    continue
                occurrence: Dict[str, int] = {}
                for row_index, instance_id in enumerate(child[instance_field]):
                    candidates = parent_rows.get(instance_id, [])
                    if not candidates:
                        raise ValueError(
                            f"Scenario instance '{instance_id}' has a '{step.table}' "
                            f"record without a '{parent_table}' parent."
                        )
                    position = occurrence.get(instance_id, 0)
                    child.at[row_index, child_field] = candidates[
                        position % len(candidates)
                    ]
                    occurrence[instance_id] = position + 1

    @staticmethod
    def _apply_bindings(
        definition: ScenarioDefinition,
        tables: Dict[str, pd.DataFrame],
    ) -> None:
        instance_field = definition.instance_id_field
        for binding in definition.bindings:
            source_table, source_field = _split_reference(binding.source)
            source = tables[source_table]
            values = source.set_index(instance_field)[source_field].to_dict()
            for target in binding.targets:
                target_table, target_field = _split_reference(target)
                frame = tables[target_table]
                if not frame.empty:
                    missing_instances = sorted(set(frame[instance_field]) - set(values))
                    if missing_instances:
                        raise ValueError(
                            f"Binding '{binding.name}' has no source value for "
                            f"scenario instances: {', '.join(missing_instances)}."
                        )
                    frame[target_field] = pd.Series(
                        [values[instance_id] for instance_id in frame[instance_field]],
                        index=frame.index,
                        dtype=object,
                    )
                    if frame[target_field].isna().any():
                        raise ValueError(
                            f"Binding '{binding.name}' produced missing values for "
                            f"target '{target}'."
                        )

    @staticmethod
    def _validate_result(
        definition: ScenarioDefinition,
        plan: ScenarioPlan,
        tables: Mapping[str, pd.DataFrame],
    ) -> None:
        """Reject output that violates ledger-owned structural invariants."""
        errors: List[str] = []
        instance_field = definition.instance_id_field
        path_field = definition.path_field

        for step in definition.steps:
            table = step.table
            expected = plan.tables[table].reset_index(drop=True)
            actual = tables.get(table)
            if actual is None:
                errors.append(f"missing table '{table}'")
                continue
            actual = actual.reset_index(drop=True)
            if len(actual) != len(expected):
                errors.append(
                    f"table '{table}' has {len(actual)} rows; expected {len(expected)}"
                )
                continue

            for column in expected.columns:
                if column not in actual:
                    errors.append(f"table '{table}' is missing column '{column}'")
                    continue
                planned = expected[column]
                for row_index in planned[planned.notna()].index:
                    if not _values_equal(
                        actual.at[row_index, column], planned.at[row_index]
                    ):
                        errors.append(
                            f"table '{table}' row {row_index + 1} changed "
                            f"ledger field '{column}'"
                        )
                        break

            for primary_key in _primary_key_fields(definition.schemas[table]):
                if actual[primary_key].isna().any():
                    errors.append(
                        f"table '{table}' has missing primary key '{primary_key}'"
                    )
                if actual[primary_key].duplicated().any():
                    errors.append(
                        f"table '{table}' has duplicate primary key '{primary_key}'"
                    )

            if not actual.empty:
                valid_paths = {
                    path.name
                    for path in definition.resolved_paths()
                    if step.name in path.steps
                }
                unexpected_paths = set(actual[path_field]) - valid_paths
                if unexpected_paths:
                    errors.append(
                        f"table '{table}' contains invalid paths: "
                        f"{', '.join(sorted(unexpected_paths))}"
                    )

        catalogs = set(definition.catalog_tables())
        for catalog in definition.catalogs:
            expected = plan.tables[catalog.table].reset_index(drop=True)
            actual = tables.get(catalog.table)
            if actual is None or len(actual) != len(expected):
                errors.append(
                    f"shared table '{catalog.table}' has "
                    f"{0 if actual is None else len(actual)} rows; expected {len(expected)}"
                )
                continue
            actual = actual.reset_index(drop=True)
            for column in expected.columns:
                planned = expected[column]
                for row_index in planned[planned.notna()].index:
                    if not _values_equal(actual.at[row_index, column], planned.at[row_index]):
                        errors.append(
                            f"shared table '{catalog.table}' row {row_index + 1} changed "
                            f"ledger field '{column}'"
                        )
                        break
            for primary_key in _primary_key_fields(definition.schemas[catalog.table]):
                if actual[primary_key].isna().any() or actual[primary_key].duplicated().any():
                    errors.append(
                        f"shared table '{catalog.table}' has missing or duplicate primary key '{primary_key}'"
                    )
            for child_field, (parent_table, parent_field) in _foreign_keys(
                definition.schemas[catalog.table]
            ).items():
                allowed = set(tables[parent_table][parent_field].tolist())
                if not set(actual[child_field].tolist()) <= allowed:
                    errors.append(f"foreign key {catalog.table}.{child_field} does not resolve")

        for step in definition.steps:
            child = tables[step.table]
            for child_field, (parent_table, parent_field) in _foreign_keys(
                definition.schemas[step.table]
            ).items():
                parent = tables[parent_table]
                if parent_table in catalogs:
                    allowed = set(parent[parent_field].tolist())
                    if not set(child[child_field].tolist()) <= allowed:
                        errors.append(
                            f"foreign key {step.table}.{child_field} does not resolve "
                            f"to a row of shared table '{parent_table}'"
                        )
                    continue
                if parent[parent_field].isna().any():
                    errors.append(
                        f"referenced parent field {parent_table}.{parent_field} "
                        "contains missing values"
                    )
                if parent[parent_field].duplicated().any():
                    errors.append(
                        f"referenced parent field {parent_table}.{parent_field} "
                        "contains duplicate values"
                    )
                # Only the key and instance columns are read: whole rows are slow for wide tables.
                parent_instances: Dict[Any, Set[str]] = {}
                for parent_key, parent_instance in zip(
                    parent[parent_field].tolist(), parent[instance_field].tolist()
                ):
                    parent_instances.setdefault(parent_key, set()).add(parent_instance)
                for child_key, child_instance in zip(
                    child[child_field].tolist(), child[instance_field].tolist()
                ):
                    matching_instances = parent_instances.get(child_key, set())
                    if child_instance not in matching_instances:
                        errors.append(
                            f"foreign key {step.table}.{child_field} does not resolve "
                            "within its scenario instance"
                        )
                        break

        for binding in definition.bindings:
            source_table, source_field = _split_reference(binding.source)
            source_values = (
                tables[source_table].set_index(instance_field)[source_field].to_dict()
            )
            for target in binding.targets:
                target_table, target_field = _split_reference(target)
                target_frame = tables[target_table]
                for target_instance, target_value in zip(
                    target_frame[instance_field].tolist(), target_frame[target_field].tolist()
                ):
                    expected_value = source_values.get(target_instance, pd.NA)
                    if not _values_equal(target_value, expected_value):
                        errors.append(
                            f"binding '{binding.name}' does not match target '{target}'"
                        )
                        break

        # Each step's earliest and latest time per instance, read in one pass:
        # filtering every table once per instance took quadratic time.
        parsed: Dict[Any, Any] = {}

        def timestamp(value: Any) -> Any:
            try:
                if value not in parsed:
                    parsed[value] = pd.to_datetime(value, errors="coerce")
                return parsed[value]
            except TypeError:  # unhashable
                return pd.to_datetime(value, errors="coerce")

        step_times: Dict[str, Dict[Any, Optional[Tuple[Any, Any]]]] = {}
        for step in definition.steps:
            if not step.timestamp_field:
                continue
            rows = tables[step.table]
            by_instance: Dict[Any, Optional[Tuple[Any, Any]]] = {}
            for instance_id, value in zip(
                rows[instance_field].tolist(), rows[step.timestamp_field].tolist()
            ):
                moment = timestamp(value)
                if moment is None or pd.isna(moment):
                    by_instance[instance_id] = None  # invalid timestamps
                elif instance_id not in by_instance:
                    by_instance[instance_id] = (moment, moment)
                elif by_instance[instance_id] is not None:
                    earliest, latest = by_instance[instance_id]  # type: ignore[misc]
                    by_instance[instance_id] = (min(earliest, moment), max(latest, moment))
            step_times[step.name] = by_instance

        for instance_id in plan.instance_ids:
            previous_max: Optional[pd.Timestamp] = None
            previous_step: Optional[str] = None
            previous_is_date = False
            for step in definition.steps:
                if not step.timestamp_field:
                    continue
                # A date-only timestamp cannot order two steps on the same day,
                # e.g. an order and its invoice an hour later.
                is_date = _field_type(
                    definition.schemas[step.table].get(step.timestamp_field)
                ) == "date"
                times = step_times[step.name]
                if instance_id not in times:
                    continue
                span = times[instance_id]
                if span is None:
                    errors.append(
                        f"scenario '{instance_id}' has invalid timestamps in "
                        f"step '{step.name}'"
                    )
                    continue
                current_min, current_max = span
                same_day_allowed = is_date or previous_is_date
                if previous_max is not None and (
                    current_min < previous_max
                    if same_day_allowed
                    else current_min <= previous_max
                ):
                    errors.append(
                        f"scenario '{instance_id}' step '{step.name}' does not occur "
                        f"after '{previous_step}'"
                    )
                previous_max = current_max
                previous_step = step.name
                previous_is_date = is_date

        if errors:
            details = "; ".join(errors[:10])
            if len(errors) > 10:
                details += f"; and {len(errors) - 10} more"
            raise ValueError(f"Scenario integrity validation failed: {details}.")



def _code_context_frame(contexts: Sequence[Mapping[str, Any]], fill_fields: Sequence[str]) -> pd.DataFrame:
    """One row per context, with the fields model-written code may read.

    The row's own known values keep their names; ``scenario_path`` is the
    row's path; fields of linked records are ``<table>.<field>`` (the latest
    record of each table). When instances have several rows of the table,
    ``record_number`` counts them from 1 and ``record_count`` is how many there are.
    """
    fill = set(fill_fields)
    rows = []
    totals = Counter(item.get("scenarioInstanceId") for item in contexts if item.get("scenarioInstanceId") is not None)
    several = any(count > 1 for count in totals.values())
    position: Counter = Counter()
    for item in contexts:
        row: Dict[str, Any] = {}
        instance = item.get("scenarioInstanceId")
        if several and instance is not None:
            position[instance] += 1
            row.update({
                name: value for name, value in
                (("record_number", position[instance]), ("record_count", totals[instance])) if name not in fill
            })
        if item.get("scenarioPath") is not None:
            row["scenario_path"] = item["scenarioPath"]
        for field, value in (item.get("currentRow") or {}).items():
            if field not in fill:
                row[field] = value
        for linked_table, records in (item.get("knownRecords") or {}).items():
            if linked_table == item.get("currentTable") or not records:
                continue
            for field, value in records[-1].items():
                row[f"{linked_table}.{field}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def _as_list(value: Any) -> List[Any]:
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _is_unique(spec: Any) -> bool:
    return bool(field_constraints(spec).get("unique"))


def _spread_choices(options: List[Any], count: int, seed: str) -> List[Any]:
    """``count`` picks from ``options``, as even as the count allows, in a seeded order."""
    picks = [options[index % len(options)] for index in range(count)]
    random.Random(seed).shuffle(picks)
    return picks


def _distinct(values: Sequence[Any], spec: Any) -> List[Any]:
    """``values`` with repeats changed: text gets a number (before the @ in an address), and
    whole numbers move to the next free one. Other repeats stay, and the checks report them."""
    constraints = field_constraints(spec)
    longest = longest_allowed(constraints)
    taken = {value for value in values if not _is_missing(value)}
    seen: Set[Any] = set()
    result: List[Any] = []
    following = 0
    for position, value in enumerate(values):
        if _is_missing(value) or value not in seen:
            seen.add(value)
            result.append(value)
            continue
        if isinstance(value, str):
            name, at, domain = value.partition("@")
            number = position + 1
            while True:
                tail = f"-{number}{at}{domain}"
                fresh = (name[: max(0, longest - len(tail))] if longest else name) + tail
                if fresh not in taken:
                    break
                number += len(values)
        elif isinstance(value, int) and not isinstance(value, bool):
            following = max(following, value) + 1
            while following in taken:
                following += 1
            fresh = following
        else:
            result.append(value)
            continue
        taken.add(fresh)
        result.append(fresh)
    return result


def _ready_made_fields(schema: Mapping[str, Any]) -> Dict[str, str]:
    """field -> ready-made generator, for the fields that name one."""
    return {
        name: str(value["generator"])
        for name, value in _schema_fields(schema).items()
        if isinstance(value, Mapping) and value.get("generator")
    }


def _rows_to_reuse(frame: pd.DataFrame, seed: str) -> Tuple[List[int], List[int]]:
    """Which rows the model writes text for, and for every row the one whose text it gets.

    Rows are grouped by path, then by the coded values (a few distinct strings) they hold, and
    each group gets its share of the rows, so a denied claim never gets a paid claim's note.
    """
    groups = pd.Series(0, index=frame.index)
    for column in frame.columns:
        values = frame[column]
        if column != "scenario_path":
            present = values.dropna()
            if present.empty or not all(isinstance(v, str) for v in present.head(50)):
                continue
            if not 2 <= present.astype(str).nunique() <= 12:
                continue
        finer = pd.Series(pd.factorize(groups.astype(str) + "|" + values.astype(str))[0], index=frame.index)
        if finer.nunique() <= _REUSE_GROUPS:
            groups = finer
    rng = random.Random(f"{seed}|reuse")
    share = max(1, _MODEL_ROWS_PER_CODE_TABLE // groups.nunique())
    chosen: List[int] = []
    donors = [0] * len(frame)
    for members in groups.groupby(groups).indices.values():
        rows = [int(position) for position in members]
        picked = sorted(rng.sample(rows, min(share, len(rows))))
        kept = set(picked)
        chosen.extend(picked)
        for row in rows:
            donors[row] = row if row in kept else rng.choice(picked)
    return sorted(chosen), donors


def _reuse_rows(
    written: pd.DataFrame,
    written_contexts: Sequence[Mapping[str, Any]],
    contexts: Sequence[Mapping[str, Any]],
    donors: Sequence[int],
    schema: Mapping[str, Any],
) -> pd.DataFrame:
    """The model's text for ``written_contexts`` spread over all ``contexts``."""
    keys = [str(item["rowKey"]) for item in contexts]
    by_key = written.set_index(_ROW_KEY_FIELD)
    spread = by_key.loc[[keys[donor] for donor in donors]].reset_index(drop=True)
    for field, spec in _schema_fields(schema).items():
        if _is_unique(spec):
            spread[field] = _distinct(spread[field].tolist(), spec)
    spread.insert(0, _ROW_KEY_FIELD, keys)
    return spread


def _code_values_usable(values: pd.Series, spec: Any) -> bool:
    """Whether code's values for a field can be kept: some values, allowed enum values, no
    blanks in a required field."""
    present = [value for value in values.tolist() if not _is_missing(value)]
    if not present:
        return False
    constraints = field_constraints(spec)
    enum = constraints.get("enum") or (spec.get("enum") if isinstance(spec, Mapping) else None)
    if enum and any(value not in enum for value in present):
        return False
    required = constraints.get("nullable") is False or constraints.get("not_null") or (
        isinstance(spec, Mapping) and spec.get("required") is True
    )
    return not (required and len(present) < len(values))
