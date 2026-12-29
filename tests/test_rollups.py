"""Roll-ups: sums, counts, lowest, highest and averages of linked rows, rows picked by a condition,
signed sums, weighted averages and limits (``sum_matches`` with ``aggregate``, ``where`` and ``compare``).

Each case is generated end to end by the scenario engine with a generator whose numbers never agree
between tables, like a model's, and then checked against a plain Python reading of the same rule.
"""

import itertools
import math

import pandas as pd
import pytest

from syda.scenarios import ScenarioCheck, ScenarioDefinition, ScenarioEngine, ScenarioStep
from syda.scenarios._sums import broken_sums, sum_rule

KEY = {"type": "integer", "constraints": {"primary_key": True}}
MONEY = {"type": "float", "constraints": {"decimals": 2}}


class Unruly:
    """Numbers that ignore the totals, enum values in turn, yes/no in turn."""

    def __init__(self):
        self.number = itertools.count(1)

    def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
        (table, schema), = schemas.items()
        rows = sample_sizes[table]
        data = {}
        for field, spec in schema.items():
            if field.startswith("__"):
                continue
            constraints = spec.get("constraints", {}) if isinstance(spec, dict) else {}
            kind = spec if isinstance(spec, str) else spec.get("type")
            enum = constraints.get("enum")
            if field == "syda_scenario_row_key" or enum:
                data[field] = enum if field == "syda_scenario_row_key" else [enum[(next(self.number) * 7) % len(enum)] for _ in range(rows)]
            elif kind == "integer":
                data[field] = [next(self.number) % 9 + 1 for _ in range(rows)]
            elif kind == "float":
                data[field] = [round((next(self.number) * 37.31) % 400 + 10.1, 2) for _ in range(rows)]
            elif kind == "boolean":
                data[field] = [next(self.number) % 3 == 0 for _ in range(rows)]
            else:
                data[field] = ["x"] * rows
        return {table: pd.DataFrame(data)}


def scenario(name, parent, child, link, parent_fields, child_fields, checks, other_checks=()):
    """A parent table and the rows linked to it, 1 to 5 rows each."""
    return ScenarioDefinition(
        name=name,
        schemas={
            parent: {f"{parent.lower()}_id": KEY, **parent_fields},
            child: {
                f"{child.lower()}_id": KEY, link: "foreign_key", **child_fields,
                "__foreign_keys__": {link: f"{parent}.{parent.lower()}_id"},
            },
        },
        steps=[
            ScenarioStep(name=parent, table=parent),
            ScenarioStep(name=child, table=child, recordsPerInstance=1, maxRecordsPerInstance=5),
        ],
        checks=[*(ScenarioCheck(name=f"rollup_{index}", kind="sum_matches", **check) for index, check in enumerate(checks)), *other_checks],
    )


def oracle(definition, tables, check):
    """The rule read independently: Python over each row, then the aggregate per parent."""
    parent_table = check.total.split(".")[0]
    rows_table = check.parts.split(".")[0]
    parents, rows = tables[parent_table], tables[rows_table]
    link = next(iter(definition.schemas[rows_table]["__foreign_keys__"]))
    key = f"{parent_table.lower()}_id"

    def value(text, row):
        names = {name: (None if pd.isna(v) else v) for name, v in row.items()}
        return eval(text.replace(f"{rows_table}.", ""), {"__builtins__": {}}, names)  # test data only

    picked, weights = {}, {}
    for _, row in rows.iterrows():
        if check.where and not value(check.where, row):
            continue
        part = 1 if check.aggregate == "count" else float(value(check.parts, row) or 0)
        picked.setdefault(row[link], []).append(part)
        weights.setdefault(row[link], []).append(float(value(check.weight, row)) if check.weight else 1.0)
    wrong = []
    for _, parent in parents.iterrows():
        has_rows = (rows[link] == parent[key]).any()
        parts = picked.get(parent[key], [])
        aggregate = check.aggregate or "sum"
        if aggregate in ("min", "max", "avg") and not parts:
            continue
        w = weights.get(parent[key], [])
        target = {
            "sum": sum, "count": len, "min": min, "max": max,
            "avg": lambda p: sum(a * b for a, b in zip(p, w)) / sum(w),
        }[aggregate](parts)
        names = {name: float(v) for name, v in parent.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        number = float(eval(check.total.replace(f"{parent_table}.", ""), {"__builtins__": {}}, names))
        compare = check.compare or "=="
        slack = 0.0051
        ok = (number <= target + slack) if compare == "<=" else (number >= target - slack) if compare == ">=" else math.isclose(number, target, abs_tol=slack)
        if not ok:
            wrong.append((parent[key], number, target))
    return wrong


KIND = {"type": "text", "constraints": {"enum": ["a", "b", "c"]}}

# One case per kind of roll-up, on plain tables: a Parent and its Item rows.
CASES = {
    "sum, conditional limit, counts": dict(
        parent_fields={"total": MONEY, "capped": MONEY, "items": "integer", "a_items": "integer"},
        child_fields={"amount": MONEY, "other": MONEY, "kind": KIND},
        checks=[
            {"total": "Parent.total", "parts": "Item.amount"},
            {"total": "Parent.capped", "parts": "Item.other", "where": "Item.kind != 'a'", "compare": "<="},
            {"total": "Parent.items", "parts": "Item", "aggregate": "count"},
            {"total": "Parent.a_items", "parts": "Item", "aggregate": "count", "where": "kind == 'a'"},
        ],
    ),
    "yes/no conditions, max": dict(
        parent_fields={"kept": "integer", "longest": "integer", "kept_amount": MONEY},
        child_fields={"days": "integer", "amount": MONEY, "dropped": "boolean"},
        checks=[
            {"total": "Parent.kept", "parts": "Item", "aggregate": "count", "where": "not dropped"},
            {"total": "Parent.longest", "parts": "Item.days", "aggregate": "max"},
            {"total": "Parent.kept_amount", "parts": "Item.amount", "where": "dropped == False"},
        ],
    ),
    "signed sum into a formula total, conditional max": dict(
        parent_fields={"closing": MONEY, "opening": MONEY, "largest_b": MONEY},
        child_fields={"amount": MONEY, "kind": {"type": "text", "constraints": {"enum": ["a", "b"]}}},
        checks=[
            {"total": "Parent.closing - Parent.opening", "parts": "Item.amount if Item.kind == 'a' else -Item.amount"},
            {"total": "Parent.largest_b", "parts": "Item.amount", "aggregate": "max", "where": "kind == 'b'"},
        ],
    ),
    "sum of two columns, list condition": dict(
        parent_fields={"total": MONEY, "items": "integer", "longest": "integer"},
        child_fields={"amount": MONEY, "extra": MONEY, "length": "integer", "kind": KIND},
        checks=[
            {"total": "Parent.total", "parts": "Item.amount + Item.extra"},
            {"total": "Parent.items", "parts": "Item", "aggregate": "count"},
            {"total": "Parent.longest", "parts": "Item.length", "aggregate": "max", "where": "kind in ['b', 'c']"},
        ],
    ),
    "product with a condition, complementary sum": dict(
        parent_fields={"due": MONEY, "credits": MONEY},
        child_fields={"units": "integer", "price": MONEY, "kind": KIND},
        checks=[
            {"total": "Parent.due", "parts": "Item.units * Item.price", "where": "Item.kind != 'c'"},
            {"total": "Parent.credits", "parts": "Item.price", "where": "kind == 'c'"},
        ],
    ),
    "at-least limit, sum, count": dict(
        parent_fields={"ceiling": MONEY, "funded": MONEY, "items": "integer"},
        child_fields={"amount": MONEY, "funded": MONEY},
        checks=[
            {"total": "Parent.ceiling", "parts": "Item.amount", "compare": ">="},
            {"total": "Parent.funded", "parts": "Item.funded"},
            {"total": "Parent.items", "parts": "Item", "aggregate": "count"},
        ],
    ),
    "three-term formula, integer sum, min": dict(
        parent_fields={"total": MONEY, "units": "integer", "cheapest": MONEY},
        child_fields={"quantity": "integer", "price": MONEY, "discount": MONEY},
        checks=[
            {"total": "Parent.total", "parts": "Item.quantity * Item.price - Item.discount"},
            {"total": "Parent.units", "parts": "Item.quantity"},
            {"total": "Parent.cheapest", "parts": "Item.price", "aggregate": "min"},
        ],
    ),
    "sum, max and count of one column": dict(
        parent_fields={"total": MONEY, "heaviest": MONEY, "items": "integer"},
        child_fields={"weight": MONEY},
        checks=[
            {"total": "Parent.total", "parts": "Item.weight"},
            {"total": "Parent.heaviest", "parts": "Item.weight", "aggregate": "max"},
            {"total": "Parent.items", "parts": "Item", "aggregate": "count"},
        ],
    ),
    "weighted average, bare yes/no condition": dict(
        parent_fields={"mean": {"type": "float", "constraints": {"decimals": 6}}, "earned": "integer"},
        child_fields={"score": MONEY, "size": "integer", "passed": "boolean"},
        checks=[
            {"total": "Parent.mean", "parts": "Item.score", "aggregate": "avg", "weight": "Item.size"},
            {"total": "Parent.earned", "parts": "Item.size", "where": "passed"},
        ],
    ),
    "division in a formula": dict(
        parent_fields={"used": "integer", "charge": MONEY},
        child_fields={"units": "integer", "rate": MONEY, "estimated": "boolean"},
        checks=[
            {"total": "Parent.used", "parts": "Item.units"},
            {"total": "Parent.charge", "parts": "Item.units * Item.rate / 100"},
        ],
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_every_rollup_holds_after_generation(case):
    spec = {"parent": "Parent", "child": "Item", "link": "parent_id", **CASES[case]}
    definition = scenario(case, spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], spec["checks"])
    result = ScenarioEngine(Unruly()).generate(definition, 40)
    for check in definition.checks:
        assert oracle(definition, result.tables, check) == [], check.describe()
        rule = sum_rule(check, definition.schemas)
        assert broken_sums(rule, definition.schemas, result.tables, f"{spec['parent'].lower()}_id") == []
    assert result.tables[spec["child"]].groupby(spec["link"]).size().max() > 1  # more than one row per parent


def generic(case, checks=None, extra_fields=None, other_checks=()):
    """A case's Parent and Item tables, with its checks or others."""
    spec = CASES[case]
    return scenario(case, "Parent", "Item", "parent_id", {**spec["parent_fields"], **(extra_fields or {})}, spec["child_fields"],
                    spec["checks"] if checks is None else checks, other_checks)


def test_limits_keep_values_that_already_fit():
    definition = generic("at-least limit, sum, count", CASES["at-least limit, sum, count"]["checks"][:1])
    tables = ScenarioEngine(Unruly()).generate(definition, 40).tables
    rows = tables["Item"].groupby("parent_id")["amount"].apply(lambda v: round(sum(map(float, v)), 2))
    ceilings = tables["Parent"].set_index("parent_id")["ceiling"].astype(float).loc[rows.index]
    assert (ceilings >= rows - 0.005).all()
    assert (ceilings > rows + 0.005).any()  # ceilings above their rows weren't pulled down to them


def test_violations_say_what_the_rows_add_up_to():
    definition = generic("sum, conditional limit, counts")
    tables = {
        "Parent": pd.DataFrame({"parent_id": [1, 2, 3], "total": [10.0, 5.0, 0.0], "capped": [99.0, 1.0, 0.0],
                                "items": [2, 1, 1], "a_items": [0, 0, 0]}),
        "Item": pd.DataFrame({"item_id": [1, 2, 3], "parent_id": [1, 1, 2], "amount": [4.0, 6.0, 5.0],
                              "other": [3.0, 5.0, 4.0], "kind": ["b", "a", "b"]}),
    }
    found = {
        check.name: [item["error"] for item in broken_sums(sum_rule(check, definition.schemas), definition.schemas, tables, "parent_id")]
        for check in definition.checks
    }
    assert found["rollup_0"] == []
    assert found["rollup_1"] == ["Parent.capped is 99.0, more than allowed: its Item rows where Item.kind != 'a'' other adds up to 3.0."]
    assert found["rollup_2"] == ["Parent.items is 1, but it has 0 Item rows."]  # a parent without rows has 0
    assert found["rollup_3"] == ["Parent.a_items is 0, but it has 1 Item rows where kind == 'a'."]


@pytest.mark.parametrize(
    "check, message",
    [
        ({"parts": "Item.amount * 2", "aggregate": "count"}, "a count's parts is the table"),
        ({"parts": "Item.kind", "aggregate": "max"}, "expected a number"),
        ({"parts": "Item.amount", "where": "Parent.capped > 0"}, "it can only read the Item rows' own fields"),
        ({"parts": "Item.amount", "where": "len(kind) > 2"}, "where 'len\\(kind\\) > 2' can only compare"),
        ({"parts": "Item.amount", "where": "kind ="}, "isn't a condition"),
        ({"parts": "Item.amount", "where": "nosuch == 1"}, "unknown field 'Item.nosuch'"),
        ({"parts": "Item", "aggregate": "sum"}, "parts as Table.field"),
        ({"parts": "Nowhere", "aggregate": "count"}, "unknown table 'Nowhere'"),
    ],
)
def test_bad_rollups_are_refused_with_a_reason(check, message):
    definition = generic("sum, conditional limit, counts", [])
    with pytest.raises(ValueError, match=message):
        sum_rule(ScenarioCheck(name="bad", kind="sum_matches", total="Parent.total", **check), definition.schemas)


def test_words_and_spellings():
    def make(**extra):
        return ScenarioCheck(name="r", kind="sum_matches", total="Order.item_count", **{"parts": "OrderItem", **extra})

    assert make(aggregate="count").describe() == "Order.item_count is the number of its OrderItem rows"
    assert make(aggregate="Average", parts="OrderItem.price").aggregate == "avg"
    assert make(aggregate="count", compare="at most", where="status != 'void'").describe() == (
        "Order.item_count is at most the number of its OrderItem rows where status != 'void'"
    )
    assert make(aggregate="max", parts="OrderItem.price").describe() == "Order.item_count is the highest of OrderItem.price over its OrderItem rows"
    assert make(aggregate="count").tables() == {"Order", "OrderItem"}
    with pytest.raises(ValueError, match="belong to sum_matches"):
        ScenarioCheck(name="r", kind="custom_rule", table="Order", expression="x > 0", aggregate="count")


def test_planned_text_keys_fit_short_key_columns():
    from syda.scenarios._utils import _planned_identity

    short = {"type": "text", "constraints": {"primary_key": True, "max_length": 11}}
    keys = [_planned_identity(short, "a-long-scenario-name", "codes", "code", index) for index in range(1200)]
    assert max(map(len, keys)) <= 11 and len(set(keys)) == 1200 and keys[0] == "code-000001"
    assert _planned_identity({"type": "text", "max_length": 5}, "s", "vendors", "short_code", 41) == "00042"
    assert _planned_identity({"type": "text"}, "s", "codes", "code", 0) == "s-codes-code-000001"


def test_a_range_written_rule_is_recalculated_like_an_equation():
    band = ScenarioCheck(
        name="final", kind="semantic_invariant", table="Parent", condition="subtotal is not None",
        assertion="final >= subtotal - reduction + fee - 0.01 and final <= subtotal - reduction + fee + 0.01",
    )
    fields = {"subtotal": MONEY, "reduction": MONEY, "fee": MONEY, "final": MONEY}
    checks = [{"total": "Parent.subtotal", "parts": "Item.quantity * Item.price"}]
    definition = generic("three-term formula, integer sum, min", checks, fields, [band])
    parent = ScenarioEngine(Unruly()).generate(definition, 30).tables["Parent"]
    gap = parent["final"].astype(float) - (parent["subtotal"].astype(float) - parent["reduction"].astype(float) + parent["fee"].astype(float))
    assert gap.abs().max() < 0.006


def test_a_formula_total_sets_its_first_field_and_is_reported_in_its_own_words():
    case = "signed sum into a formula total, conditional max"
    definition = generic(case, CASES[case]["checks"][:1])
    rule = sum_rule(definition.checks[0], definition.schemas)
    assert (rule.total, rule.total_fields) == ("closing", ("closing", "opening"))
    tables = {
        "Parent": pd.DataFrame({"parent_id": [1, 2], "closing": [150.0, 10.0], "opening": [100.0, 5.0], "largest_b": [0.0, 0.0]}),
        "Item": pd.DataFrame({"item_id": [1, 2, 3], "parent_id": [1, 1, 2], "amount": [70.0, 20.0, 9.0], "kind": ["a", "b", "b"]}),
    }
    assert [item["error"] for item in broken_sums(rule, definition.schemas, tables, "parent_id")] == [
        "Parent.closing - Parent.opening is 5.0, but its Item rows' Item.amount if Item.kind == 'a' else -Item.amount adds up to -9.0."
    ]
    with pytest.raises(ValueError, match="must read the fields of one table"):
        sum_rule(ScenarioCheck(name="x", kind="sum_matches", total="Parent.closing - Item.amount", parts="Item.amount"), definition.schemas)
    with pytest.raises(ValueError, match="weight only applies to an average"):
        sum_rule(ScenarioCheck(name="x", kind="sum_matches", total="Parent.closing", parts="Item.amount", weight="Item.amount"), definition.schemas)


def test_a_limit_follows_the_total_it_is_measured_against():
    cap = ScenarioCheck(name="used_within_limit", kind="semantic_invariant", table="Parent",
                        condition="used is not None", assertion="used <= limit")
    fields = {"used": MONEY, "limit": MONEY}
    checks = [{"total": "Parent.limit", "parts": "Item.other", "where": "kind != 'a'"}]
    definition = generic("sum, conditional limit, counts", checks, fields, [cap])
    parent = ScenarioEngine(Unruly()).generate(definition, 40).tables["Parent"]
    used, limit = parent["used"].astype(float), parent["limit"].astype(float)
    assert (used <= limit + 0.005).all()
    assert (used < limit - 0.005).any()  # values already within stay as generated


def test_each_parent_row_gets_its_own_rows():
    key = {"type": "integer", "constraints": {"primary_key": True}}
    definition = ScenarioDefinition(
        name="Owners",
        schemas={
            "Owner": {"owner_id": key},
            "Batch": {"batch_id": key, "owner_id": "foreign_key", "__foreign_keys__": {"owner_id": "Owner.owner_id"}},
            "Line": {"line_id": key, "batch_id": "foreign_key", "amount": MONEY, "__foreign_keys__": {"batch_id": "Batch.batch_id"}},
        },
        steps=[
            ScenarioStep(name="Owner", table="Owner"),
            ScenarioStep(name="Batch", table="Batch", recordsPerInstance=1, maxRecordsPerInstance=4),
            ScenarioStep(name="Line", table="Line", recordsPerInstance=1, maxRecordsPerInstance=6),
        ],
    )
    tables = ScenarioEngine(Unruly()).generate(definition, 30).tables
    per_batch = tables["Line"].groupby("batch_id").size().reindex(tables["Batch"]["batch_id"], fill_value=0)
    assert per_batch.min() >= 1 and per_batch.max() <= 6 and per_batch.max() > 1
    assert tables["Batch"].groupby("owner_id").size().max() > 1  # owners did have several batches


def test_empty_gives_the_total_when_there_are_no_rows():
    checks = [{"total": "Parent.heaviest", "parts": "Item.weight", "aggregate": "max", "where": "weight > 300", "empty": 0}]
    definition = generic("sum, max and count of one column", checks)
    assert definition.checks[0].describe().endswith("where weight > 300 (0 when there are none)")
    tables = ScenarioEngine(Unruly()).generate(definition, 40).tables
    heavy = tables["Item"][tables["Item"]["weight"].astype(float) > 300].groupby("parent_id")["weight"].max()
    parent = tables["Parent"].set_index("parent_id")["heaviest"].astype(float)
    assert (parent.loc[heavy.index] == heavy.astype(float)).all()
    assert (parent.drop(heavy.index) == 0).all() and len(parent.drop(heavy.index)) > 0


def test_a_shared_table_counts_the_rows_that_pick_it():
    definition = ScenarioDefinition.model_validate({
        "name": "Trials",
        "schemas": {
            "Site": {"site_id": KEY, "enrolled_count": "integer"},
            "Subject": {"subject_id": KEY, "site_id": "foreign_key",
                        "status": {"type": "text", "constraints": {"enum": ["screened", "enrolled", "withdrawn"]}},
                        "__foreign_keys__": {"site_id": "Site.site_id"}},
        },
        "catalogs": [{"table": "Site", "rows": 6}],
        "steps": [{"name": "Subject", "table": "Subject"}],
        "checks": [{"name": "enrolled", "kind": "sum_matches", "total": "Site.enrolled_count", "parts": "Subject",
                    "aggregate": "count", "where": "status == 'enrolled'"}],
    })
    tables = ScenarioEngine(Unruly()).generate(definition, 60).tables
    subjects = tables["Subject"]
    expected = subjects[subjects["status"] == "enrolled"].groupby("site_id").size()
    sites = tables["Site"].set_index("site_id")["enrolled_count"].astype(int)
    assert (sites == expected.reindex(sites.index, fill_value=0)).all() and sites.sum() > 0
