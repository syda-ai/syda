"""sum_matches parts written as a formula over the child row's own fields (count × price and similar)."""

import pandas as pd
import pytest

from syda.scenarios import ScenarioDefinition
from syda.scenarios._sums import SumKeeper, broken_sums, part_values, sum_rule
from syda.scenarios.models import ScenarioCheck

SCHEMAS = {
    "Invoice": {"invoice_id": {"type": "integer", "constraints": {"primary_key": True}}, "total_amount": {"type": "float", "constraints": {"decimals": 2}}},
    "TimesheetEntry": {
        "entry_id": {"type": "integer", "constraints": {"primary_key": True}},
        "invoice_id": "foreign_key",
        "hours": {"type": "integer"},
        "rate": {"type": "float", "constraints": {"decimals": 2}},
        "fee": {"type": "float"},
        "note": {"type": "text"},
        "__foreign_keys__": {"invoice_id": "Invoice.invoice_id"},
    },
    "Client": {"client_id": {"type": "integer"}, "discount": {"type": "float"}},
}


def check(parts):
    return ScenarioCheck(name="adds_up", kind="sum_matches", total="Invoice.total_amount", parts=parts)


def test_formula_rule_resolves_and_adds_up_per_parent():
    rule = sum_rule(check("TimesheetEntry.hours * TimesheetEntry.rate + TimesheetEntry.fee"), SCHEMAS)
    assert (rule.part_table, rule.link, rule.key) == ("TimesheetEntry", "invoice_id", "invoice_id")
    assert rule.part_fields == ("hours", "rate", "fee")
    rows = pd.DataFrame({"invoice_id": [1, 1, 2], "hours": [2, 3, 1], "rate": [50.0, 40.0, 99.5], "fee": [5.0, None, 0.0]})
    assert part_values(rule, rows).tolist() == [105.0, 120.0, 99.5]

    parents = pd.DataFrame({"invoice_id": [1, 2, 3], "total_amount": [225.0, 10.0, 7.0]})
    broken = broken_sums(rule, SCHEMAS, {"Invoice": parents, "TimesheetEntry": rows}, "invoice_id")
    assert [item["row"] for item in broken] == [2, 3]  # 3 has no rows, so its total must be 0


def test_single_field_parts_still_work():
    rule = sum_rule(check("TimesheetEntry.fee"), SCHEMAS)
    assert rule.formula is None and rule.part == "fee" and rule.part_fields == ("fee",)


@pytest.mark.parametrize(
    "parts, message",
    [
        ("TimesheetEntry.hours * Client.discount", "more than one table"),
        ("TimesheetEntry.hours * TimesheetEntry.note", "expected a number"),
        ("TimesheetEntry.hours * TimesheetEntry.missing", "unknown field"),
        ("abs(TimesheetEntry.hours)", "can only use"),
        ("TimesheetEntry.hours ** 2", "can only use"),
        ("hours * rate", "parts as Table.field"),
        ("TimesheetEntry.hours *", "isn't Table.field or a formula"),
        ("Invoice.total_amount * 2", "different tables"),
    ],
)
def test_bad_formulas_are_refused_with_a_reason(parts, message):
    with pytest.raises(ValueError, match=message):
        sum_rule(check(parts), SCHEMAS)


def test_keeper_sets_each_total_from_count_times_price():
    definition = ScenarioDefinition.model_validate({
        "name": "Consulting invoices", "description": "Invoices billed from timesheets",
        "steps": [{"name": "invoice", "table": "Invoice"}, {"name": "entries", "table": "TimesheetEntry"}],
        "schemas": {name: spec for name, spec in SCHEMAS.items() if name != "Client"},
        "checks": [check("TimesheetEntry.hours * TimesheetEntry.rate").model_dump(exclude_none=True)],
    })
    planned = {
        "Invoice": pd.DataFrame({"invoice_id": [1, 2], "total_amount": [None, None], "scenario_instance_id": ["a", "b"]}),
        "TimesheetEntry": pd.DataFrame({
            "entry_id": [1, 2, 3], "invoice_id": [1, 1, 2], "hours": [None] * 3, "rate": [None] * 3,
            "fee": [None] * 3, "note": [None] * 3, "scenario_instance_id": ["a", "a", "b"],
        }),
    }
    tables = {
        "Invoice": pd.DataFrame({"invoice_id": [1, 2], "total_amount": [318.25, 99.0], "scenario_instance_id": ["a", "b"]}),
        "TimesheetEntry": pd.DataFrame({
            "entry_id": [1, 2, 3], "invoice_id": [1, 1, 2], "hours": [2, 3, 4], "rate": [12.5, 10.0, 7.25],
            "fee": [0.0] * 3, "note": ["x"] * 3, "scenario_instance_id": ["a", "a", "b"],
        }),
    }
    SumKeeper(definition, planned).apply(tables, "TimesheetEntry", {"Invoice", "TimesheetEntry"})
    assert tables["Invoice"]["total_amount"].tolist() == [55.0, 29.0]
    assert tables["TimesheetEntry"]["rate"].tolist() == [12.5, 10.0, 7.25]  # the rows are left as generated
    rule = sum_rule(definition.checks[0], definition.schemas)
    assert broken_sums(rule, definition.schemas, tables, "invoice_id") == []
