"""Roll-ups across industries: sums, counts, lowest, highest and averages of linked rows, rows picked by a
condition, signed sums and limits (``sum_matches`` with ``aggregate``, ``where`` and ``compare``).

Each domain is generated end to end by the scenario engine with a generator whose numbers never agree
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


DOMAINS = {
    "health insurance claims": dict(
        parent="Claim", child="ClaimLine", link="claim_id",
        parent_fields={"total_billed": MONEY, "total_paid": MONEY, "line_count": "integer", "denied_lines": "integer"},
        child_fields={"billed": MONEY, "allowed": MONEY, "status": {"type": "text", "constraints": {"enum": ["paid", "denied", "pending"]}}},
        checks=[
            {"total": "Claim.total_billed", "parts": "ClaimLine.billed"},
            {"total": "Claim.total_paid", "parts": "ClaimLine.allowed", "where": "ClaimLine.status != 'denied'", "compare": "<="},
            {"total": "Claim.line_count", "parts": "ClaimLine", "aggregate": "count"},
            {"total": "Claim.denied_lines", "parts": "ClaimLine", "aggregate": "count", "where": "status == 'denied'"},
        ],
    ),
    "pharmacy prescriptions": dict(
        parent="Prescription", child="Fill", link="prescription_id",
        parent_fields={"fills_used": "integer", "longest_supply_days": "integer", "patient_paid": MONEY},
        child_fields={"days_supply": "integer", "copay": MONEY, "reversed": "boolean"},
        checks=[
            {"total": "Prescription.fills_used", "parts": "Fill", "aggregate": "count", "where": "not reversed"},
            {"total": "Prescription.longest_supply_days", "parts": "Fill.days_supply", "aggregate": "max"},
            {"total": "Prescription.patient_paid", "parts": "Fill.copay", "where": "reversed == False"},
        ],
    ),
    "bank accounts": dict(
        parent="Account", child="Txn", link="account_id",
        parent_fields={"balance": MONEY, "opening_balance": MONEY, "largest_debit": MONEY},
        child_fields={"amount": MONEY, "kind": {"type": "text", "constraints": {"enum": ["credit", "debit"]}}},
        checks=[
            {"total": "Account.balance - Account.opening_balance", "parts": "Txn.amount if Txn.kind == 'credit' else -Txn.amount"},
            {"total": "Account.largest_debit", "parts": "Txn.amount", "aggregate": "max", "where": "kind == 'debit'"},
        ],
    ),
    "airline bookings": dict(
        parent="Booking", child="Segment", link="booking_id",
        parent_fields={"fare_total": MONEY, "segments": "integer", "longest_leg_miles": "integer"},
        child_fields={"fare": MONEY, "taxes": MONEY, "miles": "integer", "cabin": {"type": "text", "constraints": {"enum": ["economy", "business", "first"]}}},
        checks=[
            {"total": "Booking.fare_total", "parts": "Segment.fare + Segment.taxes"},
            {"total": "Booking.segments", "parts": "Segment", "aggregate": "count"},
            {"total": "Booking.longest_leg_miles", "parts": "Segment.miles", "aggregate": "max", "where": "cabin in ['business', 'first']"},
        ],
    ),
    "saas invoices": dict(
        parent="Invoice", child="UsageLine", link="invoice_id",
        parent_fields={"amount_due": MONEY, "credits": MONEY},
        child_fields={"units": "integer", "unit_price": MONEY, "line_type": {"type": "text", "constraints": {"enum": ["seat", "usage", "credit"]}}},
        checks=[
            {"total": "Invoice.amount_due", "parts": "UsageLine.units * UsageLine.unit_price", "where": "UsageLine.line_type != 'credit'"},
            {"total": "Invoice.credits", "parts": "UsageLine.unit_price", "where": "line_type == 'credit'"},
        ],
    ),
    "defense contracts": dict(
        parent="Contract", child="TaskOrder", link="contract_id",
        parent_fields={"ceiling_value": MONEY, "obligated": MONEY, "task_orders": "integer"},
        child_fields={"value": MONEY, "funded": MONEY},
        checks=[
            {"total": "Contract.ceiling_value", "parts": "TaskOrder.value", "compare": ">="},
            {"total": "Contract.obligated", "parts": "TaskOrder.funded"},
            {"total": "Contract.task_orders", "parts": "TaskOrder", "aggregate": "count"},
        ],
    ),
    "retail orders": dict(
        parent="Order", child="OrderItem", link="order_id",
        parent_fields={"total_amount": MONEY, "item_count": "integer", "cheapest_item": MONEY},
        child_fields={"quantity": "integer", "unit_price": MONEY, "discount": MONEY},
        checks=[
            {"total": "Order.total_amount", "parts": "OrderItem.quantity * OrderItem.unit_price - OrderItem.discount"},
            {"total": "Order.item_count", "parts": "OrderItem.quantity"},
            {"total": "Order.cheapest_item", "parts": "OrderItem.unit_price", "aggregate": "min"},
        ],
    ),
    "logistics shipments": dict(
        parent="Shipment", child="Package", link="shipment_id",
        parent_fields={"total_weight_kg": MONEY, "heaviest_kg": MONEY, "packages": "integer"},
        child_fields={"weight_kg": MONEY},
        checks=[
            {"total": "Shipment.total_weight_kg", "parts": "Package.weight_kg"},
            {"total": "Shipment.heaviest_kg", "parts": "Package.weight_kg", "aggregate": "max"},
            {"total": "Shipment.packages", "parts": "Package", "aggregate": "count"},
        ],
    ),
    "education grades": dict(
        parent="Student", child="Enrollment", link="student_id",
        parent_fields={"gpa": {"type": "float", "constraints": {"decimals": 6}}, "credits_earned": "integer"},
        child_fields={"grade_points": MONEY, "credits": "integer", "passed": "boolean"},
        checks=[
            {"total": "Student.gpa", "parts": "Enrollment.grade_points", "aggregate": "avg", "weight": "Enrollment.credits"},
            {"total": "Student.credits_earned", "parts": "Enrollment.credits", "where": "passed"},
        ],
    ),
    "utility bills": dict(
        parent="Bill", child="MeterRead", link="bill_id",
        parent_fields={"kwh_used": "integer", "charge": MONEY},
        child_fields={"kwh": "integer", "rate": MONEY, "estimated": "boolean"},
        checks=[
            {"total": "Bill.kwh_used", "parts": "MeterRead.kwh"},
            {"total": "Bill.charge", "parts": "MeterRead.kwh * MeterRead.rate / 100"},
        ],
    ),
}


@pytest.mark.parametrize("domain", list(DOMAINS))
def test_every_rollup_holds_after_generation(domain):
    spec = DOMAINS[domain]
    definition = scenario(domain, spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], spec["checks"])
    result = ScenarioEngine(Unruly()).generate(definition, 40)
    for check in definition.checks:
        assert oracle(definition, result.tables, check) == [], check.describe()
        rule = sum_rule(check, definition.schemas)
        assert broken_sums(rule, definition.schemas, result.tables, f"{spec['parent'].lower()}_id") == []
    assert result.tables[spec["child"]].groupby(spec["link"]).size().max() > 1  # more than one row per parent


def test_limits_keep_values_that_already_fit():
    spec = DOMAINS["defense contracts"]
    definition = scenario("defense", spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], spec["checks"][:1])
    tables = ScenarioEngine(Unruly()).generate(definition, 40).tables
    rows = tables["TaskOrder"].groupby("contract_id")["value"].apply(lambda v: round(sum(map(float, v)), 2))
    ceilings = tables["Contract"].set_index("contract_id")["ceiling_value"].astype(float).loc[rows.index]
    assert (ceilings >= rows - 0.005).all()
    assert (ceilings > rows + 0.005).any()  # ceilings above their orders weren't pulled down to them


def test_violations_say_what_the_rows_add_up_to():
    spec = DOMAINS["health insurance claims"]
    definition = scenario("claims", spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], spec["checks"])
    tables = {
        "Claim": pd.DataFrame({"claim_id": [1, 2, 3], "total_billed": [10.0, 5.0, 0.0], "total_paid": [99.0, 1.0, 0.0],
                               "line_count": [2, 1, 1], "denied_lines": [0, 0, 0]}),
        "ClaimLine": pd.DataFrame({"claimline_id": [1, 2, 3], "claim_id": [1, 1, 2], "billed": [4.0, 6.0, 5.0],
                                   "allowed": [3.0, 5.0, 4.0], "status": ["paid", "denied", "paid"]}),
    }
    found = {
        check.name: [item["error"] for item in broken_sums(sum_rule(check, definition.schemas), definition.schemas, tables, "claim_id")]
        for check in definition.checks
    }
    assert found["rollup_0"] == []
    assert found["rollup_1"] == ["Claim.total_paid is 99.0, more than allowed: its ClaimLine rows where ClaimLine.status != 'denied'' allowed adds up to 3.0."]
    assert found["rollup_2"] == ["Claim.line_count is 1, but it has 0 ClaimLine rows."]  # a claim without lines has 0
    assert found["rollup_3"] == ["Claim.denied_lines is 0, but it has 1 ClaimLine rows where status == 'denied'."]


@pytest.mark.parametrize(
    "check, message",
    [
        ({"parts": "ClaimLine.billed * 2", "aggregate": "count"}, "a count's parts is the table"),
        ({"parts": "ClaimLine.status", "aggregate": "max"}, "expected a number"),
        ({"parts": "ClaimLine.billed", "where": "Claim.total_paid > 0"}, "it can only read the ClaimLine rows' own fields"),
        ({"parts": "ClaimLine.billed", "where": "len(status) > 2"}, "where 'len\\(status\\) > 2' can only compare"),
        ({"parts": "ClaimLine.billed", "where": "status ="}, "isn't a condition"),
        ({"parts": "ClaimLine.billed", "where": "nosuch == 1"}, "unknown field 'ClaimLine.nosuch'"),
        ({"parts": "ClaimLine", "aggregate": "sum"}, "parts as Table.field"),
        ({"parts": "Nowhere", "aggregate": "count"}, "unknown table 'Nowhere'"),
    ],
)
def test_bad_rollups_are_refused_with_a_reason(check, message):
    spec = DOMAINS["health insurance claims"]
    definition = scenario("claims", spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], [])
    with pytest.raises(ValueError, match=message):
        sum_rule(ScenarioCheck(name="bad", kind="sum_matches", total="Claim.total_billed", **check), definition.schemas)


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

    ndc = {"type": "text", "constraints": {"primary_key": True, "max_length": 11}}
    keys = [_planned_identity(ndc, "uat-pharmacy-healthcare-drugs", "drugs", "ndc", index) for index in range(1200)]
    assert max(map(len, keys)) <= 11 and len(set(keys)) == 1200 and keys[0] == "drug-000001"
    assert _planned_identity({"type": "text", "max_length": 5}, "s", "vendors", "cage_code", 41) == "00042"
    assert _planned_identity({"type": "text"}, "s", "drugs", "ndc", 0) == "s-drugs-ndc-000001"


def test_a_range_written_rule_is_recalculated_like_an_equation():
    spec = DOMAINS["retail orders"]
    band = ScenarioCheck(
        name="order_total", kind="semantic_invariant", table="Order", condition="subtotal is not None",
        assertion="order_total >= subtotal - discount + tax - 0.01 and order_total <= subtotal - discount + tax + 0.01",
    )
    fields = {**spec["parent_fields"], "subtotal": MONEY, "discount": MONEY, "tax": MONEY, "order_total": MONEY}
    checks = [{"total": "Order.subtotal", "parts": "OrderItem.quantity * OrderItem.unit_price"}]
    definition = scenario("retail", spec["parent"], spec["child"], spec["link"], fields, spec["child_fields"], checks, [band])
    order = ScenarioEngine(Unruly()).generate(definition, 30).tables["Order"]
    gap = order["order_total"].astype(float) - (order["subtotal"].astype(float) - order["discount"].astype(float) + order["tax"].astype(float))
    assert gap.abs().max() < 0.006


def test_a_formula_total_sets_its_first_field_and_is_reported_in_its_own_words():
    spec = DOMAINS["bank accounts"]
    definition = scenario("bank", spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], spec["checks"][:1])
    rule = sum_rule(definition.checks[0], definition.schemas)
    assert (rule.total, rule.total_fields) == ("balance", ("balance", "opening_balance"))
    tables = {
        "Account": pd.DataFrame({"account_id": [1, 2], "balance": [150.0, 10.0], "opening_balance": [100.0, 5.0], "largest_debit": [0.0, 0.0]}),
        "Txn": pd.DataFrame({"txn_id": [1, 2, 3], "account_id": [1, 1, 2], "amount": [70.0, 20.0, 9.0], "kind": ["credit", "debit", "debit"]}),
    }
    assert [item["error"] for item in broken_sums(rule, definition.schemas, tables, "account_id")] == [
        "Account.balance - Account.opening_balance is 5.0, but its Txn rows' Txn.amount if Txn.kind == 'credit' else -Txn.amount adds up to -9.0."
    ]
    with pytest.raises(ValueError, match="must read the fields of one table"):
        sum_rule(ScenarioCheck(name="x", kind="sum_matches", total="Account.balance - Txn.amount", parts="Txn.amount"), definition.schemas)
    with pytest.raises(ValueError, match="weight only applies to an average"):
        sum_rule(ScenarioCheck(name="x", kind="sum_matches", total="Account.balance", parts="Txn.amount", weight="Txn.amount"), definition.schemas)


def test_a_limit_follows_the_total_it_is_measured_against():
    spec = DOMAINS["health insurance claims"]
    cap = ScenarioCheck(name="paid_within_allowed", kind="semantic_invariant", table="Claim",
                        condition="total_paid is not None", assertion="total_paid <= total_allowed")
    fields = {**spec["parent_fields"], "total_allowed": MONEY}
    checks = [{"total": "Claim.total_allowed", "parts": "ClaimLine.allowed", "where": "status != 'denied'"}]
    definition = scenario("claims", spec["parent"], spec["child"], spec["link"], fields, spec["child_fields"], checks, [cap])
    claim = ScenarioEngine(Unruly()).generate(definition, 40).tables["Claim"]
    paid, allowed = claim["total_paid"].astype(float), claim["total_allowed"].astype(float)
    assert (paid <= allowed + 0.005).all()
    assert (paid < allowed - 0.005).any()  # paid amounts already within stay as generated


def test_each_parent_row_gets_its_own_rows():
    key = {"type": "integer", "constraints": {"primary_key": True}}
    definition = ScenarioDefinition(
        name="Members",
        schemas={
            "Member": {"member_id": key},
            "Claim": {"claim_id": key, "member_id": "foreign_key", "__foreign_keys__": {"member_id": "Member.member_id"}},
            "Line": {"line_id": key, "claim_id": "foreign_key", "amount": MONEY, "__foreign_keys__": {"claim_id": "Claim.claim_id"}},
        },
        steps=[
            ScenarioStep(name="Member", table="Member"),
            ScenarioStep(name="Claim", table="Claim", recordsPerInstance=1, maxRecordsPerInstance=4),
            ScenarioStep(name="Line", table="Line", recordsPerInstance=1, maxRecordsPerInstance=6),
        ],
    )
    tables = ScenarioEngine(Unruly()).generate(definition, 30).tables
    per_claim = tables["Line"].groupby("claim_id").size().reindex(tables["Claim"]["claim_id"], fill_value=0)
    assert per_claim.min() >= 1 and per_claim.max() <= 6 and per_claim.max() > 1
    assert tables["Claim"].groupby("member_id").size().max() > 1  # members did have several claims


def test_empty_gives_the_total_when_there_are_no_rows():
    spec = DOMAINS["logistics shipments"]
    checks = [{"total": "Shipment.heaviest_kg", "parts": "Package.weight_kg", "aggregate": "max", "where": "weight_kg > 300", "empty": 0}]
    definition = scenario("ship", spec["parent"], spec["child"], spec["link"], spec["parent_fields"], spec["child_fields"], checks)
    assert definition.checks[0].describe().endswith("where weight_kg > 300 (0 when there are none)")
    tables = ScenarioEngine(Unruly()).generate(definition, 40).tables
    heavy = tables["Package"][tables["Package"]["weight_kg"].astype(float) > 300].groupby("shipment_id")["weight_kg"].max()
    shipment = tables["Shipment"].set_index("shipment_id")["heaviest_kg"].astype(float)
    assert (shipment.loc[heavy.index] == heavy.astype(float)).all()
    assert (shipment.drop(heavy.index) == 0).all() and len(shipment.drop(heavy.index)) > 0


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
