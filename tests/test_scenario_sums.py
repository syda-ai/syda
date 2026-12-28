"""Totals equal the sum of the rows below them (``sum_matches`` checks)."""

import itertools

import pandas as pd
import pytest

from syda.scenarios import ScenarioCheck, ScenarioDefinition, ScenarioEngine, ScenarioPath, ScenarioStep, ScenarioValidationError
from syda.scenarios._sums import _share


class Amounts:
    """A generator whose amounts never agree between tables, like a model's."""

    def __init__(self, **fixed):
        self.fixed = fixed
        self.number = itertools.count(1)
        self.prompts = {}

    def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
        (table, schema), = schemas.items()
        self.prompts[table] = prompts[table]
        rows = sample_sizes[table]
        data = {}
        for field, spec in schema.items():
            if field.startswith("__"):
                continue
            enum = spec.get("constraints", {}).get("enum") if isinstance(spec, dict) else None
            kind = spec if isinstance(spec, str) else spec.get("type")
            if field == "syda_scenario_row_key":
                data[field] = enum
            elif f"{table}.{field}" in self.fixed:
                made = self.fixed[f"{table}.{field}"]
                data[field] = [made(i) if callable(made) else made for i in range(rows)]
            elif kind == "integer":
                data[field] = [next(self.number) % 5 + 1 for _ in range(rows)]
            elif kind == "float":
                data[field] = [round((next(self.number) * 37.31) % 400 + 10.1, 2) for _ in range(rows)]
            else:
                data[field] = ["x"] * rows
        return {table: pd.DataFrame(data)}


def claims(checks=(), claim=None, line=None, **extra):
    schemas = {
        "Claim": {
            "claim_id": {"type": "integer", "constraints": {"primary_key": True}},
            "total_billed": "float", "total_allowed": "float", **(claim or {}),
        },
        "ClaimLine": {
            "line_id": {"type": "integer", "constraints": {"primary_key": True}},
            "claim_id": "foreign_key", "billed": "float", "allowed": "float", **(line or {}),
            "__foreign_keys__": {"claim_id": "Claim.claim_id"},
        },
    }
    return ScenarioDefinition(**{
        "name": "Claims", "schemas": schemas,
        "steps": [
            ScenarioStep(name="Claim", table="Claim"),
            ScenarioStep(name="ClaimLine", table="ClaimLine", recordsPerInstance=1, maxRecordsPerInstance=4),
        ],
        "checks": [ScenarioCheck(name="billed_adds_up", kind="sum_matches", total="Claim.total_billed", parts="ClaimLine.billed"), *checks],
        **extra,
    })


def sums(tables, parts="billed", total="total_billed"):
    claim = tables["Claim"].set_index("claim_id")[total].astype(float)
    line = tables["ClaimLine"].groupby("claim_id")[parts].apply(lambda values: round(sum(map(float, values)), 2))
    return claim.loc[line.index].round(2).tolist(), line.tolist()


def test_totals_become_the_sum_of_their_rows():
    generator = Amounts()
    result = ScenarioEngine(generator).generate(claims(), 60)
    totals, lines = sums(result.tables)
    assert totals == lines and len(totals) == 60
    assert "ClaimLine.billed of one Claim add up to it" in generator.prompts["ClaimLine"]
    assert "Claim.total_billed is the sum of ClaimLine.billed" in generator.prompts["Claim"]


def test_several_totals_keep_the_order_their_rows_have():
    definition = claims([
        ScenarioCheck(name="allowed_adds_up", kind="sum_matches", total="Claim.total_allowed", parts="ClaimLine.allowed"),
        ScenarioCheck(name="allowed_below", kind="custom_rule", table="Claim", expression="total_allowed <= total_billed"),
    ])
    result = ScenarioEngine(Amounts(**{"ClaimLine.billed": 100.1, "ClaimLine.allowed": 80.2})).generate(definition, 20)
    assert sums(result.tables)[0] == sums(result.tables)[1]
    assert sums(result.tables, "allowed", "total_allowed")[0] == sums(result.tables, "allowed", "total_allowed")[1]


def test_a_total_the_plan_sets_stays_and_its_rows_are_scaled():
    definition = claims(paths=[
        ScenarioPath(name="denied", steps=["Claim", "ClaimLine"], weight=0.5, overrides={"Claim": {"total_billed": 0}}),
        ScenarioPath(name="fixed", steps=["Claim", "ClaimLine"], weight=0.5, overrides={"Claim": {"total_billed": 99.99}}),
    ])
    result = ScenarioEngine(Amounts()).generate(definition, 20)
    totals, lines = sums(result.tables)
    assert totals == lines and set(totals) == {0.0, 99.99}


def test_numbers_calculated_from_a_total_follow_it():
    definition = claims([
        ScenarioCheck(name="balance", kind="custom_rule", table="Claim", expression="balance == total_billed + fee - paid"),
        ScenarioCheck(name="double", kind="semantic_invariant", table="Claim", condition="balance is not None",
                      assertion="abs(twice - Claim.balance * 2) < 0.01"),
        ScenarioCheck(name="line_math", kind="custom_rule", table="ClaimLine", expression="billed == quantity * price"),
    ], claim={"fee": "float", "paid": "float", "balance": "float", "twice": "float"}, line={"quantity": "integer", "price": "float"})
    result = ScenarioEngine(Amounts(**{
        "Claim.fee": 5.1, "Claim.paid": 1.2, "ClaimLine.quantity": 3, "ClaimLine.price": 33.35, "ClaimLine.billed": 100.05,
    })).generate(definition, 25)
    claim = result.tables["Claim"]
    assert sums(result.tables)[0] == sums(result.tables)[1]
    assert (claim["balance"].astype(float) - claim["total_billed"].astype(float)).round(2).eq(3.9).all()
    assert set(result.tables["ClaimLine"]["billed"]) == {100.05}


def test_rows_give_way_when_the_new_total_breaks_a_rule_or_limit():
    limited = {"total_billed": {"type": "float", "constraints": {"max": 50}}}
    result = ScenarioEngine(Amounts(**{"Claim.total_billed": 49.99, "ClaimLine.billed": 33.33})).generate(claims(claim=limited), 30)
    totals, lines = sums(result.tables)
    assert totals == lines and max(totals) <= 50
    assert {33.33, 49.99} <= set(totals)  # one-row claims took the row's amount; bigger ones kept the total

    rule = ScenarioCheck(name="cap", kind="custom_rule", table="Claim", expression="total_billed <= approved")
    result = ScenarioEngine(Amounts(**{"Claim.total_billed": 10.0, "Claim.approved": 20.0})).generate(claims([rule], claim={"approved": "float"}), 30)
    assert sums(result.tables)[0] == sums(result.tables)[1]


def test_totals_of_totals_follow_up_the_chain():
    link = lambda field, parent: {field: "foreign_key", "__foreign_keys__": {field: f"{parent}.{field}"}}  # noqa: E731
    key = {"type": "integer", "constraints": {"primary_key": True}}
    definition = ScenarioDefinition(
        name="Orders",
        schemas={
            "Orders": {"order_id": key, "amount": "float"},
            "Shipment": {"shipment_id": key, "amount": "float", **link("order_id", "Orders")},
            "Item": {"item_id": key, "amount": "float", **link("shipment_id", "Shipment")},
        },
        steps=[
            ScenarioStep(name="Orders", table="Orders"),
            ScenarioStep(name="Shipment", table="Shipment", recordsPerInstance=2),
            ScenarioStep(name="Item", table="Item", recordsPerInstance=5),
        ],
        checks=[
            ScenarioCheck(name="a", kind="sum_matches", total="Orders.amount", parts="Shipment.amount"),
            ScenarioCheck(name="b", kind="sum_matches", total="Shipment.amount", parts="Item.amount"),
        ],
    )
    tables = ScenarioEngine(Amounts()).generate(definition, 15).tables
    assert round(float(tables["Orders"]["amount"].sum()), 2) == round(float(tables["Item"]["amount"].sum()), 2)


def test_a_claim_without_lines_totals_zero():
    definition = claims(paths=[
        ScenarioPath(name="full", steps=["Claim", "ClaimLine"], weight=0.5),
        ScenarioPath(name="bare", steps=["Claim"], weight=0.5),
    ])
    result = ScenarioEngine(Amounts(**{"Claim.total_billed": 7.5})).generate(definition, 10)
    claim = result.tables["Claim"]
    bare = claim[claim[definition.path_field] == "bare"]
    # In the database its lines table is there and empty, so its total is 0, like SQL's coalesce(sum(...), 0).
    assert len(bare) == 5 and set(bare["total_billed"]) == {0.0}


def test_a_wrong_total_is_reported():
    definition = claims()
    tables = ScenarioEngine(Amounts()).generate(definition, 3).tables
    tables["Claim"].loc[1, "total_billed"] = 1.0
    tables["Claim"].loc[2, "total_billed"] = None
    (result,) = ScenarioEngine.evaluate_checks(definition, tables, only={"billed_adds_up"})
    assert result["violations"] == 2
    assert "Claim.total_billed is 1.0, but its ClaimLine rows' billed adds up to" in result["details"][0]["error"]
    tables["Claim"] = tables["Claim"].drop(columns="total_billed")
    (result,) = ScenarioEngine.evaluate_checks(definition, tables, only={"billed_adds_up"})
    assert "missing" in result["details"][0]["error"]


def test_a_sum_nothing_can_satisfy_fails_the_run():
    definition = claims(paths=[ScenarioPath(
        name="only", steps=["Claim", "ClaimLine"], weight=1,
        overrides={"Claim": {"total_billed": 10}, "ClaimLine": {"billed": 7}},
    )])
    with pytest.raises(ScenarioValidationError):
        ScenarioEngine(Amounts()).generate(definition, 3)


@pytest.mark.parametrize("total,parts,message", [
    ("Claim.nope", "ClaimLine.billed", "unknown field"),
    ("Claim.total_billed", "ClaimLine.note", "expected a number"),
    ("ClaimLine.billed", "Claim.total_billed", "no link"),
    ("Claim.total_billed", "Claim.total_allowed", "different tables"),
])
def test_sums_that_do_not_fit_the_tables_are_refused(total, parts, message):
    with pytest.raises(ValueError, match=message):
        claims([ScenarioCheck(name="bad", kind="sum_matches", total=total, parts=parts)], line={"note": "text"})


def test_shares_add_up_exactly():
    assert sum(_share(10, [1, 1, 1], "integer")) == 10
    assert round(sum(_share(100.0, [1, 1, 1], "float")), 2) == 100.0
    assert _share(9.0, [0, 0], "float") == [4.5, 4.5]
    assert _share(0, [3, 4], "float") == [0.0, 0.0]


def test_amount_rules_ignore_float_error():
    definition = claims([ScenarioCheck(name="m", kind="custom_rule", table="Claim", expression="total_billed == total_allowed + 0.2")])
    tables = {"Claim": pd.DataFrame({"total_billed": [0.3, 0.31], "total_allowed": [0.1, 0.1], "claim_id": [1, 2]}),
              "ClaimLine": pd.DataFrame(columns=["line_id", "claim_id", "billed", "allowed"])}
    (result,) = ScenarioEngine.evaluate_checks(definition, tables, only={"m"})
    assert result["violations"] == 1
