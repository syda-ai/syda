"""Values a scenario sets itself (step values and path overrides) must fit their columns,
like generated values do, and a list means "one of these" for each row."""

import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine, text

from syda import ScenarioDefinition, ScenarioEngine, ScenarioPath, ScenarioStep
from syda.db_schema_loader import DatabaseSchemaLoader, ValueTooLongError
from syda.schemas import longest_allowed, value_problem

STATUS = {"type": "string", "enum": ["pending", "paid", "shipped", "delivered", "cancelled"], "max_length": 20}
SCHEMAS = {
    "orders": {
        "order_id": {"type": "integer", "constraints": {"primary_key": True}},
        "status": STATUS,
        "code": {"type": "string", "constraints": {"max_length": 6}},
        "quantity": {"type": "integer", "min": 1, "max": 10},
    }
}


def scenario(fulfilled_status, step_values=None):
    return ScenarioDefinition(
        name="Orders",
        schemas=SCHEMAS,
        steps=[ScenarioStep(name="orders", table="orders", values=step_values or {})],
        paths=[
            ScenarioPath(name="fulfilled", steps=["orders"], weight=0.8,
                         overrides={"orders": {"status": fulfilled_status}}),
            ScenarioPath(name="cancelled", steps=["orders"], weight=0.2,
                         overrides={"orders": {"status": "cancelled"}}),
        ],
    )


def message(error: ValidationError) -> str:
    return error.errors()[0]["msg"]


def test_a_list_gives_each_row_one_of_its_values_evenly_and_repeatably():
    definition = scenario(["paid", "shipped", "delivered"])
    first = ScenarioEngine().plan(definition, instance_count=100).tables["orders"]
    again = ScenarioEngine().plan(definition, instance_count=100).tables["orders"]

    fulfilled = first[first["scenario_path"] == "fulfilled"]["status"].value_counts().to_dict()
    assert set(fulfilled) == {"paid", "shipped", "delivered"}
    assert max(fulfilled.values()) - min(fulfilled.values()) <= 1
    assert set(first[first["scenario_path"] == "cancelled"]["status"]) == {"cancelled"}
    assert first["status"].tolist() == again["status"].tolist()
    assert all(isinstance(value, str) for value in first["status"])


def test_a_value_outside_the_allowed_values_is_refused_with_the_column_named():
    with pytest.raises(ValidationError) as caught:
        scenario("Paid")
    assert message(caught.value).startswith(
        "Value error, Scenario path 'fulfilled' sets 'orders.status' to a value that doesn't fit the column: "
        "'Paid' is not one of the allowed values: pending, paid")


def test_every_item_of_a_list_must_fit():
    with pytest.raises(ValidationError) as caught:
        scenario(["paid", "refunded"])
    assert "'refunded' is not one of the allowed values" in message(caught.value)


def test_an_empty_list_is_refused():
    with pytest.raises(ValidationError) as caught:
        scenario([])
    assert "to an empty list" in message(caught.value)


def test_step_values_are_checked_too():
    with pytest.raises(ValidationError) as caught:
        scenario("paid", step_values={"code": "ABCDEFGH"})
    assert "Scenario step 'orders' sets 'orders.code'" in message(caught.value)
    assert "is 8 characters; the column allows 6" in message(caught.value)
    with pytest.raises(ValidationError) as caught:
        scenario("paid", step_values={"quantity": 50})
    assert "50 is above the maximum 10" in message(caught.value)
    assert scenario("paid", step_values={"code": "ABC", "quantity": [1, 2]})


def test_value_problem_matches_the_generators_limits():
    assert value_problem("paid", STATUS) is None
    assert value_problem(None, STATUS) is None
    assert "not a single value" in value_problem(["paid"], STATUS)
    assert "not one of the allowed values" in value_problem("['paid', 'shipped']", STATUS)
    assert value_problem("x" * 7, {"type": "string", "constraints": {"length": 6}}) == "'xxxxxxx' is 7 characters; the column allows 6"
    assert value_problem("ab", {"type": "string", "min_length": 3}) == "'ab' is 2 characters; the column needs at least 3"
    assert value_problem("SKU-12", {"type": "string", "pattern": "^SKU-[0-9]+$"}) is None
    assert "doesn't match the pattern" in value_problem("12", {"type": "string", "pattern": "^SKU-[0-9]+$"})
    assert value_problem(0, {"type": "integer", "min": 1}) == "0 is below the minimum 1"
    assert value_problem(3, {"type": "integer", "enum": [1, 2, 3]}) is None
    assert longest_allowed({"max_length": "20"}) == 20
    assert longest_allowed({"length": 4}) == 4
    assert longest_allowed({}) is None


def test_writing_a_value_longer_than_its_column_names_the_column_and_writes_nothing(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'shop.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, status VARCHAR(20))"))
    frame = pd.DataFrame({"order_id": [1, 2, 3], "status": ["paid", "['paid', 'shipped', 'delivered']", "cancelled"]})

    with pytest.raises(ValueTooLongError) as caught:
        DatabaseSchemaLoader(engine).write_to_database({"orders": frame})
    error = caught.value
    assert (error.table, error.column, error.limit, error.count) == ("orders", "status", 20, 1)
    assert str(error) == ("Column orders.status allows 20 characters, but 1 generated value is longer, "
                          "such as \"['paid', 'shipped', 'delivered']\" (32 characters)")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM orders")).scalar() == 0

    fits = frame.assign(status=["paid", "shipped", "cancelled"])
    assert DatabaseSchemaLoader(engine).write_to_database({"orders": fits})["rows"] == 3
