"""Shared catalog tables: made once, picked from by every scenario instance."""

import pandas as pd
import pytest
from pydantic import ValidationError

from syda.scenarios import (
    ScenarioCatalog,
    ScenarioCheck,
    ScenarioDefinition,
    ScenarioEngine,
    ScenarioStep,
)


class RecordingGenerator:
    """Fills every requested field, copying row keys; remembers each call."""

    def __init__(self):
        self.calls = []

    def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
        generated = {}
        for table, schema in schemas.items():
            self.calls.append({"table": table, "rows": sample_sizes[table], "prompt": prompts[table]})
            rows = []
            for index in range(sample_sizes[table]):
                row = {}
                for field, definition in schema.items():
                    if field.startswith("__"):
                        continue
                    constraints = definition.get("constraints", {}) if isinstance(definition, dict) else {}
                    if field == "syda_scenario_row_key":
                        row[field] = constraints["enum"][index]
                    else:
                        row[field] = f"{table}-{field}-{len(self.calls)}-{index + 1}"
                rows.append(row)
            generated[table] = pd.DataFrame(rows)
        return generated


def _shop(products=20, categories=None, item_range=(3, 3)):
    schemas = {
        "customers": {"customer_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"},
        "products": {
            "product_id": {"type": "integer", "constraints": {"primary_key": True}},
            "name": "text",
            "price": "float",
        },
        "order_items": {
            "item_id": {"type": "integer", "constraints": {"primary_key": True}},
            "customer_id": "foreign_key",
            "product_id": "foreign_key",
            "unit_price": "float",
            "__foreign_keys__": {"customer_id": "customers.customer_id", "product_id": "products.product_id"},
        },
    }
    catalogs = [ScenarioCatalog(table="products", rows=products)]
    if categories:
        schemas["categories"] = {"category_id": {"type": "integer", "constraints": {"primary_key": True}}, "label": "text"}
        schemas["products"]["category_id"] = "foreign_key"
        schemas["products"]["__foreign_keys__"] = {"category_id": "categories.category_id"}
        catalogs.insert(0, ScenarioCatalog(table="categories", rows=categories))
    low, high = item_range
    return ScenarioDefinition(
        name="Shop",
        schemas=schemas,
        steps=[
            ScenarioStep(name="customers", table="customers"),
            ScenarioStep(name="order_items", table="order_items", recordsPerInstance=low, maxRecordsPerInstance=high),
        ],
        catalogs=catalogs,
    )


def test_a_catalog_is_planned_once_and_every_instance_picks_from_it():
    definition = _shop(products=20)
    plan = ScenarioEngine().plan(definition, 50)

    products = plan.tables["products"]
    items = plan.tables["order_items"]
    assert len(products) == 20
    assert list(products.columns) == ["product_id", "name", "price"]
    assert sorted(products["product_id"]) == list(range(1, 21))
    assert len(items) == 150
    assert set(items["product_id"]) <= set(products["product_id"])
    # 150 picks from 20 products use most of them, not one per customer.
    assert len(set(items["product_id"])) >= 15
    # One customer's three items are three different products.
    for _, group in items.groupby("scenario_instance_id"):
        assert group["product_id"].is_unique

    summary = ScenarioEngine.summarize(definition, 50)
    assert summary.table_row_counts == {"customers": 50, "order_items": 150, "products": 20}
    assert summary.enrichment_fields["products"] == ["name", "price"]


def test_the_catalog_does_not_grow_with_instances():
    assert len(ScenarioEngine().plan(_shop(products=7), 3).tables["products"]) == 7
    assert len(ScenarioEngine().plan(_shop(products=7), 300).tables["products"]) == 7


def test_generation_makes_the_catalog_first_and_shows_each_row_its_product():
    generator = RecordingGenerator()
    result = ScenarioEngine(generator).generate(_shop(products=4), 2, generation_kwargs={"batch_size": 50})

    assert [call["table"] for call in generator.calls] == ["products", "customers", "order_items"]
    assert generator.calls[0]["rows"] == 4
    assert "made once (4 rows in total)" in generator.calls[0]["prompt"]
    products = result.tables["products"]
    assert list(products.columns) == ["product_id", "name", "price"]
    assert products["name"].notna().all()
    # Each order item's context names the product it points at.
    item_prompt = generator.calls[2]["prompt"]
    assert '"products": [' in item_prompt
    assert products.loc[0, "name"] in item_prompt or products.loc[1, "name"] in item_prompt
    assert set(result.tables["order_items"]["product_id"]) <= set(products["product_id"])


def test_a_catalog_split_over_batches_is_told_what_it_already_made():
    generator = RecordingGenerator()
    ScenarioEngine(generator).generate(_shop(products=5), 1, generation_kwargs={"batch_size": 2})
    product_calls = [call for call in generator.calls if call["table"] == "products"]
    assert [call["rows"] for call in product_calls] == [2, 2, 1]
    assert "don't repeat them" not in product_calls[0]["prompt"]
    assert "products-name-1-1" in product_calls[1]["prompt"]


def test_a_catalog_can_link_to_an_earlier_catalog():
    plan = ScenarioEngine().plan(_shop(products=12, categories=3), 5)
    assert len(plan.tables["categories"]) == 3
    assert set(plan.tables["products"]["category_id"]) <= {1, 2, 3}

    generator = RecordingGenerator()
    result = ScenarioEngine(generator).generate(_shop(products=6, categories=2), 2)
    assert [call["table"] for call in generator.calls][:2] == ["categories", "products"]
    assert '"categories": [' in generator.calls[1]["prompt"]
    assert len(result.tables["categories"]) == 2


@pytest.mark.parametrize(
    ("catalogs", "message"),
    [
        ([ScenarioCatalog(table="customers", rows=5)], "both a workflow step and a shared table"),
        ([ScenarioCatalog(table="nope", rows=5)], "isn't in the schemas"),
        ([ScenarioCatalog(table="products", rows=5), ScenarioCatalog(table="products", rows=5)], "listed twice"),
    ],
)
def test_bad_catalogs_are_rejected(catalogs, message):
    definition = _shop()
    with pytest.raises(ValidationError, match=message):
        ScenarioDefinition.model_validate({**definition.model_dump(by_alias=True), "catalogs": [c.model_dump() for c in catalogs]})


def test_a_catalog_cannot_link_to_a_workflow_table():
    definition = _shop()
    data = definition.model_dump(by_alias=True)
    data["schemas"]["products"]["customer_id"] = "foreign_key"
    data["schemas"]["products"]["__foreign_keys__"] = {"customer_id": "customers.customer_id"}
    with pytest.raises(ValidationError, match="can only link to shared tables listed before it"):
        ScenarioDefinition.model_validate(data)


def test_rows_must_be_at_least_one():
    with pytest.raises(ValidationError):
        ScenarioCatalog(table="products", rows=0)


def test_a_rule_can_read_the_catalog_row_an_item_points_at():
    definition = ScenarioDefinition.model_validate({
        **_shop().model_dump(by_alias=True),
        "checks": [{
            "name": "item_price_matches_product",
            "kind": "semantic_invariant",
            "table": "order_items",
            "expression": "unit_price == products.price",
        }],
    })
    tables = {
        "customers": pd.DataFrame({"customer_id": [1], "name": ["a"], "scenario_instance_id": ["s-1"], "scenario_path": ["default"]}),
        "products": pd.DataFrame({"product_id": [1, 2], "name": ["pen", "ink"], "price": [2.5, 9.0]}),
        "order_items": pd.DataFrame({
            "item_id": [1, 2, 3],
            "customer_id": [1, 1, 1],
            "product_id": [1, 2, 2],
            "unit_price": [2.5, 9.0, 1.0],
            "scenario_instance_id": ["s-1"] * 3,
            "scenario_path": ["default"] * 3,
        }),
    }
    results = ScenarioEngine.evaluate_checks(definition, tables)
    rule = next(result for result in results if result["name"] == "item_price_matches_product")
    assert rule["violations"] == 1
