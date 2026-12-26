"""Repeating child records: one to N orders per customer, one payment per order."""

from datetime import date

import pytest

from app.agents.scenario_agent import _auto_reconcile_scenario_candidate
from app.api.generation import _LocalTableGenerator, _evaluation_metrics, _scenario_definition
from app.models.scenario import ScenarioConfiguration
from syda.scenarios import ScenarioEngine


def _bookstore(**overrides):
    payload = {
        "title": "Bookstore",
        "description": "Customers place orders and pay for them.",
        "recordCount": 60,
        "secondaryMetric": {"label": "Tables", "value": "3"},
        "workflow": ["Customer", "Order", "Payment"],
        "rules": ["Orders follow sign-up", "Payments follow orders"],
        "rowsPerInstance": {"Order": {"min": 1, "max": 4}},
        "schemas": {
            "Customer": {
                "customer_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "created_at": "datetime",
            },
            "Order": {
                "order_id": {"type": "integer", "constraints": {"primary_key": True}},
                "customer_id": "foreign_key",
                "order_date": "datetime",
                "__foreign_keys__": {"customer_id": "Customer.customer_id"},
            },
            "Payment": {
                "payment_id": {"type": "integer", "constraints": {"primary_key": True}},
                "order_id": "foreign_key",
                "paid_at": "datetime",
                "__foreign_keys__": {"order_id": "Order.order_id"},
            },
        },
        **overrides,
    }
    return ScenarioConfiguration.model_validate(payload)


def test_row_range_gives_one_to_four_orders_and_one_payment_per_order():
    scenario = _bookstore()
    definition = _scenario_definition(scenario, scenario.schemas or {})
    steps = {step.name: step for step in definition.steps}
    assert (steps["Order"].records_per_instance, steps["Order"].max_records_per_instance) == (1, 4)
    assert steps["Payment"].repeat_with == "Order"

    result = ScenarioEngine(_LocalTableGenerator()).generate(
        definition, scenario.record_count, start_at=date(2026, 1, 1)
    )
    orders = result.tables["Order"]
    per_customer = orders.groupby("customer_id").size()
    assert len(per_customer) == 60
    assert per_customer.between(1, 4).all() and per_customer.max() > 1
    assert len(result.tables["Payment"]) == len(orders)

    metrics, _, _, _, coverage = _evaluation_metrics(
        result.tables, scenario.schemas or {}, scenario,
        return_details=True, return_path_coverage=True,
    )
    by_key = {metric.key: metric for metric in metrics}
    assert by_key["referential_integrity"].value == "100.0%"
    assert by_key["scenario_coverage"].status == "pass", coverage


def test_unknown_row_range_table_is_rejected():
    scenario = _bookstore(rowsPerInstance={"Invoice": {"min": 2}})
    with pytest.raises(ValueError, match="steps that aren.t tables: Invoice"):
        _scenario_definition(scenario, scenario.schemas or {})


def test_row_range_max_below_min_is_rejected():
    with pytest.raises(ValueError, match="max must be at least min"):
        _bookstore(rowsPerInstance={"Order": {"min": 3, "max": 2}})


def test_reconcile_drops_ranges_for_removed_tables():
    candidate = _bookstore().model_dump(by_alias=True)
    candidate["rowsPerInstance"]["Refund"] = {"min": 1, "max": 2}
    reconciled = _auto_reconcile_scenario_candidate(candidate)
    assert set(reconciled["rowsPerInstance"]) == {"Order"}


def test_reconcile_keeps_shared_tables_out_of_the_workflow():
    candidate = _bookstore().model_dump(by_alias=True)
    candidate["schemas"]["Book"] = {"book_id": {"type": "integer", "constraints": {"primary_key": True}}, "title": "text"}
    candidate["workflow"] = ["Customer", "Book", "Order", "Payment"]
    candidate["paths"] = [{"name": "all", "steps": ["Customer", "Book", "Order", "Payment"], "weight": 1, "overrides": {}}]
    candidate["sharedTables"] = {"Book": 300, "Gone": 5}
    reconciled = _auto_reconcile_scenario_candidate(candidate)
    assert reconciled["sharedTables"] == {"Book": 300}
    assert reconciled["workflow"] == ["Customer", "Order", "Payment"]
    assert reconciled["paths"][0]["steps"] == ["Customer", "Order", "Payment"]


def test_ecommerce_starter_orders_from_one_shared_catalog():
    from app.agents.scenario_agent import DOMAIN_TEMPLATES

    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    scenario = ScenarioConfiguration.model_validate({k: v for k, v in retail.items() if k != "matches"})
    assert scenario.shared_tables == {"Product": 200}
    summary = ScenarioEngine.summarize(_scenario_definition(scenario, scenario.schemas or {}), 50)
    assert summary.table_row_counts["Product"] == 200
    assert summary.table_row_counts["Customer"] == 50


def test_keep_starter_tables_trims_unrequested_tables():
    from app.agents.scenario_agent import DOMAIN_TEMPLATES, _keep_starter_tables

    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    starter = ScenarioConfiguration.model_validate({k: v for k, v in retail.items() if k != "matches"})
    trimmed = _keep_starter_tables(starter.model_dump(by_alias=True), ["Customer", "Order"])

    assert set(trimmed["schemas"]) == {"Customer", "Order"}
    assert trimmed["workflow"] == ["Customer", "Order"]
    assert trimmed["secondaryMetric"]["value"] == "2"
    assert not any("payment" in rule.lower() or "refund" in rule.lower() for rule in trimmed["rules"])
    # The result is a valid, generatable scenario.
    scenario = ScenarioConfiguration.model_validate(_auto_reconcile_scenario_candidate(trimmed))
    _scenario_definition(scenario, scenario.schemas or {})


def test_named_starter_tables_are_kept_with_their_parents():
    from app.agents.scenario_agent import DOMAIN_TEMPLATES, _starter_tables_named

    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    starter = {k: v for k, v in retail.items() if k != "matches"}
    assert _starter_tables_named(starter, "A bookstore with 30 customers and their orders") == ["Customer", "Order", "Product"]
    assert _starter_tables_named(starter, "Orders and payments for a bookstore") == ["Order", "Payment", "Customer", "Product"]
    # A broad request keeps the whole starter.
    assert _starter_tables_named(starter, "An e-commerce dataset with 10% refunds") is None


def test_user_named_tables_win_over_model_choice():
    from app.agents.scenario_agent import DOMAIN_TEMPLATES, _tables_to_keep

    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    starter = {k: v for k, v in retail.items() if k != "matches"}
    context = "An online bookstore with 30 customers and their orders"
    model_choice = {"tables": ["Customer", "Product", "Order", "Payment"]}
    assert _tables_to_keep(starter, dict(model_choice), context) == ["Customer", "Order", "Product"]
    # A table one of the model's checks needs is kept.
    with_rule = {**model_choice, "checks": [{"name": "c", "kind": "absence_by_value", "source": "Order.status",
                                              "value": "cancelled", "absent_table": "Payment"}]}
    assert _tables_to_keep(starter, with_rule, context) == ["Customer", "Order", "Product", "Payment"]
    # Without named tables the model's list stands.
    assert _tables_to_keep(starter, dict(model_choice), "an e-commerce dataset") == model_choice["tables"]


def test_step_is_timed_by_the_date_its_order_checks_name():
    """Order has a requested date before its order date; the checks are about order_date."""
    base = _bookstore().model_dump(by_alias=True)
    base["schemas"]["Order"] = {
        "order_id": {"type": "integer", "constraints": {"primary_key": True}},
        "customer_id": "foreign_key",
        "requested_date": "date",
        "order_date": "datetime",
        "__foreign_keys__": {"customer_id": "Customer.customer_id"},
    }
    base["checks"] = [
        {"name": "signup_before_order", "kind": "temporal_order", "before": "Customer.created_at", "after": "Order.order_date"},
        {"name": "order_before_payment", "kind": "temporal_order", "before": "Order.order_date", "after": "Payment.paid_at"},
    ]
    scenario = ScenarioConfiguration.model_validate(base)
    definition = _scenario_definition(scenario, scenario.schemas or {})
    steps = {step.name: step for step in definition.steps}
    assert steps["Order"].timestamp_field == "order_date"
    result = ScenarioEngine(_LocalTableGenerator()).generate(definition, 30, start_at=date(2026, 1, 1))
    assert all(item["violations"] == 0 for item in ScenarioEngine.evaluate_checks(definition, result.tables))

    # Without such a check the first own date still times the step.
    base["checks"] = []
    scenario = ScenarioConfiguration.model_validate(base)
    steps = {step.name: step for step in _scenario_definition(scenario, scenario.schemas or {}).steps}
    assert steps["Order"].timestamp_field == "requested_date"


def test_lines_of_a_document_are_not_timed_as_a_later_event():
    """Seen with Claude: every claim line's service date was after the claim was received."""
    from app.scenario_definition import _is_detail_table

    base = _bookstore().model_dump(by_alias=True)
    base["schemas"]["OrderItem"] = {
        "item_id": {"type": "integer", "constraints": {"primary_key": True}},
        "order_id": "foreign_key",
        "packed_date": "date",
        "__foreign_keys__": {"order_id": "Order.order_id"},
    }
    base["workflow"] = [*[t for t in base["workflow"] if t != "OrderItem"], "OrderItem"]
    base["checks"] = []
    scenario = ScenarioConfiguration.model_validate(base)
    steps = {step.name: step for step in _scenario_definition(scenario, scenario.schemas or {}).steps}
    assert steps["OrderItem"].timestamp_field is None and steps["Payment"].timestamp_field
    # A check about its date puts it back on the timeline.
    base["checks"] = [{"name": "o", "kind": "temporal_order", "before": "Order.order_date", "after": "OrderItem.packed_date"}]
    scenario = ScenarioConfiguration.model_validate(base)
    steps = {step.name: step for step in _scenario_definition(scenario, scenario.schemas or {}).steps}
    assert steps["OrderItem"].timestamp_field == "packed_date"

    # Unless it comes before one of the parent's dates: the plan would put it after them.
    base["checks"] = [{"name": "o", "kind": "temporal_order", "before": "OrderItem.packed_date", "after": "Order.order_date"}]
    scenario = ScenarioConfiguration.model_validate(base)
    steps = {step.name: step for step in _scenario_definition(scenario, scenario.schemas or {}).steps}
    assert steps["OrderItem"].timestamp_field is None and steps["Order"].timestamp_field == "order_date"

    link = lambda parent: {"p": "foreign_key", "__foreign_keys__": {"p": f"{parent}.id"}}
    assert _is_detail_table("order_items", link("orders")) and _is_detail_table("ClaimLine", link("Claim"))
    assert not _is_detail_table("ClaimPayment", link("Claim")) and not _is_detail_table("Order", link("Customer"))


def _shop_with_invoices():
    from app.agents.scenario_agent import DOMAIN_TEMPLATES

    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    schemas = {name: dict(schema) for name, schema in retail["schemas"].items()}
    schemas["Invoice"] = {
        "invoice_id": {"type": "integer", "constraints": {"primary_key": True}},
        "order_id": "foreign_key",
        "issued_on": "date",
        "__foreign_keys__": {"order_id": "Order.order_id"},
    }
    return list(retail["schemas"]), schemas


def test_copied_starter_tables_the_user_never_named_are_found():
    from app.agents.scenario_agent import _table_named, _unrequested_starter_tables

    starter, schemas = _shop_with_invoices()
    # Product stays: every order links to one.
    assert _unrequested_starter_tables(starter, schemas, "An online shop with customers, orders and invoices", []) == ["Payment", "Refund"]
    # A broad request keeps the whole starter.
    assert _unrequested_starter_tables(starter, schemas, "An e-commerce dataset with invoices", []) == []
    # A table a document attaches to stays, with the tables it links to.
    assert _unrequested_starter_tables(starter, schemas, "customers, orders and invoices", ["Refund"]) == []
    assert _table_named("InvoiceLine", "invoices and their invoice lines")
    assert not _table_named("Order", "a reorder report")

