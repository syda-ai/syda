"""Document catalog, the document-table builder, and documents that match their rows."""

import re

import jinja2
import jinja2.meta
import pandas as pd
import pytest

from app.agents.scenario_agent import DOMAIN_TEMPLATES
from app.document_templates import (
    DOCUMENT_TYPES,
    build_document_table,
    catalog,
    preview_html,
    sample_row,
    schema_fields,
    suggest_parent,
    template_problems,
)
from app.models.scenario import ScenarioConfiguration
from app.scenario_definition import scenario_definition
from test_generation_api import _client

STORE = {
    "Customer": {
        "customer_id": {"type": "integer", "constraints": {"primary_key": True}},
        "name": "text", "email": "email", "created_at": "date",
    },
    "Product": {
        "product_id": {"type": "integer", "constraints": {"primary_key": True}},
        "name": "text", "unit_price": {"type": "float", "constraints": {"min": 1}},
    },
    "Order": {
        "order_id": {"type": "integer", "constraints": {"primary_key": True}},
        "customer_id": "foreign_key", "product_id": "foreign_key",
        "order_date": "date", "quantity": {"type": "integer", "constraints": {"min": 1, "max": 5}},
        "total_amount": {"type": "float", "constraints": {"min": 0}},
        "__foreign_keys__": {"customer_id": "Customer.customer_id", "product_id": "Product.product_id"},
    },
}


def _starter_documents():
    for starter in DOMAIN_TEMPLATES:
        for key in [*DOCUMENT_TYPES, "custom"]:
            parent = suggest_parent(key, starter["schemas"], starter["workflow"])
            yield pytest.param(starter, key, parent, id=f"{starter['title'][:12]}-{key}")


@pytest.mark.parametrize("starter,key,parent", _starter_documents())
def test_every_type_renders_styled_html_with_sample_and_missing_values(starter, key, parent):
    built = build_document_table(starter["schemas"], doc_type=key, parent=parent, workflow=starter["workflow"])
    table, schema = built["table"], built["schema"]
    assert template_problems(table, schema) == []

    page = preview_html(table, schema)
    assert page.startswith("<!DOCTYPE html>") and "@page { size: A4" in page
    assert "{{" not in page and "{%" not in page
    # Self-contained: no external fonts, images, scripts or links.
    assert not re.search(r"https?://|<script|<link|<img|url\(", page)
    if key != "custom":
        assert DOCUMENT_TYPES[key].label in page

    # Every value missing: the page still renders, without "None" or "nan".
    empty = preview_html(table, schema, {name: None for name in schema_fields(schema)})
    assert "None" not in empty and "nan" not in empty


@pytest.mark.parametrize("key", [*DOCUMENT_TYPES])
def test_every_type_renders_to_pdf(key, tmp_path):
    try:
        from weasyprint import HTML
    except OSError:
        pytest.skip("WeasyPrint system libraries (pango) are not installed")
    from app.services.generation import _no_external_resources

    parent = suggest_parent(key, STORE)
    built = build_document_table(STORE, doc_type=key, parent=parent)
    pdf = tmp_path / f"{key}.pdf"
    HTML(string=preview_html(built["table"], built["schema"]), url_fetcher=_no_external_resources).write_pdf(pdf)
    assert pdf.read_bytes().startswith(b"%PDF")


def test_builder_wires_fields_from_the_attached_table_and_its_parents():
    built = build_document_table(
        STORE, doc_type="invoice", parent="Order", workflow=["Customer", "Product", "Order"],
        paths=[{"name": "all", "steps": ["Customer", "Product", "Order"], "weight": 1}, {"name": "none", "steps": ["Customer"], "weight": 1}],
    )
    schema = built["schema"]
    assert built["table"] == "Invoice"
    assert built["workflow"] == ["Customer", "Product", "Order", "Invoice"]
    assert built["paths"][0]["steps"] == ["Customer", "Product", "Order", "Invoice"]
    assert built["paths"][1]["steps"] == ["Customer"]
    assert schema["__template__"] is True and schema["__document_type__"] == "invoice"
    assert schema["__output_file_type__"] == "pdf"
    assert schema["invoice_id"] == {"type": "integer", "constraints": {"primary_key": True}}
    # Both Customer.name and Product.name are shown, so each is named after its table.
    assert schema["__foreign_keys__"] == {
        "order_id": "Order.order_id",
        "order_date": "Order.order_date",
        "quantity": "Order.quantity",
        "total_amount": "Order.total_amount",
        "customer_name": "Customer.name",
        "customer_email": "Customer.email",
        "product_name": "Product.name",
        "unit_price": "Product.unit_price",
    }
    # Copies keep the source's type and range but never its key constraints.
    assert schema["quantity"]["constraints"] == {"min": 1, "max": 5}
    assert schema["customer_name"]["type"] == "text"
    # The invoice's own fields; issue_date is its first own date.
    own = ["invoice_number", "issue_date", "due_date", "payment_terms", "notes"]
    assert [name for name in schema_fields(schema) if name not in schema["__foreign_keys__"]][1:] == own
    placeholders = jinja2.meta.find_undeclared_variables(jinja2.Environment().parse(schema["__template_source__"]))
    assert placeholders <= set(schema_fields(schema))
    assert {"customer_name", "product_name", "total_amount", "invoice_number"} <= placeholders

    # Fields not suggested are listed unticked; created_at is not an invoice field.
    candidates = {candidate["source"]: candidate for candidate in built["candidates"]}
    assert candidates["Customer.created_at"]["checked"] is False
    assert candidates["Customer.name"]["role"] == "party_name"

    definition = scenario_definition(
        ScenarioConfiguration.model_validate({
            "title": "Store", "description": "d", "recordCount": 2, "secondaryMetric": {"label": "Tables", "value": "4"},
            "workflow": built["workflow"], "rules": [], "schemas": {**STORE, "Invoice": schema},
        }),
        {**STORE, "Invoice": schema},
    )
    step = next(step for step in definition.steps if step.table == "Invoice")
    assert step.timestamp_field == "issue_date"
    # The engine only sees the key link; copies are filled from the order's own rows.
    assert definition.schemas["Invoice"]["__foreign_keys__"] == {"order_id": "Order.order_id"}


def test_builder_uses_chosen_fields_names_and_formats():
    built = build_document_table(
        STORE, doc_type="letter", parent="Order", name="Thank-you_letter", output="html",
        fields=["Customer.name", "Order.order_date"],
    )
    assert built["table"] == "Thank-you_letter"
    assert built["schema"]["__output_file_type__"] == "html"
    assert built["schema"]["__foreign_keys__"] == {
        "order_id": "Order.order_id", "customer_name": "Customer.name", "order_date": "Order.order_date",
    }
    for bad in ("Invoice 2", "../Invoice", "Order"):
        with pytest.raises(ValueError):
            build_document_table(STORE, doc_type="invoice", parent="Order", name=bad)
    with pytest.raises(ValueError, match="cannot be shown"):
        build_document_table(STORE, doc_type="invoice", parent="Customer", fields=["Order.total_amount"])
    with pytest.raises(ValueError, match="Unknown document type"):
        build_document_table(STORE, doc_type="memo", parent="Order")
    # A second invoice gets its own name; a parent field replaces an own field of the same name.
    schemas = {**STORE, "Invoice": build_document_table(STORE, doc_type="invoice", parent="Order")["schema"]}
    assert build_document_table(schemas, doc_type="invoice", parent="Order")["table"] == "Invoice_2"
    paid = {**STORE, "Payment": {"payment_id": {"type": "integer", "constraints": {"primary_key": True}},
                                 "order_id": "foreign_key", "payment_method": "text", "amount": "float",
                                 "__foreign_keys__": {"order_id": "Order.order_id"}}}
    receipt = build_document_table(paid, doc_type="receipt", parent="Payment")["schema"]
    assert receipt["__foreign_keys__"]["payment_method"] == "Payment.payment_method"


def test_sample_rows_cover_every_field():
    schema = build_document_table(STORE, doc_type="statement", parent="Customer")["schema"]
    row = sample_row(schema)
    assert set(row) == set(schema_fields(schema))
    assert row["closing_balance"] == row["opening_balance"] + row["total_credits"] - row["total_debits"]


def test_catalog_lists_every_type():
    keys = [item["key"] for item in catalog()]
    assert keys == ["invoice", "receipt", "statement", "letter", "clinical_note", "contract_summary", "custom"]
    invoice = catalog()[0]
    assert invoice["label"] == "Invoice" and invoice["defaultName"] == "Invoice"
    assert {"name": "invoice_number", "type": "text", "label": "Invoice no."} in invoice["ownFields"]


def _store_scenario(document: dict) -> dict:
    return {
        "title": "Store invoices", "description": "Customers, their orders and an invoice per order",
        "recordCount": 6, "secondaryMetric": {"label": "Tables", "value": "4"},
        "workflow": ["Customer", "Product", "Order", "Invoice"], "rules": [],
        "rowsPerInstance": {"Order": {"min": 1, "max": 3}},
        "schemas": {**STORE, "Invoice": document},
    }


def test_documents_show_their_own_rows_values(monkeypatch, tmp_path):
    """Each invoice shows its own order's total and its own customer's name.

    A copied field like Customer.name used to make the engine treat the
    customer's name as an identifier, so every name came out as
    "store-invoices-customer-name-000001".
    """
    document = build_document_table(STORE, doc_type="invoice", parent="Order", output="html")["schema"]
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _store_scenario(document)}).json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
        assert status["status"] == "complete", status["currentStage"]
        tables = client.get(f"/api/preview/{job_id}?limit=100").json()["tables"]
        customers = pd.DataFrame(tables["customer"]["rows"])
        orders = pd.DataFrame(tables["order"]["rows"])
        invoices = pd.DataFrame(tables["invoice"]["rows"])
        assert not customers["name"].str.contains("store-invoices").any()
        assert len(invoices) == len(orders) > 6  # one invoice per order, 1-3 orders per customer

        expected = orders.merge(customers, on="customer_id").set_index("order_id")
        for invoice in invoices.to_dict(orient="records"):
            order = expected.loc[invoice["order_id"]]
            assert invoice["customer_name"] == order["name"]
            assert invoice["customer_email"] == order["email"]
            assert invoice["total_amount"] == order["total_amount"]
            assert str(invoice["order_date"])[:10] == str(order["order_date"])[:10]
            assert str(invoice["issue_date"]) > str(invoice["order_date"])[:10] or invoice["issue_date"] >= invoice["order_date"]

        documents = client.get(f"/api/preview/{job_id}").json()["documents"]
        assert len(documents) == len(invoices)
        first = invoices.iloc[0]
        page = client.get(documents[0]["url"]).text
        assert first["customer_name"] in page and f"{first['total_amount']:,.2f}" in page
        assert "Invoice" in page and "None" not in page


def test_documents_cannot_copy_from_unrelated_tables(monkeypatch, tmp_path):
    document = build_document_table(STORE, doc_type="invoice", parent="Order", output="html")["schema"]
    document["warehouse"] = "text"
    document["__foreign_keys__"]["warehouse"] = "Warehouse.name"
    scenario = _store_scenario(document)
    scenario["schemas"]["Warehouse"] = {"warehouse_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text"}
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Document table 'Invoice' shows Warehouse.name, but Warehouse is not Order or a table Order links to."
        )


def test_render_failures_reach_the_job_in_plain_words(monkeypatch, tmp_path):
    document = build_document_table(STORE, doc_type="invoice", parent="Order", output="html")["schema"]
    document["__template_source__"] += "{{ total_amount + 'x' }}"
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": _store_scenario(document)}).json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
        assert status["status"] == "failed"
        assert status["currentStage"].startswith("The Invoice template could not fill document 1: unsupported operand")


def test_document_template_endpoints(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        types = client.get("/api/document-templates").json()["types"]
        assert [item["key"] for item in types][:2] == ["invoice", "receipt"]

        built = client.post("/api/document-templates/build", json={
            "type": "invoice", "schemas": STORE, "workflow": ["Customer", "Product", "Order"],
        })
        assert built.status_code == 200
        body = built.json()
        assert body["parent"] == "Order" and body["table"] == "Invoice"
        assert body["workflow"] == ["Customer", "Product", "Order", "Invoice"]
        assert "Jordan Lee" in body["previewHtml"] and "{{" not in body["previewHtml"]

        chosen = client.post("/api/document-templates/build", json={
            "type": "invoice", "parent": "Order", "schemas": STORE, "fields": ["Customer.name"], "format": "html",
        }).json()
        assert chosen["schema"]["__foreign_keys__"] == {"order_id": "Order.order_id", "customer_name": "Customer.name"}

        bad = client.post("/api/document-templates/build", json={"type": "invoice", "parent": "Order", "name": "a b", "schemas": STORE})
        assert bad.status_code == 422 and "letters, digits" in bad.json()["detail"]

        preview = client.post("/api/document-templates/preview", json={"table": "Invoice", "schema": body["schema"]})
        assert preview.status_code == 200 and "Invoice" in preview.json()["html"]
        broken = {**body["schema"], "__template_source__": "<p>{{ total }}</p>"}
        refused = client.post("/api/document-templates/preview", json={"table": "Invoice", "schema": broken})
        assert refused.status_code == 422
        assert refused.json()["detail"] == "The Invoice template uses {{ total }} but the table has no 'total' field."


def test_sample_titles_match_what_the_title_is_of():
    row = sample_row({"book_title": "text", "job_title": "text", "course_title": "text"})
    assert row["book_title"] == "The Midnight Garden"
    assert row["job_title"] == "Customer Relations Manager"
    assert row["course_title"] == "Sample course title"
