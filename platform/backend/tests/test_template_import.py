"""Documents built from an uploaded sample: AI-rebuilt layouts and filled PDF forms."""

import asyncio
import base64
import io
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pypdf import PdfReader

from app import template_import
from app.api import documents as documents_api
from app.scenario_definition import scenario_definition
from app.models.scenario import ScenarioConfiguration
from app.services.generation import _render_documents
from app.template_import import (
    ImportedField,
    ImportedLineItems,
    TemplateImportError,
    build_imported_table,
    fill_form,
    read_sample,
)
from test_generation_api import _client

FIXTURES = Path(__file__).parent / "fixtures"
CLAIM_FORM = (FIXTURES / "claim_form.pdf").read_bytes()

STORE = {
    "Customer": {
        "customer_id": {"type": "integer", "constraints": {"primary_key": True}},
        "name": "text", "email": "email",
    },
    "Order": {
        "order_id": {"type": "integer", "constraints": {"primary_key": True}},
        "customer_id": "foreign_key", "order_date": "date",
        "__foreign_keys__": {"customer_id": "Customer.customer_id"},
    },
}


def _scenario(schemas=None, **extra):
    return {
        "title": "Store receipts", "description": "Customers, orders and a receipt per order",
        "recordCount": 4, "secondaryMetric": {"label": "Tables", "value": "3"},
        "workflow": ["Customer", "Order"], "rules": [], "paths": [],
        "rowsPerInstance": {"Order": {"min": 1, "max": 3}},
        "schemas": dict(schemas or STORE), **extra,
    }


RECEIPT_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page { size: 80mm 260mm; margin: 4mm } body { font-family: 'DejaVu Sans Mono', monospace; font-size: 9pt }
</style></head><body><h1>FRESHMART</h1><p>Receipt {{ receipt_number }} for {{ customer_name }} on {{ order_date }}</p>
<table>{% for line in items %}<tr><td>{{ line.item_name }}</td><td>{{ line.quantity }}</td>
<td>{{ '%.2f'|format((line.quantity or 0) * (line.unit_price or 0)) }}</td></tr>{% endfor %}</table>
{% set ns = namespace(total=0) %}{% for line in items %}{% set ns.total = ns.total + (line.quantity or 0) * (line.unit_price or 0) %}{% endfor %}
<p>TOTAL {{ '%.2f'|format(ns.total) }}</p></body></html>"""

RECEIPT = {
    "title": "Cash receipt",
    "html": RECEIPT_HTML,
    "fields": [
        {"name": "receipt_number", "type": "text", "description": "Till receipt number like TR-05512"},
        {"name": "customer_name", "type": "text", "description": "Shopper", "source": "Customer.name"},
        {"name": "order_date", "type": "date", "description": "Purchase date", "source": "Order.order_date"},
    ],
    "line_items": {
        "new_table_name": "ReceiptLine",
        "fields": [
            {"name": "item_name", "type": "text", "description": "Grocery item as printed on a till roll", "examples": ["OAT MILK 64OZ", "EGGS LG 12CT", "PASTA 16OZ"]},
            {"name": "quantity", "type": "integer", "description": "1 to 4"},
            {"name": "unit_price", "type": "number", "description": "0.50 to 25.00"},
        ],
        "min_rows": 1, "max_rows": 4,
    },
    "notes": ["The store logo is drawn as text."],
}


def _fake_model(*replies):
    """A model that answers each request with the next reply, as the output tool call."""
    calls = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        calls.append(messages)
        reply = replies[min(len(calls), len(replies)) - 1]
        return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=reply)])

    return FunctionModel(respond), calls


def _use_model(monkeypatch, model):
    monkeypatch.setattr(
        template_import, "_agent",
        lambda provider, output_type, system_prompt: Agent(model, output_type=output_type, system_prompt=system_prompt, retries=2),
    )
    monkeypatch.setattr(documents_api, "resolve_provider", lambda db, user_id: {
        "id": "openai", "name": "OpenAI", "model": "test", "agent_model": "openai:test", "key": "k", "base_url": None,
    })


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (300, 500), "white").save(out, format="PNG")
    return out.getvalue()


# ---------------------------------------------------------------------------
# Reading samples


def test_samples_are_recognised_by_content():
    assert read_sample(_png(), "photo.jpg").kind == "image"
    form = read_sample(CLAIM_FORM, "claim.pdf")
    assert form.kind == "form" and len(form.images) == 1
    assert [(field.name, field.kind) for field in form.form_fields] == [
        ("policy_no", "text"), ("insured_name", "text"), ("claim_no", "text"), ("loss_date", "text"),
        ("vehicle", "text"), ("estimate", "text"), ("adjuster", "text"), ("police_report", "checkbox"), ("status", "choice"),
    ]
    assert form.form_fields[-1].options == ["Open", "Under review", "Approved", "Denied"]
    flat = io.BytesIO()
    Image.new("RGB", (612, 792), "white").save(flat, format="PDF")
    assert read_sample(flat.getvalue(), "scan.pdf").kind == "pdf"
    assert read_sample(b"<html><body><p>Hi</p></body></html>", "a.html").kind == "html"

    from docx import Document

    document = Document()
    document.add_paragraph("INVOICE").runs[0].bold = True
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Freight"
    out = io.BytesIO()
    document.save(out)
    word = read_sample(out.getvalue(), "invoice.docx")
    assert word.kind == "docx" and "<b>INVOICE</b>" in word.text and "<td>Freight</td>" in word.text


@pytest.mark.parametrize("data,message", [
    (b"", "empty"),
    (b"x" * (template_import.MAX_UPLOAD_BYTES + 1), "under 8 MB"),
    (b"\x00\x00\x00\x18ftypheic" + b"\x00" * 20, "HEIC"),
    (b"just some text", "Upload a PDF"),
    (b"%PDF-1.4 broken", "could not be read"),
])
def test_unusable_samples_are_refused_in_plain_words(data, message):
    with pytest.raises(TemplateImportError, match=message):
        read_sample(data, "sample")


def test_photos_lose_their_metadata():
    image = Image.new("RGB", (100, 100), "white")
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"  # camera make; GPS tags are stored the same way
    out = io.BytesIO()
    image.save(out, format="JPEG", exif=exif)
    cleaned = read_sample(out.getvalue(), "photo.jpg").images[0]
    assert not Image.open(io.BytesIO(cleaned)).getexif()


def test_stored_forms_keep_no_values():
    from pypdf import PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(CLAIM_FORM)))
    writer.update_page_form_field_values(None, {"insured_name": "Real Person"}, auto_regenerate=False)
    filled = io.BytesIO()
    writer.write(filled)
    sample = read_sample(filled.getvalue(), "filled.pdf")
    fields = PdfReader(io.BytesIO(sample.form_pdf)).get_fields()
    assert fields["insured_name"].get("/V") in (None, "")
    assert b"Real Person" not in sample.form_pdf


def test_filled_forms_show_their_values_in_any_viewer():
    form = {"fields": {
        "policy": {"pdf": "policy_no", "kind": "text"},
        "police": {"pdf": "police_report", "kind": "checkbox", "on": "/Yes"},
        "status": {"pdf": "status", "kind": "choice"},
        "estimate": {"pdf": "estimate", "kind": "text"},
    }}
    blank = read_sample(CLAIM_FORM, "claim.pdf").form_pdf
    filled = PdfReader(io.BytesIO(fill_form(blank, form, {"policy": "MM-1", "police": True, "status": "Approved", "estimate": 4210.5})))
    text = filled.pages[0].extract_text()
    assert "MM-1" in text and "Approved" in text and "4210.50" in text
    assert not [a for a in filled.pages[0].get("/Annots") or [] if a.get_object().get("/Subtype") == "/Widget"]


# ---------------------------------------------------------------------------
# Building the table


def test_a_new_line_item_table_gets_rows_for_every_document():
    built = build_imported_table(
        _scenario(), parent="Order", title="Cash receipt", template_html=RECEIPT_HTML,
        fields=[ImportedField(**field) for field in RECEIPT["fields"]],
        line_items=ImportedLineItems(**RECEIPT["line_items"]),
    )
    assert built["table"] == "CashReceipt" and built["newTables"] == ["ReceiptLine"]
    assert built["workflow"] == ["Customer", "Order", "ReceiptLine", "CashReceipt"]
    line = built["schemas"]["ReceiptLine"]
    assert line["__foreign_keys__"] == {"order_id": "Order.order_id"}
    # Orders repeat up to 3 times per customer, so each customer gets at least 3 lines: one per order at least.
    assert built["rowsPerInstance"]["ReceiptLine"] == {"min": 3, "max": 12}
    schema = built["schema"]
    assert schema["__line_items__"] == {"items": {"table": "ReceiptLine", "key": "order_id"}}
    assert schema["__foreign_keys__"] == {"order_id": "Order.order_id", "customer_name": "Customer.name", "order_date": "Order.order_date"}
    assert schema["receipt_number"]["description"].startswith("Till receipt number")
    config = ScenarioConfiguration.model_validate({**_scenario(), **{k: built[k] for k in ("schemas", "workflow", "paths", "rowsPerInstance")}})
    scenario_definition(config, config.schemas)  # valid for generation


def test_an_existing_child_table_fills_the_repeating_rows():
    schemas = {**STORE, "OrderItem": {
        "order_item_id": {"type": "integer", "constraints": {"primary_key": True}},
        "order_id": "foreign_key", "item_name": "text", "quantity": "integer", "unit_price": "float",
        "__foreign_keys__": {"order_id": "Order.order_id"},
    }}
    built = build_imported_table(
        _scenario(schemas, workflow=["Customer", "Order", "OrderItem"]), parent="Order", title="Receipt",
        template_html=RECEIPT_HTML, fields=[ImportedField(**field) for field in RECEIPT["fields"]],
        line_items=ImportedLineItems(table="OrderItem"),
    )
    assert built["newTables"] == []
    assert built["schema"]["__line_items__"] == {"items": {"table": "OrderItem", "key": "order_id"}}
    assert built["workflow"] == ["Customer", "Order", "Receipt", "OrderItem"]


def test_placeholder_names_are_cleaned_in_the_template():
    built = build_imported_table(
        _scenario(), parent="Order", title="Note", template_html="<p>{{ Member-ID }} {{ claimNo }}</p>",
        fields=[ImportedField(name="claimNo", description="x"), ImportedField(name="1st", description="y")],
    )
    assert "{{ claim_no }}" in built["schema"]["__template_source__"]
    assert {"claim_no", "f_1st"} <= set(built["schema"])


def test_documents_list_their_own_rows(tmp_path):
    built = build_imported_table(
        _scenario(), parent="Order", title="Cash receipt", template_html=RECEIPT_HTML, output="html",
        fields=[ImportedField(**field) for field in RECEIPT["fields"]],
        line_items=ImportedLineItems(**RECEIPT["line_items"]),
    )
    dfs = {
        "Customer": pd.DataFrame({"customer_id": [1], "name": ["Ana"], "email": ["a@x"]}),
        "Order": pd.DataFrame({"order_id": [10, 11], "customer_id": [1, 1], "order_date": ["2026-03-01", "2026-03-02"]}),
        "ReceiptLine": pd.DataFrame({
            "receipt_line_id": [1, 2, 3], "order_id": [10, 10, 11],
            "item_name": ["MILK", "BREAD", "SOAP"], "quantity": [2, 1, 3], "unit_price": [1.5, 2.25, None],
        }),
        "CashReceipt": pd.DataFrame({
            "cash_receipt_id": [1, 2], "order_id": [10, 11], "receipt_number": ["TR-1", "TR-2"],
            "customer_name": ["Ana", "Ana"], "order_date": ["2026-03-01", "2026-03-02"],
        }),
    }
    _render_documents(dfs, built["schemas"], tmp_path)
    first = (tmp_path / "CashReceipt" / "document_1.html").read_text()
    second = (tmp_path / "CashReceipt" / "document_2.html").read_text()
    assert "MILK" in first and "BREAD" in first and "SOAP" not in first and "TOTAL 5.25" in first
    assert "SOAP" in second and "MILK" not in second and "TOTAL 0.00" in second


# ---------------------------------------------------------------------------
# The upload endpoint


def _upload(client, data, filename, scenario=None, parent="Order", **form):
    return client.post(
        "/api/document-templates/import",
        files={"file": (filename, data)},
        data={"scenario": json.dumps(scenario or _scenario()), "parent": parent, **form},
    )


def test_a_photo_is_rebuilt_and_broken_attempts_are_sent_back(monkeypatch, tmp_path):
    broken = {**RECEIPT, "html": RECEIPT_HTML.replace("{{ receipt_number }}", "{{ till_number }}")}
    model, calls = _fake_model(broken, RECEIPT)
    _use_model(monkeypatch, model)
    with _client(monkeypatch, tmp_path) as client:
        response = _upload(client, _png(), "receipt.jpg")
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(calls) == 2  # the first template used an undeclared placeholder and was retried
    retry = str(calls[1][-1])
    assert "till_number" in retry and "Fix the template" in retry
    first_request = calls[0][0].parts[-1].content
    assert any(getattr(part, "media_type", None) == "image/png" for part in first_request)
    assert "Customer.name (text)" in first_request[0] and "Child tables of Order" in first_request[0]
    assert body["kind"] == "image" and body["table"] == "CashReceipt" and body["newTables"] == ["ReceiptLine"]
    assert "FRESHMART" in body["previewHtml"] and "{{" not in body["previewHtml"]
    assert "OAT MILK 64OZ" in body["previewHtml"] and "EGGS LG 12CT" in body["previewHtml"]
    assert body["notes"] == ["The store logo is drawn as text."]
    assert body["previewPdf"] is None


def test_rebuilding_needs_a_model_but_forms_do_not(monkeypatch, tmp_path):
    monkeypatch.setattr(template_import, "FORM_DIR", tmp_path / "templates")
    with _client(monkeypatch, tmp_path) as client:
        refused = _upload(client, _png(), "receipt.png")
        assert refused.status_code == 422 and "Connect an AI model" in refused.json()["detail"]
        form = _upload(client, CLAIM_FORM, "claim_form.pdf")
    assert form.status_code == 200, form.text
    body = form.json()
    assert body["kind"] == "form" and body["schema"]["__document_type__"] == "pdf_form"
    specs = body["schema"]["__form__"]["fields"]
    assert specs["police_report"] == {"pdf": "police_report", "kind": "checkbox", "on": "/Yes"}
    assert body["schema"]["status"]["constraints"]["enum"] == ["Open", "Under review", "Approved", "Denied"]
    assert body["schema"]["police_report"]["type"] == "boolean"
    stored = list((tmp_path / "templates").rglob("*.pdf"))
    assert [path.stem for path in stored] == [body["schema"]["__form__"]["file"]]
    preview = PdfReader(io.BytesIO(base64.b64decode(body["previewPdf"]))).pages[0].extract_text()
    assert "MERIDIAN MUTUAL INSURANCE" in preview and "Open" in preview  # filled with sample values


def test_building_a_document_does_not_block_other_requests(monkeypatch, tmp_path):
    monkeypatch.setattr(template_import, "FORM_DIR", tmp_path / "templates")
    built = []

    def off_the_event_loop(name):
        original = getattr(template_import, name)

        def wrapped(*args, **kwargs):
            with pytest.raises(RuntimeError):  # no running event loop in this thread
                asyncio.get_running_loop()
            built.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(template_import, name, wrapped)

    off_the_event_loop("fill_form")
    off_the_event_loop("build_imported_table")
    with _client(monkeypatch, tmp_path) as client:
        assert _upload(client, CLAIM_FORM, "claim_form.pdf").status_code == 200
        assert built == ["build_imported_table", "fill_form"]
        model, _ = _fake_model(RECEIPT)
        _use_model(monkeypatch, model)
        assert _upload(client, _png(), "receipt.png").status_code == 200
    assert built[2:] == ["build_imported_table"] * 2  # the model's attempt, then the final build


def test_form_documents_are_filled_with_each_rows_values(monkeypatch, tmp_path):
    monkeypatch.setattr(template_import, "FORM_DIR", tmp_path / "templates")
    model, _ = _fake_model({"title": "Auto claim notice", "fields": [
        {"number": 1, "name": "policy_number", "type": "text", "description": "Policy like MM-123456"},
        {"number": 2, "name": "policyholder", "type": "text", "description": "Name", "source": "Customer.name"},
        {"number": 4, "name": "loss_date", "type": "date", "description": "Date of loss", "source": "Order.order_date"},
    ]})
    _use_model(monkeypatch, model)
    with _client(monkeypatch, tmp_path) as client:
        body = _upload(client, CLAIM_FORM, "claim_form.pdf").json()
        assert body["table"] == "AutoClaimNotice"
        scenario = _scenario(body["schemas"], workflow=body["workflow"], rowsPerInstance=body["rowsPerInstance"])
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
        assert status["status"] == "complete", status["currentStage"]
        tables = client.get(f"/api/preview/{job_id}?limit=100").json()["tables"]
        notices = pd.DataFrame(tables["autoclaimnotice"]["rows"])
        documents = client.get(f"/api/preview/{job_id}").json()["documents"]
        assert len(documents) == len(notices) > 0
        for document, notice in zip(documents[:3], notices.to_dict(orient="records")):
            pdf = PdfReader(io.BytesIO(client.get(document["url"]).content))
            text = pdf.pages[0].extract_text()
            assert "MERIDIAN MUTUAL INSURANCE" in text
            assert str(notice["policyholder"]) in text and str(notice["policy_number"]) in text


def test_a_job_cannot_fill_another_workspaces_form(monkeypatch, tmp_path):
    monkeypatch.setattr(template_import, "FORM_DIR", tmp_path / "templates")
    with _client(monkeypatch, tmp_path) as client:
        body = _upload(client, CLAIM_FORM, "claim_form.pdf").json()
        # The stored form belongs to the uploader; move it to another user's folder.
        stored = next((tmp_path / "templates").rglob("*.pdf"))
        other = tmp_path / "templates" / "someone-else"
        other.mkdir()
        stored.rename(other / stored.name)
        scenario = _scenario(body["schemas"], workflow=body["workflow"], rowsPerInstance=body["rowsPerInstance"])
        job_id = client.post("/api/generate", json={"scenario": scenario}).json()["jobId"]
        status = client.get(f"/api/status/{job_id}").json()
    assert status["status"] == "failed"
    assert "isn't in this workspace" in status["currentStage"]


def test_invalid_form_references_are_refused(monkeypatch, tmp_path):
    built = build_imported_table(
        _scenario(), parent="Order", title="Form", fields=[ImportedField(name="a", description="x")],
        form={"file": "../../etc/passwd", "fields": {}},
    )
    scenario = _scenario(built["schemas"], workflow=built["workflow"])
    with _client(monkeypatch, tmp_path) as client:
        response = client.post("/api/generate", json={"scenario": scenario})
    assert response.status_code == 422 and "invalid uploaded form" in response.json()["detail"]


def test_any_loop_name_becomes_the_repeating_section():
    html = "<table>{% for svc in services %}<tr><td>{{ svc.cpt }}</td><td>{{ svc.Billed }}</td></tr>{% endfor %}</table>"
    built = build_imported_table(
        _scenario(), parent="Order", title="EOB", template_html=html, fields=[],
        line_items=ImportedLineItems(new_table_name="ServiceLine", fields=[
            ImportedField(name="cpt", description="CPT code", examples=["99214", "80061", "36415"]),
            ImportedField(name="Billed", type="number", description="Billed", examples=["$210.00", "85.00", "18.00"]),
        ]),
    )
    schema = built["schema"]
    assert schema["__line_items__"] == {"services": {"table": "ServiceLine", "key": "order_id"}}
    assert "svc.billed" in schema["__template_source__"]
    assert set(built["schemas"]["ServiceLine"]) >= {"cpt", "billed"}
    page = template_import.preview(built["table"], schema, built["schemas"])
    assert "99214" in page and "80061" in page and "85.0" in page


def test_loops_without_rows_and_rows_without_loops_are_explained():
    with pytest.raises(TemplateImportError, match="loops over 'rows', but line_items is empty"):
        build_imported_table(_scenario(), parent="Order", title="X", fields=[], template_html="{% for r in rows %}{{ r.a }}{% endfor %}")
    with pytest.raises(TemplateImportError, match="no {% for line in items %} loop"):
        build_imported_table(
            _scenario(), parent="Order", title="X", fields=[], template_html="<p>{{ 1 }}</p>",
            line_items=ImportedLineItems(new_table_name="L", fields=[ImportedField(name="a", description="a")]),
        )


def test_previews_use_invented_examples():
    built = build_imported_table(
        _scenario(), parent="Order", title="Card", template_html="<p>{{ member_id }} {{ customer_name }}</p>",
        fields=[
            ImportedField(name="member_id", description="Member ID", examples=["W482913377"]),
            ImportedField(name="customer_name", description="Name", source="Customer.name", examples=["Ana Ruiz"]),
        ],
    )
    page = template_import.preview(built["table"], built["schema"], built["schemas"])
    assert "W482913377" in page and "Ana Ruiz" in page


def test_leftover_sample_values_are_found_in_fixed_text_only():
    assert template_import.leftover_values(
        "<style>.a{width:12.50px}</style><p>TOTAL 26.13 on 03/14/26</p><p>{{ '%.2f'|format(total) }} 1-800-555-0199 7.000 %</p>"
    ) == ["26.13", "03/14/26"]


def test_the_model_is_asked_once_about_tables_without_a_loop(monkeypatch, tmp_path):
    table = "<table><tr><th>Item</th></tr><tr><td>{{ a }}</td></tr><tr><td>{{ b }}</td></tr></table>"
    fixed = {"title": "Fixed", "html": table, "fields": [
        {"name": "a", "description": "a"}, {"name": "b", "description": "b"}]}
    model, calls = _fake_model(fixed, fixed)
    _use_model(monkeypatch, model)
    with _client(monkeypatch, tmp_path) as client:
        response = _upload(client, _png(), "labels.png")
    assert response.status_code == 200, response.text
    assert len(calls) == 2 and "no loop" in str(calls[1][-1])


def test_examples_copied_from_the_sample_are_dropped():
    result = template_import.RebuiltTemplate(
        title="Invoice", html="<p>{{ client }} {{ item }}</p>",
        fields=[
            ImportedField(name="client", description="Client", examples=["Cascade Outdoor Supply", "Pine Ridge Co"]),
            ImportedField(name="item", description="Service (e.g., 'Liftgate service', 'Fuel surcharge')"),
        ],
    )
    template_import._drop_copied_examples(result, "Bill to\\nCascade  Outdoor Supply\\n77 Pine Ave")
    assert result.fields[0].examples == ["Pine Ridge Co"]
    row = template_import._typed_examples(result.fields, {}, 1)
    assert row == {"client": "Pine Ridge Co", "item": "Fuel surcharge"}


def test_suggested_values_guide_generation_but_form_choices_are_strict():
    rebuilt = build_imported_table(
        _scenario(), parent="Order", title="R", template_html="{% for l in items %}{{ l.unit }}{% endfor %}{{ s }}",
        fields=[ImportedField(name="s", description="Status", options=["Paid", "Void"])],
        line_items=ImportedLineItems(new_table_name="Line", fields=[ImportedField(name="unit", description="Unit", options=["LB", "EA"])]),
    )
    assert "constraints" not in rebuilt["schema"]["s"] and "one of: Paid, Void" in rebuilt["schema"]["s"]["description"]
    assert "constraints" not in rebuilt["schemas"]["Line"]["unit"]
    form = build_imported_table(
        _scenario(), parent="Order", title="F", form={"file": "0" * 64, "fields": {}},
        fields=[ImportedField(name="status", description="Status", options=["Open", "Denied"])],
    )
    assert form["schema"]["status"]["constraints"] == {"enum": ["Open", "Denied"]}
