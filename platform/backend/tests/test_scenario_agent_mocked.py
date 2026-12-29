import asyncio
import json

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from app.agents.scenario_agent import (
    DOMAIN_TEMPLATES,
    ScenarioAgentReply,
    ScenarioCreationPatch,
    compile_scenario_agent,
)
from app.models.scenario import ScenarioConfiguration


def test_creation_schema_input_preserves_nested_json_and_native_compatibility():
    schemas = {"Patient": {"patient_id": {"type": "integer", "constraints": {"primary_key": True}}}}
    for supplied in (schemas, json.dumps(schemas)):
        patch = ScenarioCreationPatch(schemas=supplied)
        assert patch.model_dump(exclude_unset=True)["schemas"] == schemas
    advertised = ScenarioCreationPatch.model_json_schema()["properties"]["schemas"]
    assert any(branch.get("type") == "string" for branch in advertised["anyOf"])
    assert not any(branch.get("type") == "object" for branch in advertised["anyOf"])


class _ScenarioToolTestModel(TestModel):
    def __init__(self, *, tool_name: str, tool_args: dict, final_message: str):
        super().__init__(
            call_tools=[tool_name],
            custom_output_args={"message": final_message},
        )
        self.tool_name = tool_name
        self.tool_args = tool_args
        self.request_count = 0

    async def request(self, *args, **kwargs):
        self.request_count += 1
        return await super().request(*args, **kwargs)

    def gen_tool_args(self, tool_def):
        if tool_def.name == self.tool_name:
            return self.tool_args
        return super().gen_tool_args(tool_def)


def _fake_llm(monkeypatch, model):
    import syda.llm

    class FakeLLMClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def create_agent(self, output_type, system_prompt="", retries=3):
            assert output_type is ScenarioAgentReply
            return Agent(model, output_type=output_type, system_prompt=system_prompt, retries=retries)

    monkeypatch.setattr(syda.llm, "LLMClient", FakeLLMClient)


def test_agent_creates_valid_scenario_with_one_tool_call(monkeypatch):
    payload = {**DOMAIN_TEMPLATES[0], "record_count": 20}
    candidate = ScenarioConfiguration.model_validate(payload)
    model = _ScenarioToolTestModel(
        tool_name="create_scenario_draft",
        tool_args=candidate.model_dump(by_alias=True),
        final_message="I drafted an insurance claims scenario with five related tables.",
    )
    _fake_llm(monkeypatch, model)

    response = asyncio.run(compile_scenario_agent(
        prompt="Generate 20 healthcare insurance claims",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.message.startswith("I drafted")
    assert response.scenario is not None
    assert response.scenario.record_count == 20
    assert response.scenario.checks
    assert model.request_count == 2
    assert all(
        tool.name != "get_current_scenario"
        for tool in model.last_model_request_parameters.function_tools
    )


def test_agent_updates_only_requested_field_and_preserves_checks(monkeypatch):
    current = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])
    model = _ScenarioToolTestModel(
        tool_name="update_scenario_draft",
        tool_args={"recordCount": 250},
        final_message="I increased the scenario to 250 lifecycle instances.",
    )
    _fake_llm(monkeypatch, model)

    response = asyncio.run(compile_scenario_agent(
        prompt="Increase it to 250 instances",
        current_scenario=current,
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.scenario is not None
    assert response.scenario.record_count == 250
    assert response.scenario.checks == current.checks
    assert response.scenario.schemas == current.schemas
    assert model.request_count == 2


def test_initial_custom_schema_replaces_starter_tables(monkeypatch):
    patch = {
        "title": "Three-table claims", "recordCount": 8,
        "workflow": ["Patient", "Claim", "Payment"],
        "schemas": {
            "Patient": {
                "patient_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text", "enrolled_at": "date",
            },
            "Claim": {
                "claim_id": {"type": "integer", "constraints": {"primary_key": True}},
                "patient_id": "foreign_key", "status": "text", "claim_date": "date",
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
            },
            "Payment": {
                "payment_id": {"type": "integer", "constraints": {"primary_key": True}},
                "claim_id": "foreign_key", "paid_amount": {"type": "float", "constraints": {"min": 1}},
                "payment_date": "date", "__foreign_keys__": {"claim_id": "Claim.claim_id"},
            },
        },
        "paths": [
            {"name": "paid", "steps": ["Patient", "Claim", "Payment"], "weight": 0.5,
             "overrides": {"Claim": {"status": "paid"}}},
            {"name": "denied", "steps": ["Patient", "Claim"], "weight": 0.25,
             "overrides": {"Claim": {"status": "denied"}}},
            {"name": "pending", "steps": ["Patient", "Claim"], "weight": 0.25,
             "overrides": {"Claim": {"status": "pending"}}},
        ],
        "checks": [{"name": "paid_positive", "kind": "semantic_invariant", "table": "Payment",
                    "expression": "paid_amount > 0"}],
    }
    model = _ScenarioToolTestModel(tool_name="create_scenario_draft", tool_args=patch,
                                  final_message="Created three tables and three paths.")
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(
        prompt="Create 8 insurance claims using only Patient, Claim, and Payment",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))
    assert response.scenario is not None
    assert set(response.scenario.schemas) == {"Patient", "Claim", "Payment"}
    assert response.scenario.workflow == ["Patient", "Claim", "Payment"]
    assert len(response.scenario.paths) == 3
    assert model.request_count == 2


def test_agent_does_not_claim_starter_was_created_without_draft_tool(monkeypatch):
    model = TestModel(
        call_tools=[],
        custom_output_args={"message": "The scenario is already configured as requested."},
    )
    _fake_llm(monkeypatch, model)

    response = asyncio.run(compile_scenario_agent(
        prompt="Design 10000 healthcare insurance claims with 15% denied",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.scenario is None
    assert "already configured" not in response.message
    assert "couldn’t create a scenario" in response.message


def test_agent_retries_text_only_confirmation_and_creates_draft(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    requests = []

    def respond(messages, info):
        requests.append(messages)
        output_name = info.output_tools[0].name
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart(output_name, {"message": "The scenario is already configured."})])
        if len(requests) == 2:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        return ModelResponse(parts=[ToolCallPart(output_name, {"message": "I created the insurance claims draft."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Design 10000 healthcare insurance claims with 15% denied",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert len(requests) == 3
    assert response.scenario is not None
    assert response.scenario.record_count == 10000
    assert response.message == "I created the insurance claims draft."


def test_agent_answers_dataset_questions_with_query_dataset(monkeypatch, tmp_path):
    import syda.query

    (tmp_path / "claim.csv").write_text("claim_id,status\n1,approved\n2,approved\n3,denied\n")
    calls = []
    real_query = syda.query.query_dataset

    def spy(output_dir, sql=None, max_rows=200):
        result = real_query(output_dir, sql, max_rows)
        calls.append(result)
        return result

    monkeypatch.setattr(syda.query, "query_dataset", spy)
    current = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])
    sql = "SELECT status, COUNT(*) AS n FROM claim GROUP BY status ORDER BY status"

    # The second prompt contains "%", which counts as change intent; the answer
    # must still come back instead of "I haven't changed the saved draft yet".
    for prompt in ("How many claims were approved vs denied?", "What % of claims were denied?"):
        calls.clear()
        statuses = []
        _fake_llm(monkeypatch, _ScenarioToolTestModel(
            tool_name="query_dataset", tool_args={"sql": sql},
            final_message="2 claims were approved and 1 was denied.",
        ))
        response = asyncio.run(compile_scenario_agent(
            prompt=prompt,
            current_scenario=current,
            provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
            dataset_dir=str(tmp_path),
            on_status=statuses.append,
        ))
        assert statuses == ["Querying the generated data…"], prompt
        assert calls == [{
            "ok": True, "columns": ["status", "n"],
            "rows": [{"status": "approved", "n": 2}, {"status": "denied", "n": 1}],
            "row_count": 2, "truncated": False,
        }], prompt
        assert response.message == "2 claims were approved and 1 was denied.", prompt


def test_staged_draft_survives_prompt_without_change_keywords(monkeypatch):
    from app.agents.scenario_agent import _has_scenario_change_intent

    prompt = "Double the instance count"
    assert not _has_scenario_change_intent(prompt)  # the keyword gate misses this edit
    current = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0])
    _fake_llm(monkeypatch, _ScenarioToolTestModel(
        tool_name="update_scenario_draft",
        tool_args={"record_count": current.record_count * 2},
        final_message="I doubled the instance count.",
    ))

    response = asyncio.run(compile_scenario_agent(
        prompt=prompt,
        current_scenario=current,
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.scenario is not None
    assert response.scenario.record_count == current.record_count * 2


_AGENT_PROVIDER = {"agent_model": True, "id": "gemini", "model": "mock", "key": "test"}
_STORE_PROMPT = "An online store with 10 customers and their orders. Each order gets a PDF invoice."


def test_document_requests_build_catalog_tables_bound_to_parents(monkeypatch, tmp_path):
    from app.document_templates import build_document_table
    from test_generation_api import _client

    model = _ScenarioToolTestModel(
        tool_name="create_scenario_draft",
        tool_args={"recordCount": 10, "tables": ["Customer", "Order"],
                   "documents": [{"type": "invoice", "attach_to": "Order", "format": "pdf"}]},
        final_message="I drafted customers, orders and a PDF invoice for each order.",
    )
    _fake_llm(monkeypatch, model)
    response = asyncio.run(compile_scenario_agent(prompt=_STORE_PROMPT, provider_selection=_AGENT_PROVIDER))

    scenario = response.scenario
    assert scenario is not None
    assert scenario.workflow == ["Customer", "Order", "Invoice"]
    invoice = scenario.schemas["Invoice"]
    assert invoice["__document_type__"] == "invoice" and invoice["__output_file_type__"] == "pdf"
    assert invoice["__foreign_keys__"] == {
        "order_id": "Order.order_id", "order_date": "Order.order_date", "total_amount": "Order.total_amount",
        "customer_name": "Customer.name", "customer_email": "Customer.email",
        # The order's product, from the shared catalog.
        "sku": "Product.sku", "unit_price": "Product.unit_price",
    }
    assert {"invoice_number", "issue_date", "due_date", "notes"} <= set(invoice)
    parents = {table: scenario.schemas[table] for table in ("Customer", "Order", "Product")}
    catalog = build_document_table(parents, doc_type="invoice", parent="Order")["schema"]
    assert invoice["__template_source__"] == catalog["__template_source__"]

    # The draft generates: ten invoices, each naming its own order's customer.
    with _client(monkeypatch, tmp_path) as client:
        job_id = client.post("/api/generate", json={"scenario": scenario.model_dump(by_alias=True)}).json()["jobId"]
        assert client.get(f"/api/status/{job_id}").json()["status"] == "complete"
        preview = client.get(f"/api/preview/{job_id}?limit=100").json()
        assert len(preview["documents"]) == 10
        names = {row["customer_id"]: row["name"] for row in preview["tables"]["customer"]["rows"]}
        orders = {row["order_id"]: row["customer_id"] for row in preview["tables"]["order"]["rows"]}
        for row in preview["tables"]["invoice"]["rows"]:
            assert row["customer_name"] == names[orders[row["order_id"]]]


def test_model_written_invoice_html_is_replaced_by_the_catalog(monkeypatch):
    schemas = {
        "Customer": {"customer_id": {"type": "integer", "constraints": {"primary_key": True}}, "name": "text", "created_at": "date"},
        "Order": {"order_id": {"type": "integer", "constraints": {"primary_key": True}}, "customer_id": "foreign_key",
                  "order_date": "date", "total_amount": "float", "__foreign_keys__": {"customer_id": "Customer.customer_id"}},
        "Invoice": {"__template__": True, "__output_file_type__": "html",
                    "__template_source__": "<h1>Invoice</h1><p>{{ customer_name }}</p>",
                    "order_id": "foreign_key", "customer_name": "text",
                    "__foreign_keys__": {"order_id": "Order.order_id", "customer_name": "Customer.name"}},
    }
    _fake_llm(monkeypatch, _ScenarioToolTestModel(
        tool_name="create_scenario_draft",
        tool_args={"title": "Store", "workflow": ["Customer", "Order", "Invoice"], "schemas": json.dumps(schemas),
                   "rules": ["Every order has an invoice"]},
        final_message="Added invoices.",
    ))
    response = asyncio.run(compile_scenario_agent(prompt=_STORE_PROMPT, provider_selection=_AGENT_PROVIDER))

    invoice = response.scenario.schemas["Invoice"]
    assert invoice["__document_type__"] == "invoice"
    assert invoice["__output_file_type__"] == "html"  # the model's chosen format is kept
    assert "<h1>Invoice</h1><p>" not in invoice["__template_source__"]
    assert invoice["__foreign_keys__"]["customer_name"] == "Customer.name"
    assert response.scenario.workflow == ["Customer", "Order", "Invoice"]


def test_update_adds_a_letter_after_its_parent_in_every_path(monkeypatch):
    current = ScenarioConfiguration.model_validate(
        next(template for template in DOMAIN_TEMPLATES if "Underwriting" in template["workflow"])
    )
    _fake_llm(monkeypatch, _ScenarioToolTestModel(
        tool_name="update_scenario_draft",
        tool_args={"documents": [{"type": "letter", "attach_to": "Underwriting", "name": "DecisionLetter"}]},
        final_message="Added a decision letter for each underwriting decision.",
    ))
    response = asyncio.run(compile_scenario_agent(
        prompt="Add a decision letter for each underwriting decision", current_scenario=current,
        provider_selection=_AGENT_PROVIDER,
    ))

    scenario = response.scenario
    letter = scenario.schemas["DecisionLetter"]
    assert letter["__document_type__"] == "letter"
    assert letter["__foreign_keys__"]["underwriting_id"] == "Underwriting.underwriting_id"
    assert letter["__foreign_keys__"]["applicant_name"] == "Applicant.name"
    assert {"letter_date", "subject", "body", "sender_name"} <= set(letter)
    workflow = scenario.workflow
    assert workflow.index("DecisionLetter") == workflow.index("Underwriting") + 1
    for path in scenario.paths:
        if "Underwriting" in path.steps:
            assert path.steps[path.steps.index("Underwriting") + 1] == "DecisionLetter"
    assert scenario.schemas["Applicant"] == current.schemas["Applicant"]


def test_document_requests_for_missing_tables_explain_the_choices():
    from app.agents.scenario_agent import _apply_document_requests

    draft = ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]).model_dump(by_alias=True)
    errors = _apply_document_requests(draft, [{"type": "invoice", "attach_to": "Shipment"}])
    assert errors == [f"documents: attach_to 'Shipment' is not a table in the draft. Use one of: {', '.join(draft['schemas'])}."]
    assert _apply_document_requests(draft, [{"type": "receipt", "attach_to": "payments"}]) == []
    assert draft["schemas"]["Receipt"]["__foreign_keys__"]["payment_id"] == "Payment.payment_id"


def test_reply_cleanup_keeps_snake_case_names():
    from app.agents.scenario_agent import _clean_agent_message

    text = "1. Customer: id, signup_date.\n2. Order: id, customer_id, book_title, _italic_ and __bold__."
    assert _clean_agent_message(text) == "1. Customer: id, signup_date.\n2. Order: id, customer_id, book_title, italic and bold."


def test_a_draft_starts_small_when_the_user_gives_no_size(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    requests = []

    def respond(messages, info):
        requests.append(messages)
        if len(requests) == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "Drafted."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Design healthcare insurance claims where 1 to 3 claims per patient are denied",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.scenario is not None
    assert response.scenario.record_count == 100


def test_the_size_the_user_asked_for_is_told_apart_from_counts_per_parent():
    from app.agents.scenario_agent import _requested_size

    assert _requested_size("Design 10000 healthcare insurance claims with 15% denied") == 10000
    assert _requested_size("a plant shop, 30 customers, 1 to 3 items from a catalog of 40 plants") == 30
    assert _requested_size("5,000 patient journeys") == 5000
    assert _requested_size("each customer has 2 to 5 visits, 200 members") == 200
    assert _requested_size("customers with 1 to 3 orders per customer") is None
    assert _requested_size("3 orders per customer") is None
    assert _requested_size("between 1 and 4 orders") is None
    assert _requested_size("1-3 orders each") is None
    assert _requested_size("Fill the 5 tables (customers, orders) with realistic test data") is None
    assert _requested_size('Fill these tables\n\nDatabase schema context (shop; …):\n{"orders": {"__row_count__": 3}} 40 orders') is None


def test_repeating_an_applied_update_says_nothing_changed(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    requests = []

    def respond(messages, info):
        requests.append(messages)
        step = len(requests)
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        if step in (2, 3):
            return ModelResponse(parts=[ToolCallPart("update_scenario_draft", {"description": "Claims for a small clinic."})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "Done."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    asyncio.run(compile_scenario_agent(
        prompt="Design healthcare insurance claims for a small clinic",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    returns = [part.content for message in requests[-1] for part in getattr(message, "parts", [])
               if isinstance(part, ToolReturnPart) and part.tool_name == "update_scenario_draft"]
    assert returns[0]["changed_fields"] == ["description"]
    assert returns[1]["unchanged"] is True and "reply to the user" in returns[1]["done"]


def test_a_draft_made_before_the_request_limit_is_kept(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        return ModelResponse(parts=[ToolCallPart("update_scenario_draft", {"description": f"Claims, take {len(calls)}."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Design healthcare insurance claims for a small clinic",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.scenario is not None
    assert len(response.scenarios) == 1
    assert response.message.startswith('I set up "')
    assert "request_limit" not in response.message


def test_a_test_write_is_reported_when_the_agent_then_runs_out_of_steps(monkeypatch, tmp_path):
    """Asked to test the write, a model that keeps calling tools must not lose the test's result."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    (tmp_path / "orders.csv").write_text("order_id\n1\n")
    tested = []

    def run_test(mode):
        tested.append(mode)
        return {"ok": True, "tables": ["customers", "orders"], "rows": 609, "notTested": [], "leftOut": []}

    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart("test_export_to_database", {"mode": "append"})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Test it against my Shop orders database before I write it.",
        current_scenario=ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]),
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
        dataset_dir=str(tmp_path),
        export_tester=("Shop orders", run_test),
    ))

    assert tested == ["append"]  # repeats reuse the first result; the database is tested once
    assert "ran out of steps" not in response.message
    assert "Adding the rows passed: 609 rows into customers, orders." in response.message
    assert "nothing in the database changed" in response.message
    assert "Export to database" in response.message


def test_repeated_test_writes_reuse_the_result_and_the_tool_is_then_withdrawn(monkeypatch, tmp_path):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    (tmp_path / "orders.csv").write_text("order_id\n1\n")
    tested, offered = [], []

    def run_test(mode):
        tested.append(mode)
        return {"ok": True, "tables": ["orders"], "rows": 3, "notTested": [], "leftOut": []}

    def respond(messages, info):
        names = [tool.name for tool in info.function_tools]
        offered.append("test_export_to_database" in names)
        if "test_export_to_database" in names:
            return ModelResponse(parts=[ToolCallPart("test_export_to_database", {"mode": "append"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "The test write passed: 3 rows, nothing changed."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Does it fit my database?",
        current_scenario=ScenarioConfiguration.model_validate(DOMAIN_TEMPLATES[0]),
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
        dataset_dir=str(tmp_path),
        export_tester=("Shop orders", run_test),
    ))

    assert tested == ["append"]
    assert offered == [True, True, True, False]  # one real test, two repeats, then withdrawn
    assert response.message == "The test write passed: 3 rows, nothing changed."


def test_a_draft_is_kept_when_the_model_then_answers_in_plain_text(monkeypatch):
    """Small local models often reply in prose instead of the reply format after the tool call."""
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        return ModelResponse(parts=[TextPart("Your scenario is ready.")])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Design healthcare insurance claims for a small clinic",
        provider_selection={"agent_model": True, "id": "openai_compatible", "model": "mock", "key": "test"},
    ))

    assert response.scenario is not None
    assert len(response.scenarios) == 1
    assert response.message.startswith('I set up "')
    assert "UnexpectedModelBehavior" not in response.message


def test_an_update_with_null_fields_changes_only_the_fields_given(monkeypatch):
    """Smaller models send every patch field, null when unchanged (seen with gpt-oss)."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    current = ScenarioConfiguration.model_validate({**DOMAIN_TEMPLATES[0], "record_count": 10})
    claim = {**current.schemas["Claim"], "submission_channel": {"type": "text", "constraints": {"enum": ["portal", "fax", "EDI"]}}}
    nulls = {field: None for field in ("title", "description", "secondaryMetric", "workflow", "paths", "rules", "checks", "rowsPerInstance", "sharedTables", "documents")}
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("update_scenario_draft", {**nulls, "recordCount": 12, "schemas": json.dumps({"Claim": claim})})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "Done."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Change it to 12 claims and add a column to Claim for the submission channel",
        current_scenario=current,
        provider_selection={"agent_model": True, "id": "openai_compatible", "model": "mock", "key": "test"},
    ))

    assert "TypeError" not in response.message
    assert response.scenario is not None
    assert response.scenario.record_count == 12
    assert "submission_channel" in response.scenario.schemas["Claim"]
    assert response.scenario.workflow == current.workflow
    assert len(response.scenario.paths) == len(current.paths)


def test_an_update_kept_after_the_model_stops_early_says_updated(monkeypatch):
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    current = ScenarioConfiguration.model_validate({**DOMAIN_TEMPLATES[0], "record_count": 10})
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("update_scenario_draft", {"recordCount": 12})])
        return ModelResponse(parts=[TextPart("Updated.")])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Change it to 12 claims", current_scenario=current,
        provider_selection={"agent_model": True, "id": "openai_compatible", "model": "mock", "key": "test"},
    ))

    assert response.scenario.record_count == 12
    assert response.message.startswith('I updated "')


def test_the_removed_tables_note_asks_for_an_update_only_when_one_is_needed():
    from app.agents.scenario_agent import _removed_tables_note
    from app.models.scenario import ScenarioConfiguration

    def scenario(description):
        return ScenarioConfiguration.model_validate({
            "title": "Gym", "description": description, "recordCount": 100, "workflow": ["Member"], "rules": [], "secondaryMetric": {"label": "Rules", "value": "0"},
            "schemas": {"Member": {"member_id": {"type": "integer", "constraints": {"primary_key": True}}}},
        })

    clean = _removed_tables_note(["Entity", "Event", "Member"], scenario("Members join a gym."))
    assert clean["removed_tables"] == ["Entity", "Event"]
    assert "update_scenario_draft" not in clean["note"] and "no update is needed" in clean["note"]
    stale = _removed_tables_note(["Entity", "Event", "Member"], scenario("Each entity has events."))
    assert "still mentions Entity, Event" in stale["note"] and "update_scenario_draft once" in stale["note"]


def test_tools_are_withdrawn_after_two_calls_that_change_nothing(monkeypatch):
    from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    offered = []

    def respond(messages, info):
        offered.append(sorted(tool.name for tool in info.function_tools))
        step = len(offered)
        if step == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", {})])
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart("update_scenario_draft", {"patch": {}})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "Here is your draft."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="Design healthcare insurance claims for a small clinic",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    assert response.message == "Here is your draft."
    assert response.scenario is not None
    assert len(offered) == 4  # create, two empty updates, then a reply with no tools offered
    assert offered[-1] == []


def test_a_model_written_table_set_drops_starter_tables_nobody_asked_for(monkeypatch):
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel


    retail = next(t for t in DOMAIN_TEMPLATES if t["title"] == "E-commerce orders")
    schemas = {name: dict(schema) for name, schema in retail["schemas"].items()}
    schemas["Invoice"] = {
        "invoice_id": {"type": "integer", "constraints": {"primary_key": True}},
        "order_id": "foreign_key",
        "issued_on": "date",
        "__foreign_keys__": {"order_id": "Order.order_id"},
    }
    patch = {
        "title": "Online shop invoices",
        "description": "Customers, their orders and an invoice for each order.",
        "schemas": json.dumps(schemas),
        "workflow": ["Customer", "Order", "Invoice", "Payment", "Refund"],
        "sharedTables": {"Product": 50},
        "rules": ["Refund amounts cannot exceed original payment", "Invoices are issued on or after the order date"],
        "checks": [
            {"name": "refund reasons", "kind": "allowed_values", "table": "Refund", "field": "reason",
             "values": ["damaged", "late", "changed mind"]},
        ],
    }
    calls = []

    def respond(messages, info):
        calls.append(messages)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("create_scenario_draft", patch)])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"message": "Drafted."})])

    _fake_llm(monkeypatch, FunctionModel(respond))
    response = asyncio.run(compile_scenario_agent(
        prompt="An online shop with customers, orders and invoices",
        provider_selection={"agent_model": True, "id": "gemini", "model": "mock", "key": "test"},
    ))

    scenario = response.scenario
    assert scenario is not None
    assert set(scenario.schemas) == {"Customer", "Product", "Order", "Invoice"}
    assert "Payment" not in scenario.workflow and "Refund" not in scenario.workflow
    assert not any("refund" in rule.lower() or "payment" in rule.lower() for rule in scenario.rules)
    assert not any("Refund" in json.dumps(check.model_dump()) for check in scenario.checks or [])
