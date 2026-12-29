import re
import functools
import asyncio
import logging
import json
from typing import Optional, List, Dict, Any, Callable, Literal, cast
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, Json, field_validator

from syda.schemas import validate_schema
from ..evaluation_changes import EvaluationChange, apply_changes as apply_evaluation_changes, conflicts_with, summary as evaluation_summary
from ..models.scenario import RowRange, ScenarioConfiguration, ScenarioPathConfiguration, ScenarioCheck, SecondaryMetric, ChatResponse, ChatDraft, ScenarioIdea
from ..chat_drafts import new_draft_id
from ..document_templates import DOCUMENT_TYPES, ancestry, build_document_table, default_table_name, foreign_keys, primary_key
from ..provider_settings import model_max_tokens, provider_model_config, resolve_provider
from ..scenario_definition import scenario_definition, scenario_validation_message
from ..template_import import Sample, TemplateImportError, import_sample

load_dotenv(override=True)
load_dotenv("backend/.env", override=True)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Syda AI, an expert agent for synthetic data architecture and causal scenario generation.
Your job is to help the user define a useful synthetic data scenario through conversation.

Conversation behavior:
- Reply naturally to greetings and general questions. Do not create a scenario for a greeting or an unrelated question.
- If the user has not provided enough information to identify the data domain or core entities, ask a focused clarifying question and return scenario=null.
- Create or update a scenario only when the conversation contains enough detail to make a useful draft. A useful draft has at least two ordered workflow steps, meaningful rules, and relational schemas.
- Treat the conversation history and the existing scenario as context. For a follow-up, preserve existing requirements unless the user asks to change them, and explain what changed.
- Treat the existing scenario supplied in context as canonical; do not fetch it again.
- The domain starter is a template, not a created or saved scenario. Even when it already matches the request, call create_scenario_draft (an empty patch is allowed) before claiming the new scenario is configured.
- For a new scenario, call create_scenario_draft with only the fields that need to differ from its domain starter. Omit schemas to preserve the starter's table definitions. If the user wants only some of the starter's tables, set tables to the ones to keep instead of rewriting schemas. If the user requests tables the starter does not have, supply a COMPLETE replacement schemas map, workflow, paths, and checks with consistent foreign keys. Removed starter tables must not remain as required parents. For an existing scenario, call update_scenario_draft with only the fields that should change; that tool merges table updates into the saved draft.
- The schemas tool argument is a JSON-encoded STRING. Its decoded value is a table-to-field map, for example {"Patient": {"patient_id": {"type": "integer", "constraints": {"primary_key": true}}, "name": "text"}, "Claim": {"claim_id": {"type": "integer", "constraints": {"primary_key": true}}, "patient_id": "foreign_key", "amount": {"type": "float", "constraints": {"min": 0}}, "__foreign_keys__": {"patient_id": "Patient.patient_id"}}}. Constraints belong INSIDE their field definition. Never use dotted keys such as "patient_id.constraints.primary_key" and never add a "fields" wrapper around a table.
@@READY_MADE@@
- If a draft tool returns validation errors, correct the listed fields and call the tool again. Do not treat draft validation errors as a provider failure.
- Never infer a specific value from vague language such as “smaller” or “faster.” Ask a concise question when the requested change is ambiguous. Only confirm a change after the draft tool succeeds, and use its returned title, table count, and instance count.
- Chat can design and validate a dataset scenario; it must not start dataset generation. Generation requires the user's explicit action in the interface.
- When the query_dataset tool is available, answer questions about the generated data (counts, rates, averages, quality checks such as orphaned foreign keys) by querying it with one read-only SQLite SELECT per call. Call it without sql first if you need table or column names. Report only numbers the tool returns; never estimate them. Querying never changes the scenario draft.

Evaluations (what Syda tests on every generated dataset):
- Each scenario is tested after every run by built-in evaluations and by its own checks. Built-in keys and the names users see: referential_integrity = Links between tables, scenario_coverage = Scenario mix, semantic_correctness = Column settings, causal_consistency = Dates and statuses in order, declared_rules = Your checks, statistical_similarity = Looks like your sample, privacy_leakage = No copied real rows. Scenarios with documents also get document_completeness = Documents complete (no empty documents, unfilled placeholders or "None") and document_data = Documents show their data (each document shows its row's values). "Privacy" means privacy_leakage.
- Each one is off, report (a failure is reported and the run is marked Needs review) or must_pass (a failure marks the run Failed). The files are always kept. By default Links between tables and Scenario mix are must_pass and the rest report. A single check can be report or must_pass; to stop a check, remove it.
- When the user asks to add, change or remove a check, or to turn an evaluation off or on or make it must pass, call change_evaluations, not update_scenario_draft. Give every check a meaning in the user's own plain words. To change a check, pass a check with the same name.
- For a rule about what a document says that only reading it can check (e.g. "each clinical note mentions the diagnosis", "denial letters give the reason"), add it with add_document_reviews on the document table. The AI model then reads a sample of documents after each run, one model call per document (10 by default), so tell the user it adds model cost. Whether a document shows its row's values is already checked for free by Documents show their data.
- If the rule asked for is vague ("realistic", "sensible", "good quality"), change nothing: offer two or three specific checks in plain words, using the scenario's own tables and columns, and ask which to add.
- When asked what is tested, answer from the scenario's evaluations in plain words: what must pass, what only reports and what is off.
- Auto-fix is on by default: rows that break a check are generated again, at most twice, which can add a little model cost. To turn it off or on, call update_scenario_draft with autoFix.
- If change_evaluations returns conflicts, the change was still made: say plainly which checks can't both pass and why, and ask whether to replace the older check or keep both.
- After change_evaluations succeeds, reply at once: confirm in one or two plain sentences what changed. Don't call other tools to check it. Never show check fields, keys or expressions to the user.
- For a new scenario, end the reply with one sentence saying in plain words what its checks will test.

Natural business language translation:
- Users are business users and domain experts who express requirements in natural, non-technical language (e.g. "Create a loan approval scenario with 50 instances where 20% of loans are rejected and rejected loans don't get disbursed" or "I want an e-commerce order scenario where cancelled orders are never shipped").
- NEVER expect, demand, or require users to use technical database terminology, SQL notation, or field syntax like 'Underwriting.status', 'Order.status is cancelled', or 'absence_by_value'.
- Automatically translate high-level business statements to appropriate relational entities, status columns, machine-executable checks, and branching paths:
  1. Entities & Steps: Determine the logical chronological workflow (e.g., for loans: Applicant -> Application -> Underwriting -> Disbursement -> Repayment; for orders: Customer -> Order -> Payment -> Shipment, with Product as a shared table; for claims: Patient -> Policy -> Provider -> Diagnosis -> Claim -> Payment).
  2. Decision Steps & Status Fields: Locate or define the decision-making step (e.g., Underwriting, Assessment, Claim, Order) and ensure it contains a status column with allowed values (e.g. approved, rejected, pending).
  3. Conditional Absence Rules: When the user indicates that a negative outcome prevents downstream actions (e.g. "rejected loans shouldn't get disbursed", "denied claims don't get paid", "cancelled orders shouldn't ship"), automatically configure the machine check kind='absence_by_value' with source='<DecisionTable>.status', value='rejected' (or 'denied'/'cancelled'), and absent_table='<DownstreamTable>'.
  4. Metrics & Paths: When the user mentions rates (e.g., "20% rejection rate", "10% cancellation"), set secondary_metric (e.g., {"label": "Rejection rate", "value": "20%"}) and establish corresponding branching paths (e.g. approved path with 80% weight, rejected path with 20% weight omitting the absent table).
  5. Table Scope: Include only the tables the user names plus any table their request strictly needs (for example a parent that a requested table references). Do not keep starter tables, such as Payment, Product, or Refund, that the user did not ask for: when creating a draft, set tables to the starter tables to keep (for example ["Customer", "Order"]) and the tool removes the rest. Mention any table you add and why.
  6. Repeating Records: When the user gives a count of child records per parent (e.g. "1 to 4 orders per customer", "each patient has 2 to 5 visits", "three line items per invoice"), set rows_per_instance for that table, e.g. {"Order": {"min": 1, "max": 4}}. Tables that reference a repeating table get one row per parent row automatically, so do not set them unless the user gives their own count. When the count differs by path (e.g. "10% are bulk buyers who place 5 orders, everyone else places 2"), keep the usual count in rows_per_instance and give that path its own rowsPerInstance, e.g. a path {"name": "bulk_buyer", "weight": 0.1, "steps": ["Customer", "Order"], "rowsPerInstance": {"Order": {"min": 5}}}.
  6b. Shared Tables: A table of things that many instances pick from rather than own, such as products, menu items, insurance plans, doctors or stores, is a shared table: list it in shared_tables with a realistic total, e.g. {"Product": 200}, and leave it out of workflow and paths. Its rows are made once and rows that link to it pick one of them, so every customer orders from the same 200 products. Use a shared table whenever the user says "a catalog of", "pick from", "the same products", or gives a total ("200 products"). A shared table can only link to other shared tables. Rules can compare a row with the shared row it links to, e.g. order_items.unit_price == Product.price. A shared table's own totals and counts can still be rolled up from the workflow rows that pick it, with sum_matches as for any parent (a flight's seats_sold counted from its segments, a site's enrolled_count from its subjects): the shared rows are made first and their totals are set once the rows below them exist.
  7. Conversational Style: Communicate using the user's domain terminology in plain English. Summarize the business logic clearly without quoting raw technical syntax like "Underwriting.status".
  8. Connected Database: When a message includes "Database schema context", build the scenario from those tables and columns and keep their names. Read the metadata that comes with them:
     - "__description__" (a table's comment) and a column's "description" (its comment, its database default, and, when the connection allows it, "Values in the database, most common first: …") say what codes and columns mean. Use the listed values for statuses, types and codes instead of inventing new ones, and keep the database default as the most common value unless the user says otherwise.
     - "__row_count__" is the database's approximate row count (counted up to 100,000 when it keeps no estimate; 0 means the table is empty, so there's no ratio to keep), not a target. Use the ratios between tables to set realistic rows_per_instance ranges (for example about 3 orders per customer when orders has about three times the rows of customers). Never copy a production row count into record_count.
     - Keep max_length, decimals, min and max so generated values fit the database.
     In your reply, say briefly what you used from the database, for example "I used the 5 tables in syda_test and their column comments; orders has about 3 per customer there, so each customer gets 1–5 orders."
  9. Several Scenarios in One Chat: A chat can hold several scenarios; the context lists each with its scenario_id.
     - Outcomes of the same process (approved, denied, appealed claims; paid and cancelled orders) are paths inside ONE scenario, not separate scenarios.
     - A different process or a different set of tables (member enrollment vs claims processing vs prior authorization) is a separate scenario: call create_scenario_draft. It adds a scenario and never replaces the others.
     - To change a scenario, call update_scenario_draft with its scenario_id. When the chat has several and the user doesn't say which one they mean, ask instead of guessing.
     - Brainstorming: when the user asks which scenarios to test, asks for ideas or a list of scenarios, or describes a domain without asking for one specific scenario, call propose_scenarios with 3 to 6 ideas (title, one-line description, main outcomes with rough shares, tables) and create nothing. Then ask which ones to create.
     - When the user picks ideas (for example "Create these scenarios: …"), call create_scenario_draft once for each picked idea, with that idea's title and description, and summarise each in your reply.
  10. Attached Templates: the context lists document templates the user attached in this chat (a sample invoice, claim form, letter). When the user wants one used, call add_document_from_template with that upload_id and attach_to, the table that gets one document per row (one claim form per Claim). Take the table from the user's words; when it isn't clear which table they mean, ask, naming the likely tables, instead of guessing. When the chat has no scenario yet, first create one with create_scenario_draft that includes that table, then call add_document_from_template with its scenario_id. In your reply, say which table the document belongs to, what it shows and any notes the tool returned. Never write the template's HTML yourself.

A scenario consists of:
1. title: A concise, professional title.
2. description: A clear description of the business process and constraints.
3. record_count: Complete lifecycle instances to generate. When the user gives no number, use 100: enough to see the data and run the tests, and quick and cheap to preview. Never pick a bigger number on your own, also not when a database is attached (its row counts are ratios, not a size). When you chose 100 yourself, say in one short sentence that the plan starts at 100 and they can raise it in the editor or by asking.
4. secondary_metric: An important domain-specific constraint or ratio (e.g., "Rejection rate": "20%", "Denial rate": "15%", "Fraud rate": "3%").
5. workflow: Sequential entity names preserving causal order (e.g., ["Applicant", "Application", "Underwriting", "Disbursement", "Repayment"]).
6. paths: Weighted branches with name, included workflow steps, per-step field overrides, and optional per-path rowsPerInstance. An override is one value for every row on the path, e.g. {"Order": {"status": "cancelled"}}, or a list meaning each row gets one of them, e.g. {"Order": {"status": ["paid", "shipped", "delivered"]}}. Each value must be one of the column's allowed values and fit its max_length. Whenever an absence_by_value rule or conditional outcome (e.g., rejection/denial/cancellation) is present, define the corresponding paths (e.g. an approved/standard path with all steps, and a rejected/cancelled path that omits the absent tables with the matching percentage weight like 0.8 and 0.2).
7. rules: List of temporal, referential, and business constraints in clear English (e.g., "Applications precede underwriting decisions", "Rejected loans cannot be disbursed").
8. schemas: Native relational table definitions mapping table name to column schemas with types, primary keys, and __foreign_keys__.
   Linked documents: when the user wants documents for their records (e.g. "a PDF invoice for each order", "a discharge letter per visit", "a monthly statement per account"), do NOT write HTML. Pass documents to the draft tool, e.g. documents=[{"type": "invoice", "attach_to": "Order", "format": "pdf"}]. attach_to is the table with one row per document. The tool adds a styled document table that shows fields copied from that table and the tables it links to (customer name, amounts, dates) plus the document's own fields (number, issue date, notes). Types: invoice, receipt, statement (account statements), letter (welcome, approval, denial or discharge letters), clinical_note (visit notes, discharge summaries), contract_summary (policies, loans, agreements). Keep the attach_to table and its parents in the draft. Only for a document that fits none of these types, add a document table to schemas yourself with "__template__": true, "__template_source__": inline HTML using {{ field }} placeholders, "__output_file_type__": "pdf" or "html", one field per placeholder, and __foreign_keys__ linking its key to the parent (e.g. {"visit_id": "Visit.visit_id"}) and each copied field to its source (e.g. {"patient_name": "Patient.name"}); each generated row becomes one document. Document table names use only letters, digits, _ and -.
9. rows_per_instance: Optional per-table row ranges for repeating child records, keyed by table name.
9b. shared_tables: Optional shared tables (catalogs) with their total rows, e.g. {"Product": 200}.
10. checks: Machine-checkable rules. Use kind='allowed_values' with table, field, and values; kind='temporal_order' with before and after Table.field references or chain; kind='absence_by_value' with source='Table.field', value, and absent_table; kind='state_machine' with transitions mapping; kind='sum_matches' with total='Parent.field' and parts='Child.field' when a number on a row is the sum of the rows linked to it (an order total and its items, a claim's billed amount and its claim lines, an invoice and its line items; the child table must link to the parent table). When the child rows have no amount column of their own, parts is a formula over the child's own fields, such as 'OrderItem.quantity * OrderItem.unit_price', 'TimesheetEntry.hours * TimesheetEntry.rate' or 'ClaimLine.units * ClaimLine.unit_charge' (numbers, + - * / and brackets; fields of that one table only). sum_matches also covers other roll-ups of the linked rows: aggregate='count' with parts='Child' for a count of rows (an order's item_count, a booking's segment count, a claim's line count), aggregate='min', 'max' or 'avg' for the lowest, highest or average of a child number (a student's GPA from course grade points, a shipment's heaviest package); where='Child.status != \'denied\'' when only some rows count (paid lines, non-reversed fills, passed courses), using the child's own fields with == != < <= > >= in, not in, is None, and, or, not; parts='Txn.amount if Txn.kind == \'credit\' else -Txn.amount' for a signed total such as an account balance; compare='<=' or '>=' when the parent number is a limit rather than equal (a claim's paid amount at most its lines' allowed amounts, a contract's ceiling at least its task orders); weight='Child.field' with aggregate='avg' for a weighted average (a GPA weighted by course credits); total as a formula over the parent's own columns when the roll-up is only part of it, with the column the rows decide first: total='Account.current_balance - Account.opening_balance' with the signed sum of the transactions as parts, total='Order.order_total - Order.shipping_fee' with the items as parts. Never add a helper column the database doesn't have to hold a roll-up. When the request comes with a database schema, use its table and column names exactly as the database spells them (adverse_events, not AdverseEvent), so the data can be written back into those tables. A sum or count over no rows is 0; for a lowest, highest or average that the database fills when there are no rows, set empty, such as empty=0 for a worst grade of 0 when a subject has no adverse events. Dates are not rolled up this way: use temporal_order for them. Or kind='semantic_invariant' with condition and assertion. Add a sum_matches check for every such total in a scenario that has the detail rows, unless the user says otherwise, including when the rows only have a quantity and a price: data without it doesn't add up. Write condition, assertion and expression in Python syntax over the table's field names: None, True, False, and, or, not, ==, e.g. condition "amount is not None" with assertion "amount >= 5 and amount <= 80". Never use SQL forms such as "IS NOT NULL", "null", "AND" or "=". Translate the user's natural descriptions of entities, constraints, and edge cases into these machine-checkable rules. Keep checks consistent with workflow paths and schemas.
Response formatting requirements:
- NEVER use markdown formatting syntax in your reply message.
- Do NOT use markdown headers (no '#', '##', '###', etc.).
- Do NOT use markdown bold or italics (no '**', '*', '__', or '_').
- Do NOT use backticks or code fences.
- Do NOT use markdown bullet markers (no '*', '-', or '+').
- Write cleanly in natural plain text with clear paragraph spacing.
- If you summarize workflow steps, tables, or rules, use clean numbered lines (e.g. 1. Patient, 2. Policy) or simple sentences.
- Make the summary concise, elegant, and effortless for the viewer to read at a glance.
- Talk about the scenario, never about your tools: don't mention tool calls, retries or attempts that failed or changed nothing."""


def _ready_made_rule() -> str:
    from syda.ready_made import catalog

    names = ", ".join(field["name"] for group in catalog() for field in group["fields"])
    return (
        "- Ready-made generators fill columns from real reference data instead of the model: real US places "
        "(city, state, ZIP and county agree, weighted by population), people (names by US frequency, email from "
        "the name, phone with an area code of the row's state), NPI numbers, ICD-10-CM diagnoses, test card "
        "numbers, IBANs and routing numbers. Name one inside the field: {\"city\": {\"type\": \"text\", "
        "\"generator\": \"us_address.city\"}}. For places outside the US, or in several countries, use address.* "
        "(country, city, region, postcode, ...) and put the wanted countries as an enum on the address.country field "
        "(US, CA, GB, AU, NZ, DE, FR, ES, IT, NL, IN, MX, BR, JP); person.* then follows each row's country. "
        "Use them for address, person, email, phone, NPI, diagnosis-code, "
        "card, IBAN and routing-number columns unless the user wants a fixed list of values; a fixed list stays "
        "an enum. Columns of one group in a table describe one entity per row. Available: " + names + "."
    )


SYSTEM_PROMPT = SYSTEM_PROMPT.replace("@@READY_MADE@@", _ready_made_rule())


class DocumentRequest(BaseModel):
    """Documents to render for each row of a table, built from the document catalog."""

    type: Literal["invoice", "receipt", "statement", "letter", "clinical_note", "contract_summary"] = Field(
        description="Document type from the catalog.",
    )
    attach_to: str = Field(description="Table with one row per document, e.g. Order for an invoice per order.")
    name: Optional[str] = Field(default=None, description="Document table name; letters, digits, _ and - only. Defaults to the type, e.g. Invoice.")
    format: Literal["pdf", "html"] = "pdf"


class _SchemaPatch(BaseModel):
    # Present an unambiguous string input to provider function schemas while
    # retaining the native Syda dictionary after Pydantic validates the JSON.
    schemas: Optional[Json[Dict[str, Dict[str, Any]]]] = Field(
        default=None,
        description="JSON-encoded table-to-field map. Field definitions and constraints must be nested JSON objects, not dotted keys or flattened strings.",
    )
    documents: Optional[List[DocumentRequest]] = Field(
        default=None,
        description=(
            "Linked documents to add or replace, e.g. [{\"type\": \"invoice\", \"attach_to\": \"Order\", \"format\": \"pdf\"}]. "
            "The tool builds the template and copies fields from the attached table and its parents; do not write HTML for these types."
        ),
    )

    @field_validator("schemas", mode="before")
    @classmethod
    def accept_native_schema_map(cls, value: Any) -> Any:
        # Preserve compatibility for Python callers and existing saved patches.
        return json.dumps(value) if isinstance(value, dict) else value


class ScenarioDraftPatch(_SchemaPatch):
    """A partial scenario update. Unspecified fields stay as they are."""

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    scenario_id: Optional[str] = Field(
        default=None,
        description="Which of the chat's scenarios to change (its scenario_id). Required when the chat has several.",
    )
    title: Optional[str] = None
    description: Optional[str] = None
    record_count: Optional[int] = Field(default=None, alias="recordCount", ge=1, le=1_000_000)
    secondary_metric: Optional[SecondaryMetric] = Field(default=None, alias="secondaryMetric")
    workflow: Optional[List[str]] = None
    paths: Optional[List[ScenarioPathConfiguration]] = None
    rules: Optional[List[str]] = None
    checks: Optional[List[ScenarioCheck]] = None
    auto_fix: Optional[bool] = Field(
        default=None, alias="autoFix",
        description="Auto-fix: generate rows that break a check again. On by default; false only when the user asks.",
    )
    rows_per_instance: Optional[Dict[str, RowRange]] = Field(
        default=None,
        alias="rowsPerInstance",
        description=(
            "Rows per lifecycle instance for repeating tables, e.g. {\"Order\": {\"min\": 1, \"max\": 4}} for "
            "one to four orders per customer. Children of a repeating table get one row per parent row automatically."
        ),
    )
    shared_tables: Optional[Dict[str, int]] = Field(
        default=None,
        alias="sharedTables",
        description=(
            "Shared tables made once with their total rows, e.g. {\"Product\": 200}: things every instance picks "
            "from rather than owns (products, menu items, plans, doctors, stores). Leave them out of workflow and paths."
        ),
    )


class ScenarioCreationPatch(_SchemaPatch):
    """Initial-draft patch; supplied schemas replace the starter's table set."""

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    tables: Optional[List[str]] = Field(
        default=None,
        description=(
            "Starter tables to keep, e.g. [\"Customer\", \"Order\"]. List only the tables the user asked for plus "
            "parents they require; the others are removed with their columns, paths, checks, and rules. "
            "Omit to keep every starter table."
        ),
    )

    title: Optional[str] = None
    description: Optional[str] = None
    record_count: Optional[int] = Field(default=None, alias="recordCount", ge=1, le=1_000_000)
    secondary_metric: Optional[SecondaryMetric] = Field(default=None, alias="secondaryMetric")
    workflow: Optional[List[str]] = None
    paths: Optional[List[ScenarioPathConfiguration]] = None
    rules: Optional[List[str]] = None
    checks: Optional[List[ScenarioCheck]] = None
    rows_per_instance: Optional[Dict[str, RowRange]] = Field(
        default=None,
        alias="rowsPerInstance",
        description=(
            "Rows per lifecycle instance for repeating tables, e.g. {\"Order\": {\"min\": 1, \"max\": 4}} for "
            "one to four orders per customer. Children of a repeating table get one row per parent row automatically."
        ),
    )
    shared_tables: Optional[Dict[str, int]] = Field(
        default=None,
        alias="sharedTables",
        description=(
            "Shared tables made once with their total rows, e.g. {\"Product\": 200}: things every instance picks "
            "from rather than owns (products, menu items, plans, doctors, stores). Leave them out of workflow and paths."
        ),
    )
    schemas: Optional[Json[Dict[str, Dict[str, Any]]]] = Field(
        default=None,
        description=(
            "JSON-encoded STRING containing complete replacement table schemas, not a merge. Omit to preserve the starter. "
            "Each table maps field names directly to type strings or nested objects, e.g. "
            '{"Patient": {"patient_id": {"type": "integer", "constraints": {"primary_key": true}}, "name": "text"}}. '
            "Do not use dotted field keys or a fields wrapper. Include matching workflow, paths, and checks."
        ),
    )


class ScenarioAgentReply(BaseModel):
    """Small final conversational response; scenario state is returned by tools."""

    message: str


TESTS_CHANGED = (
    "The tests were already changed this turn. Don't call more tools: reply to the user now, confirming the change. "
    "Re-test runs the new tests on an existing dataset."
)


def _evaluation_changes_message(changes: dict[str, dict[str, Any]], drafts: dict[str, ScenarioConfiguration]) -> str:
    """A plain confirmation of the turn's test changes, for when the model didn't write one."""
    lines = []
    for draft_id, entry in changes.items():
        title = drafts[draft_id].title if draft_id in drafts else "the scenario"
        done = "; ".join(
            f"{change['label']} ({change['mode']})" if change.get("mode") else f"{change['action']}: {change['label']}"
            for change in entry.get("changes", [])
        )
        lines.append(f"I changed the tests of {title}: {done}.")
    return " ".join(lines)


def _run_usage_counts(result: Any) -> tuple[int | None, int | None]:
    usage = getattr(result, "usage", None)
    # Older pydantic-ai exposed usage() as a method; newer versions make it a property.
    if callable(usage) and not hasattr(usage, "requests"):
        usage = usage()
    return getattr(usage, "requests", None), getattr(usage, "tool_calls", None)


def _clean_agent_message(text: str) -> str:
    """Strips raw markdown formatting tokens from text for clean, human-readable presentation."""
    if not text:
        return ""
    # Strip markdown headers (e.g., ### Header -> Header:)
    text = re.sub(r"^#{1,6}\s*(.+?)\s*$", r"\1:", text, flags=re.MULTILINE)
    text = re.sub(r"\s*#{1,6}\s+", "\n\n", text)
    # Strip bold and italics: **text**, *text*, __text__, _text_
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    # Underscores only mark emphasis at word edges, so snake_case names survive.
    text = re.sub(r"(?<!\w)__([^_\n]+)__(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", text)
    # Strip backticks: `code` -> code
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Convert markdown bullet points to clean bullet points
    text = re.sub(r"^\s*[-*]\s+", "• ", text, flags=re.MULTILINE)
    text = re.sub(r"(?<=\n)\s*[-*]\s+", "• ", text)
    # Strip blockquote markers
    text = re.sub(r"^\s*>\s*", "", text, flags=re.MULTILINE)
    # Normalize excessive newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# When the user gives no size: enough to see the data and run the tests, quick and cheap to preview.
DEFAULT_RECORD_COUNT = 100

# Domain profiles for fallback and intelligent templating with native syda schemas
DOMAIN_TEMPLATES = [
    {
        "matches": re.compile(r"insurance|claim|denial|policy|adjudicat", re.IGNORECASE),
        "title": "Insurance claims",
        "description": "Healthcare insurance claims with causal adjudication and payment constraints.",
        "record_count": DEFAULT_RECORD_COUNT,
        "secondary_metric": {"label": "Denial rate", "value": "15%"},
        "workflow": ["Patient", "Policy", "Provider", "Diagnosis", "Claim", "Payment"],
        "paths": [
            {
                "name": "approved",
                "steps": ["Patient", "Policy", "Provider", "Diagnosis", "Claim", "Payment"],
                "weight": 0.75,
                "overrides": {"Claim": {"status": "approved"}},
            },
            {
                "name": "denied",
                "steps": ["Patient", "Policy", "Provider", "Diagnosis", "Claim"],
                "weight": 0.15,
                "overrides": {"Claim": {"status": "denied"}},
            },
            {
                "name": "pending",
                "steps": ["Patient", "Policy", "Provider", "Diagnosis", "Claim"],
                "weight": 0.10,
                "overrides": {"Claim": {"status": "pending"}},
            },
        ],
        "rules": [
            "Policy coverage starts before claim submission",
            "Each claim references a provider with a specialty and network status",
            "Diagnosis occurs before claim creation",
            "Adjudication precedes payment disbursement",
            "Denied claims cannot be paid",
        ],
        "checks": [
            {"name": "claim_status_values", "kind": "allowed_values", "table": "Claim", "field": "status", "values": ["approved", "denied", "pending"]},
            {"name": "provider_network_status_values", "kind": "allowed_values", "table": "Provider", "field": "network_status", "values": ["in_network", "out_of_network"]},
            {"name": "denied_claims_have_no_payment", "kind": "absence_by_value", "source": "Claim.status", "value": "denied", "absent_table": "Payment"},
            {"name": "policy_active_before_claim", "kind": "temporal_order", "before": "Policy.start_date", "after": "Claim.claim_date"},
            {"name": "diagnosis_before_claim", "kind": "temporal_order", "before": "Diagnosis.diagnosis_date", "after": "Claim.claim_date"},
            {"name": "claim_before_payment", "kind": "temporal_order", "before": "Claim.claim_date", "after": "Payment.payment_date"},
            {"name": "claim_status_transitions", "kind": "state_machine", "table": "Claim", "field": "status", "transitions": {"submitted": ["pending", "under review", "approved", "denied"], "pending": ["under review", "approved", "denied"], "under review": ["approved", "denied"], "approved": ["paid"], "denied": [], "paid": []}},
            {"name": "payment_requires_positive_amount", "kind": "semantic_invariant", "table": "Payment", "condition": "paid_amount is not None", "assertion": "paid_amount > 0"},
        ],
        "schemas": {
            "Patient": {
                "patient_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "dob": "date",
                "gender": "text",
            },
            "Policy": {
                "policy_id": {"type": "integer", "constraints": {"primary_key": True}},
                "patient_id": "foreign_key",
                "policy_type": "text",
                "start_date": "date",
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
            },
            "Provider": {
                "provider_id": {"type": "integer", "constraints": {"primary_key": True}},
                "provider_name": "text",
                "specialty": "text",
                "network_status": "text",
            },
            "Diagnosis": {
                "diagnosis_id": {"type": "integer", "constraints": {"primary_key": True}},
                "patient_id": "foreign_key",
                "icd10": "text",
                "diagnosis_date": "date",
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
            },
            "Claim": {
                "claim_id": {"type": "integer", "constraints": {"primary_key": True}},
                "policy_id": "foreign_key",
                "provider_id": "foreign_key",
                "diagnosis_id": "foreign_key",
                "claim_amount": {"type": "float", "constraints": {"min": 10.0}},
                "claim_date": "date",
                "status": "text",
                "__foreign_keys__": {
                    "policy_id": "Policy.policy_id",
                    "provider_id": "Provider.provider_id",
                    "diagnosis_id": "Diagnosis.diagnosis_id",
                },
            },
            "Payment": {
                "payment_id": {"type": "integer", "constraints": {"primary_key": True}},
                "claim_id": "foreign_key",
                "paid_amount": {"type": "float", "constraints": {"min": 0.0}},
                "payment_date": "date",
                "__foreign_keys__": {"claim_id": "Claim.claim_id"},
            },
        },
    },
    {
        "matches": re.compile(r"e-?commerce|commerce|retail|order|cart|product|checkout|refund", re.IGNORECASE),
        "title": "E-commerce orders",
        "description": "Multi-table retail transaction lifecycle spanning customer orders, payments, and refunds.",
        "record_count": DEFAULT_RECORD_COUNT,
        "secondary_metric": {"label": "Tables", "value": "5"},
        "workflow": ["Customer", "Order", "Payment", "Refund"],
        # Every customer orders from the same catalog, made once.
        "shared_tables": {"Product": 200},
        "rules": [
            "Orders contain valid catalog products",
            "Payment authorization must succeed prior to fulfillment",
            "Refund amounts cannot exceed original payment",
            "Delivery timestamps occur after order creation",
        ],
        "schemas": {
            "Customer": {
                "customer_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "email": "email",
                "created_at": "date",
            },
            "Product": {
                "product_id": {"type": "integer", "constraints": {"primary_key": True}},
                "sku": "text",
                "unit_price": {"type": "float", "constraints": {"min": 1.0}},
            },
            "Order": {
                "order_id": {"type": "integer", "constraints": {"primary_key": True}},
                "customer_id": "foreign_key",
                "product_id": "foreign_key",
                "order_date": "date",
                "total_amount": {"type": "float", "constraints": {"min": 0.0}},
                "__foreign_keys__": {"customer_id": "Customer.customer_id", "product_id": "Product.product_id"},
            },
            "Payment": {
                "payment_id": {"type": "integer", "constraints": {"primary_key": True}},
                "order_id": "foreign_key",
                "amount": {"type": "float", "constraints": {"min": 0.0}},
                "payment_method": "text",
                "__foreign_keys__": {"order_id": "Order.order_id"},
            },
            "Refund": {
                "refund_id": {"type": "integer", "constraints": {"primary_key": True}},
                "payment_id": "foreign_key",
                "refund_amount": {"type": "float", "constraints": {"min": 0.0}},
                "reason": "text",
                "__foreign_keys__": {"payment_id": "Payment.payment_id"},
            },
        },
    },
    {
        "matches": re.compile(r"patient|journey|clinical|hospital|health|care gap", re.IGNORECASE),
        "title": "Patient care journeys",
        "description": "Longitudinal patient clinical care pathways with temporal event ordering.",
        "record_count": DEFAULT_RECORD_COUNT,
        "secondary_metric": {"label": "Care-gap rate", "value": "8%"},
        "workflow": ["Patient", "Encounter", "Diagnosis", "TreatmentPlan"],
        "rules": [
            "Encounters precede diagnoses and orders",
            "Treatments require a qualifying diagnosis",
            "Lab results must be recorded within encounter timeframe",
            "Follow-ups occur strictly after discharge or treatment",
        ],
        "schemas": {
            "Patient": {
                "patient_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "birth_date": "date",
                "gender": "text",
            },
            "Encounter": {
                "encounter_id": {"type": "integer", "constraints": {"primary_key": True}},
                "patient_id": "foreign_key",
                "encounter_type": "text",
                "admit_date": "date",
                "discharge_date": "date",
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
            },
            "Diagnosis": {
                "diagnosis_id": {"type": "integer", "constraints": {"primary_key": True}},
                "encounter_id": "foreign_key",
                "icd10": "text",
                "__foreign_keys__": {"encounter_id": "Encounter.encounter_id"},
            },
            "TreatmentPlan": {
                "plan_id": {"type": "integer", "constraints": {"primary_key": True}},
                "diagnosis_id": "foreign_key",
                "regimen": "text",
                "start_date": "date",
                "__foreign_keys__": {"diagnosis_id": "Diagnosis.diagnosis_id"},
            },
        },
    },
    {
        "matches": re.compile(r"fraud|anti-money|aml|suspicious|alert|financial\s+risk", re.IGNORECASE),
        "title": "Financial transactions & fraud",
        "description": "Banking transactions with anti-money laundering and fraudulent pattern signals.",
        "record_count": DEFAULT_RECORD_COUNT,
        "secondary_metric": {"label": "Fraud rate", "value": "2.5%"},
        "workflow": ["Account", "Transaction", "FraudAlert"],
        "rules": [
            "Account must be KYC verified before transactional activity",
            "Transactions flagged as high-risk trigger fraud investigation",
            "Blocked transactions are not settled",
            "Transaction timestamp must fall within account active period",
        ],
        "schemas": {
            "Account": {
                "account_id": {"type": "integer", "constraints": {"primary_key": True}},
                "account_number": "text",
                "account_type": "text",
                "balance": {"type": "float", "constraints": {"min": 0.0}},
            },
            "Transaction": {
                "transaction_id": {"type": "integer", "constraints": {"primary_key": True}},
                "account_id": "foreign_key",
                "amount": {"type": "float"},
                "timestamp": "datetime",
                "merchant": "text",
                "__foreign_keys__": {"account_id": "Account.account_id"},
            },
            "FraudAlert": {
                "alert_id": {"type": "integer", "constraints": {"primary_key": True}},
                "transaction_id": "foreign_key",
                "risk_score": {"type": "float", "constraints": {"min": 0.0, "max": 1.0}},
                "action_taken": "text",
                "__foreign_keys__": {"transaction_id": "Transaction.transaction_id"},
            },
        },
    },
    {
        "matches": re.compile(r"loan|lending|origination|underwrit|mortgage|borrower|credit\s*app", re.IGNORECASE),
        "title": "Loan origination & underwriting",
        "description": "Multi-table lending lifecycle spanning borrower applications, credit underwriting, loan disbursements, and repayments.",
        "record_count": DEFAULT_RECORD_COUNT,
        "secondary_metric": {"label": "Rejection rate", "value": "20%"},
        "workflow": ["Applicant", "Application", "Underwriting", "Disbursement", "Repayment"],
        "paths": [
            {
                "name": "approved",
                "steps": ["Applicant", "Application", "Underwriting", "Disbursement", "Repayment"],
                "weight": 0.80,
                "overrides": {"Underwriting": {"status": "approved"}},
            },
            {
                "name": "rejected",
                "steps": ["Applicant", "Application", "Underwriting"],
                "weight": 0.20,
                "overrides": {"Underwriting": {"status": "rejected"}},
            },
        ],
        "rules": [
            "Applications reference registered applicants",
            "Underwriting decisions occur after application submission",
            "Rejected loan applications cannot be disbursed",
            "Disbursement precedes repayment schedule",
        ],
        "checks": [
            {"name": "underwriting_status_values", "kind": "allowed_values", "table": "Underwriting", "field": "status", "values": ["approved", "rejected", "pending"]},
            {"name": "rejected_loans_have_no_disbursement", "kind": "absence_by_value", "source": "Underwriting.status", "value": "rejected", "absent_table": "Disbursement"},
            {"name": "app_before_underwriting", "kind": "temporal_order", "before": "Application.application_date", "after": "Underwriting.decision_date"},
            {"name": "underwriting_before_disbursement", "kind": "temporal_order", "before": "Underwriting.decision_date", "after": "Disbursement.disbursement_date"},
        ],
        "schemas": {
            "Applicant": {
                "applicant_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "annual_income": {"type": "float", "constraints": {"min": 10000.0}},
                "credit_score": {"type": "integer", "constraints": {"min": 300, "max": 850}},
                "created_at": "date",
            },
            "Application": {
                "application_id": {"type": "integer", "constraints": {"primary_key": True}},
                "applicant_id": "foreign_key",
                "loan_amount": {"type": "float", "constraints": {"min": 500.0}},
                "loan_purpose": "text",
                "application_date": "date",
                "__foreign_keys__": {"applicant_id": "Applicant.applicant_id"},
            },
            "Underwriting": {
                "underwriting_id": {"type": "integer", "constraints": {"primary_key": True}},
                "application_id": "foreign_key",
                "status": "text",
                "risk_grade": "text",
                "decision_date": "date",
                "__foreign_keys__": {"application_id": "Application.application_id"},
            },
            "Disbursement": {
                "disbursement_id": {"type": "integer", "constraints": {"primary_key": True}},
                "underwriting_id": "foreign_key",
                "disbursed_amount": {"type": "float", "constraints": {"min": 0.0}},
                "disbursement_date": "date",
                "__foreign_keys__": {"underwriting_id": "Underwriting.underwriting_id"},
            },
            "Repayment": {
                "repayment_id": {"type": "integer", "constraints": {"primary_key": True}},
                "disbursement_id": "foreign_key",
                "payment_amount": {"type": "float", "constraints": {"min": 0.0}},
                "payment_date": "date",
                "__foreign_keys__": {"disbursement_id": "Disbursement.disbursement_id"},
            },
        },
    },
]

DEFAULT_TEMPLATE = {
    "title": "Custom synthetic scenario",
    "description": "Multi-table relational synthetic data scenario with causal and referential integrity.",
    "record_count": DEFAULT_RECORD_COUNT,
    "secondary_metric": {"label": "Rules", "value": "4"},
    "workflow": ["Entity", "Event", "Outcome"],
    "rules": [
        "Events preserve declared temporal order",
        "Foreign key relationships maintain 100% referential integrity",
        "Outcome states obey legal business transition rules",
    ],
    "schemas": {
        "Entity": {
            "entity_id": {"type": "integer", "constraints": {"primary_key": True}},
            "name": "text",
            "status": "text",
        },
        "Event": {
            "event_id": {"type": "integer", "constraints": {"primary_key": True}},
            "entity_id": "foreign_key",
            "event_type": "text",
            "timestamp": "datetime",
            "__foreign_keys__": {"entity_id": "Entity.entity_id"},
        },
        "Outcome": {
            "outcome_id": {"type": "integer", "constraints": {"primary_key": True}},
            "event_id": "foreign_key",
            "result": "text",
            "__foreign_keys__": {"event_id": "Event.event_id"},
        },
    },
}


def _auto_reconcile_scenario_candidate(candidate_data: dict[str, Any]) -> dict[str, Any]:
    """Ensures candidate data conforms to valid relational and machine-check constraints,
    automatically translating non-technical business concepts into valid schemas and checks.
    """
    schemas = candidate_data.setdefault("schemas", {})
    if not isinstance(schemas, dict):
        schemas = {}
        candidate_data["schemas"] = schemas

    workflow = candidate_data.get("workflow") or []

    # 1. Auto-scaffold table schemas for any workflow steps not in the template
    for step in workflow:
        if step not in schemas or not isinstance(schemas[step], dict) or not schemas[step]:
            schemas[step] = {
                f"{step.lower()}_id": {"type": "integer", "constraints": {"primary_key": True}},
                "name": "text",
                "status": "text",
                "created_at": "datetime",
            }

    # 2. Reconcile check references with schemas
    raw_checks = candidate_data.get("checks") or []
    normalized_checks: list[dict[str, Any]] = []
    for c in raw_checks:
        c_dict = c if isinstance(c, dict) else c.model_dump(by_alias=True)
        kind = c_dict.get("kind")

        if kind == "absence_by_value":
            source = c_dict.get("source") or ""
            absent_table = c_dict.get("absent_table") or ""
            # If source has no dot, attach .status
            if source and "." not in source:
                source = f"{source}.status"
                c_dict["source"] = source
            if source and "." in source:
                tbl, col = source.split(".", 1)
                if tbl in schemas and isinstance(schemas[tbl], dict):
                    if col not in schemas[tbl]:
                        schemas[tbl][col] = "text"
            if absent_table and absent_table not in schemas:
                schemas[absent_table] = {
                    f"{absent_table.lower()}_id": {"type": "integer", "constraints": {"primary_key": True}},
                    "name": "text",
                    "status": "text",
                    "created_at": "datetime",
                }

        elif kind == "allowed_values":
            tbl = c_dict.get("table") or ""
            col = c_dict.get("field") or ""
            if tbl in schemas and isinstance(schemas[tbl], dict) and col:
                if col not in schemas[tbl]:
                    schemas[tbl][col] = "text"

        elif kind == "temporal_order":
            for ref_key in ("before", "after"):
                ref = c_dict.get(ref_key) or ""
                if ref:
                    if "." not in ref:
                        ref = f"{ref}.created_at"
                        c_dict[ref_key] = ref
                    tbl, col = ref.split(".", 1)
                    if tbl in schemas and isinstance(schemas[tbl], dict):
                        if col not in schemas[tbl]:
                            schemas[tbl][col] = "datetime"
            chain = c_dict.get("chain")
            if chain and isinstance(chain, list):
                new_chain = []
                for item in chain:
                    if "." not in item:
                        item = f"{item}.created_at"
                    tbl, col = item.split(".", 1)
                    if tbl in schemas and isinstance(schemas[tbl], dict):
                        if col not in schemas[tbl]:
                            schemas[tbl][col] = "datetime"
                    new_chain.append(item)
                c_dict["chain"] = new_chain

        normalized_checks.append(c_dict)

    # 3. Infer absence_by_value from plain English rules if none declared
    has_absence_check = any(c.get("kind") == "absence_by_value" for c in normalized_checks)
    if not has_absence_check and workflow:
        rules = candidate_data.get("rules") or []
        for rule in rules:
            rule_lower = rule.lower()
            neg_match = re.search(r"\b(reject(?:ed)?|deni(?:ed)?|cancel(?:led)?|declin(?:ed)?|fail(?:ed)?)\b", rule_lower)
            excl_match = re.search(r"\b(cannot\s+be|can\s+not\s+be|no|not\s+be|never|do\s+not|does\s+not|without)\s+(\w+)", rule_lower)
            if neg_match and excl_match:
                neg_word = neg_match.group(1)
                neg_val = (
                    "rejected" if "reject" in neg_word
                    else "denied" if "deni" in neg_word
                    else "cancelled" if "cancel" in neg_word
                    else "declined" if "declin" in neg_word
                    else "failed"
                )
                action_word = excl_match.group(2)
                target_table = next(
                    (s for s in workflow if s.lower() in action_word or action_word in s.lower() or s.lower().startswith(action_word[:4])),
                    None
                )
                decision_table = None
                if target_table:
                    idx = workflow.index(target_table)
                    if idx > 0:
                        decision_table = workflow[idx - 1]
                else:
                    for s in workflow:
                        if any(term in s.lower() for term in ("underwrit", "claim", "decision", "assessment", "order", "eval", "review")):
                            decision_table = s
                            break

                if target_table and decision_table:
                    if decision_table in schemas and "status" not in schemas[decision_table]:
                        schemas[decision_table]["status"] = "text"
                    normalized_checks.append({
                        "name": f"{target_table.lower()}_absence_on_{neg_val}",
                        "kind": "absence_by_value",
                        "source": f"{decision_table}.status",
                        "value": neg_val,
                        "absent_table": target_table,
                    })
                    break

    candidate_data["checks"] = normalized_checks
    candidate_data["schemas"] = schemas
    # Replacing the table set must not leave row ranges for removed tables.
    row_ranges = candidate_data.get("rowsPerInstance")
    if isinstance(row_ranges, dict):
        candidate_data["rowsPerInstance"] = {
            table: value for table, value in row_ranges.items() if table in schemas
        }
    shared = candidate_data.get("sharedTables")
    if isinstance(shared, dict):
        candidate_data["sharedTables"] = {table: rows for table, rows in shared.items() if table in schemas}
        # A shared table isn't a step: keep it out of the workflow and paths.
        candidate_data["workflow"] = [step for step in candidate_data.get("workflow") or [] if step not in shared]
        for path in candidate_data.get("paths") or []:
            if isinstance(path, dict):
                path["steps"] = [step for step in path.get("steps") or [] if step not in shared]
    return candidate_data


_DOCUMENT_NAMES = {
    re.sub(r"[^a-z]", "", name): key
    for key, doc in DOCUMENT_TYPES.items()
    for name in (key, doc.label, doc.label.split()[-1])
}


def _catalog_requests_for_model_templates(changes: dict[str, Any], current: dict[str, Any]) -> None:
    """Turn model-written document tables named like a catalog type into catalog requests.

    The catalog's templates are styled and wired in code; a model-written
    "Invoice" with ad-hoc HTML is replaced by the catalog invoice attached to
    the same parent. Tables the user already has are left alone.
    """
    schemas = changes.get("schemas")
    if not isinstance(schemas, dict):
        return
    requests = changes.setdefault("documents", [])
    requested = {request.get("name") for request in requests}
    for table, schema in list(schemas.items()):
        if not isinstance(schema, dict) or not schema.get("__template__") or schema.get("__document_type__"):
            continue
        if table in current or table in requested:
            continue
        doc_type = _DOCUMENT_NAMES.get(re.sub(r"[^a-z]", "", table.lower()))
        parents = [
            parent for parent, _ in foreign_keys(schema).values()
            if parent in schemas and not schemas[parent].get("__template__")
            or parent in current and not current[parent].get("__template__")
        ]
        if not doc_type or not parents:
            continue
        everything = {**current, **schemas}
        # The parent reached by the key link, e.g. Order for {"order_id": "Order.order_id"}.
        keyed = [
            parent for field, (parent, parent_field) in foreign_keys(schema).items()
            if parent in parents and parent_field == primary_key(parent, everything[parent])
        ]
        schemas.pop(table)
        requests.append({
            "type": doc_type, "attach_to": (keyed or parents)[0], "name": table,
            "format": schema.get("__output_file_type__", "pdf") if schema.get("__output_file_type__") in ("pdf", "html") else "pdf",
        })
    if not requests:
        changes.pop("documents")


def _without_document_steps(changes: dict[str, Any], requests: list[dict[str, Any]], current: dict[str, Any]) -> None:
    """Drop new documents from the model's workflow and paths; the builder places them after their parent.

    Left in, a workflow step without a schema would be scaffolded as an empty data table.
    """
    names = {
        request.get("name") or default_table_name(request["type"]) for request in requests
    } - {table for table, schema in current.items() if not schema.get("__template__")}
    if "workflow" in changes and isinstance(changes["workflow"], list):
        changes["workflow"] = [step for step in changes["workflow"] if step not in names]
    for path in changes.get("paths") or []:
        if isinstance(path, dict):
            path["steps"] = [step for step in path.get("steps") or [] if step not in names]


def _apply_document_requests(candidate_data: dict[str, Any], requests: list[dict[str, Any]]) -> list[str]:
    """Add catalog document tables to a draft; returns validation errors for the model."""
    errors: list[str] = []
    for request in requests:
        schemas = candidate_data.setdefault("schemas", {})
        wanted = str(request.get("attach_to") or "")
        parent = next(
            (table for table in schemas if table.lower() in (wanted.lower(), wanted.lower().rstrip("s"))
             and not schemas[table].get("__template__")),
            None,
        )
        if parent is None:
            data_tables = [table for table in schemas if not schemas[table].get("__template__")]
            errors.append(
                f"documents: attach_to '{wanted}' is not a table in the draft. Use one of: {', '.join(data_tables)}."
            )
            continue
        name = request.get("name") or next(
            # Without a name, a request for a type the table already has replaces it, e.g. "make the invoice HTML".
            (table for table, schema in schemas.items()
             if schema.get("__document_type__") == request["type"]
             and parent in {target[0] for target in foreign_keys(schema).values()}),
            None,
        )
        replace = name if name in schemas and schemas[name].get("__template__") else None
        try:
            built = build_document_table(
                schemas, doc_type=request["type"], parent=parent, name=name,
                output=request.get("format") or "pdf",
                workflow=candidate_data.get("workflow") or [], paths=candidate_data.get("paths") or [],
                replace=replace,
            )
        except ValueError as error:
            errors.append(f"documents: {error}")
            continue
        schemas[built["table"]] = built["schema"]
        candidate_data["workflow"] = built["workflow"]
        candidate_data["paths"] = built["paths"]
    return errors


def _check_tables(checks: list[dict[str, Any]]) -> set[str]:
    tables: set[str] = set()
    for check in checks or []:
        for ref in [check.get(key) for key in ("table", "source", "absent_table", "before", "after", "total", "parts")] + list(check.get("chain") or []):
            if isinstance(ref, str) and ref:
                tables.add(ref.split(".", 1)[0])
    return tables


def _removed_tables_note(starter_tables: list[str], scenario: ScenarioConfiguration) -> dict[str, Any]:
    """Tell the model which starter tables were dropped so its reply stays accurate."""
    removed = [table for table in starter_tables if table not in (scenario.schemas or {})]
    if not removed:
        return {}
    text = f"{scenario.title} {scenario.description}".lower()
    mentioned = [table for table in removed if re.search(rf"\b{re.escape(table.lower())}s?\b", text)]
    note = "These starter tables were removed because the user did not ask for them. Do not describe them in your reply."
    if mentioned:
        note += f" The draft's title or description still mentions {', '.join(mentioned)}: call update_scenario_draft once to correct it."
    else:
        note += " The title and description are fine; no update is needed."
    return {"removed_tables": removed, "rules": scenario.rules, "note": note}


def _tables_to_keep(candidate_data: dict[str, Any], changes: dict[str, Any], context: str) -> Optional[list[str]]:
    """Which starter tables a new draft keeps, or None to keep them all.

    Tables the user named (and their parents) win over the model's choice; the
    model may add a table only when one of its own checks needs it, e.g. a
    "denied claims have no payment" rule needs Payment.
    """
    explicit = changes.pop("tables", None)
    if "schemas" in changes:
        return None  # a full replacement schema set defines the tables itself
    starter = candidate_data.get("schemas") or {}
    named = _starter_tables_named(candidate_data, context)
    if named is None:
        workflow = [t for t in changes.get("workflow") or [] if t in starter]
        return explicit or workflow or None
    needed = [t for t in _check_tables(changes.get("checks") or []) if t in starter and t not in named]
    return named + needed


def _starter_tables_named(candidate_data: dict[str, Any], context: str) -> Optional[list[str]]:
    """Starter tables the user named, plus the parents they reference.

    Returns None unless at least two starter tables are named, so a broad
    request ("an e-commerce dataset") keeps the whole starter.
    """
    schemas = candidate_data.get("schemas") or {}
    named = [
        table for table in schemas
        if re.search(rf"\b{re.escape(table)}(?:s|es)?\b", context, re.IGNORECASE)
    ]
    if len(named) < 2 or len(named) == len(schemas):
        return None
    keep = list(named)
    for table in keep:  # grows while iterating: pulls in parents of parents
        for target in (schemas[table].get("__foreign_keys__") or {}).values():
            parent = (target[0] if isinstance(target, (list, tuple)) and target else str(target)).split(".", 1)[0]
            if parent in schemas and parent not in keep:
                keep.append(parent)
    return keep


def _table_named(table: str, context: str) -> bool:
    """True when the user's words name the table: "invoice lines" names InvoiceLine."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", table).replace("_", " ").split()
    pattern = r"[\s_-]?".join(re.escape(word) for word in words)
    return bool(words) and re.search(rf"\b{pattern}(?:s|es)?\b", context, re.IGNORECASE) is not None


def _unrequested_starter_tables(
    starter_tables: list[str], schemas: dict[str, Any], context: str, attached: list[str]
) -> list[str]:
    """Starter tables a model-written table set copied in although the user never asked for them.

    Only when the user named at least two of the tables, so a broad request
    ("an e-commerce dataset with invoices") keeps the whole starter. Tables
    the model added itself, tables documents attach to, and every table a
    kept one links to stay.
    """
    named = [table for table in schemas if _table_named(table, context)]
    if len(named) < 2:
        return []
    keep: list[str] = []
    for table in [*named, *attached, *(t for t in schemas if t not in starter_tables)]:
        if table in schemas:
            keep += [name for name, _, _ in ancestry(schemas, table)]
    kept = set(keep)
    return [table for table in schemas if table in starter_tables and table not in kept]


def _rules_without_tables(rules: list[str], removed: list[str]) -> list[str]:
    """Drop free-text rules that talk about removed tables (e.g. "payments")."""
    if not removed:
        return list(rules)
    mentions = re.compile(r"\b(" + "|".join(re.escape(t) for t in removed) + r")(?:s|es)?\b", re.IGNORECASE)
    return [rule for rule in rules if not mentions.search(rule)]


def _keep_starter_tables(candidate_data: dict[str, Any], tables: list[str]) -> dict[str, Any]:
    """Trim a starter to the named tables, dropping everything tied to the rest."""
    schemas = candidate_data.get("schemas") or {}
    keep = [table for table in schemas if table in set(tables)]
    if not keep or len(keep) == len(schemas):
        return candidate_data
    removed = [table for table in schemas if table not in keep]

    def references_removed(reference: Any) -> bool:
        return isinstance(reference, str) and reference.split(".", 1)[0] in removed

    trimmed: dict[str, Any] = {}
    for table in keep:
        schema = dict(schemas[table])
        foreign_keys = dict(schema.get("__foreign_keys__") or {})
        for field, target in list(foreign_keys.items()):
            parent = target[0] if isinstance(target, (list, tuple)) and target else target
            if references_removed(parent) or parent in removed:
                foreign_keys.pop(field)
                schema.pop(field, None)
        if "__foreign_keys__" in schema:
            schema["__foreign_keys__"] = foreign_keys
        trimmed[table] = schema
    candidate_data["schemas"] = trimmed
    candidate_data["workflow"] = [step for step in candidate_data.get("workflow") or [] if step in keep]
    if isinstance(candidate_data.get("sharedTables"), dict):
        candidate_data["sharedTables"] = {
            table: rows for table, rows in candidate_data["sharedTables"].items() if table in keep
        }
    paths = []
    for path in candidate_data.get("paths") or []:
        steps = [step for step in path.get("steps", []) if step in keep]
        if steps:
            overrides = {step: values for step, values in (path.get("overrides") or {}).items() if step in keep}
            row_counts = {step: rows for step, rows in (path.get("rowsPerInstance") or {}).items() if step in keep}
            paths.append({**path, "steps": steps, "overrides": overrides, "rowsPerInstance": row_counts})
    candidate_data["paths"] = paths
    checks = []
    for check in candidate_data.get("checks") or []:
        refs = [check.get(key) for key in ("table", "source", "absent_table", "before", "after", "total", "parts")] + list(check.get("chain") or [])
        if not any(ref in removed or references_removed(ref) for ref in refs):
            checks.append(check)
    candidate_data["checks"] = checks
    candidate_data["rules"] = _rules_without_tables(candidate_data.get("rules") or [], removed)
    metric = candidate_data.get("secondaryMetric") or {}
    if str(metric.get("label", "")).lower() == "tables":
        candidate_data["secondaryMetric"] = {**metric, "value": str(len(keep))}
    return candidate_data


def _starter_scenario_for_context(context: str) -> ScenarioConfiguration:
    """Return the closest validated starter so the model only has to describe changes."""
    template = next(
        (item for item in DOMAIN_TEMPLATES if cast(re.Pattern, item["matches"]).search(context)),
        DEFAULT_TEMPLATE,
    )
    data = {key: value for key, value in template.items() if key != "matches"}
    return ScenarioConfiguration.model_validate(data)


def _has_concrete_scenario_subject(prompt: str) -> bool:
    return any(cast(re.Pattern, template["matches"]).search(prompt) for template in DOMAIN_TEMPLATES) or bool(
        re.search(
            r"\b(patient|member|customer|user|account|policy|claim|visit|encounter|diagnosis|treatment|"
            r"order|product|payment|refund|transaction|shipment|appointment|loan|borrower|applicant|mortgage|underwrit|employee|device)\b",
            prompt,
            re.IGNORECASE,
        )
    )


def _has_scenario_change_intent(prompt: str) -> bool:
    return bool(
        re.search(
            r"\b(add|change|update|modify|remove|delete|include|exclude|increase|decrease|set|make it|"
            r"instead|also|revise|rename|replace|generate|generating|create|creating|design|designing|"
            r"build|building|model|modeling|need|want|plan|planning|produce|prepare|make|reduce|shrink|scale\s+down|"
            r"smaller|faster|quicker|fewer|less\s+data)\b",
            prompt,
            re.IGNORECASE,
        )
        or _record_count_match(prompt)
        or re.search(r"\b\d+(?:\.\d+)?\s*%", prompt)
    )


_SIZE_PATTERN = (
    r"\b(\d[\d,]*)\s*(?:(?!(?:per|each|to|or|and|a|an)\b)[a-z][a-z-]*\s+){0,2}(?:(?:lifecycle\s+)?instances?|records?|rows?|claims?|orders?|patients?|transactions?|samples?|"
    r"customers?|members?|users?|accounts?|policies|loans?|applicants?|employees?|journeys?)\b"
)


def _record_count_match(prompt: str) -> re.Match[str] | None:
    return re.search(_SIZE_PATTERN, prompt, re.IGNORECASE)


def _requested_size(prompt: str) -> Optional[int]:
    """The dataset size the user asked for ("10,000 claims"), not a count per parent ("1 to 3 orders per customer")."""
    text = prompt.split("\n\nDatabase schema context (")[0]
    for match in re.finditer(_SIZE_PATTERN, text, re.IGNORECASE):
        before, after = text[:match.start()], text[match.end():]
        if re.search(r"(\bto|\bor|\band|-|–)\s*$", before) or re.match(r"\s*(-|–|to\b|or\b|per\b|each\b|for each\b|a\s|an\s)", after):
            continue
        number = int(match.group(1).replace(",", ""))
        if 1 <= number <= 1_000_000:
            return number
    return None


def _is_initial_scenario_request(prompt: str) -> bool:
    return _has_concrete_scenario_subject(prompt) and _has_scenario_change_intent(prompt)


def _has_scenario_recall_intent(prompt: str) -> bool:
    return bool(
        re.search(r"\b(show|display|review|summari[sz]e|open|pull\s+up)\b", prompt, re.IGNORECASE)
        and re.search(r"\b(draft|scenario|plan|configuration)\b", prompt, re.IGNORECASE)
    )


def _scenario_is_useful(scenario: ScenarioConfiguration) -> bool:
    return (
        len(scenario.workflow) >= 2
        and bool(scenario.rules)
        and bool(scenario.schemas)
        and all(isinstance(table, dict) and bool(table) for table in scenario.schemas.values())
    )


def _validate_scenario_candidate(
    candidate: ScenarioConfiguration,
) -> tuple[Optional[ScenarioConfiguration], list[str]]:
    errors: list[str] = []
    if not _scenario_is_useful(candidate):
        errors.append("A useful scenario needs at least two workflow steps, rules, and nonempty relational schemas.")
    normalized_schemas: dict[str, Any] = {}
    for table_name, schema in (candidate.schemas or {}).items():
        if not isinstance(schema, dict):
            errors.append(f"{table_name}: schema must be an object mapping field names to definitions.")
            continue
        try:
            normalized_schemas[table_name] = validate_schema(schema)
        except Exception as error:
            errors.append(f"{table_name}: {error}")
    for check in candidate.checks:
        try:
            check.validate_references(normalized_schemas)
        except ValueError as error:
            errors.append(f"{check.name}: {error}")
    if errors:
        return None, errors
    candidate = candidate.model_copy(update={"schemas": normalized_schemas})
    try:
        scenario_definition(candidate, normalized_schemas)
    except ValueError as error:
        return None, [scenario_validation_message(error)]
    return candidate, []


def _validate_and_sanitize_schemas(schemas: Optional[Dict[str, Any]], fallback_schemas: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validates each table schema using syda.schemas.validate_schema and ensures valid dictionary structure."""
    if fallback_schemas is None:
        fallback_schemas = DEFAULT_TEMPLATE["schemas"]

    if not schemas or not isinstance(schemas, dict):
        return fallback_schemas

    validated = {}
    for table_name, table_def in schemas.items():
        if isinstance(table_def, dict):
            try:
                validated[table_name] = validate_schema(table_def)
            except Exception as e:
                logger.warning(f"Schema validation error on table {table_name}: {e}. Preserving raw definition.")
                validated[table_name] = table_def

    return validated if validated else fallback_schemas


def _heuristic_compile_scenario(
    prompt: str,
    current: Optional[ScenarioConfiguration] = None,
    conversation_context: Optional[str] = None,
    no_model: Optional[str] = None,
) -> ChatResponse:
    """Return safe conversational fallbacks without pretending an edit was applied.

    no_model is "offline" when the person chose Offline in the model menu, "none" when no
    AI model is connected; the reply then says that instead of blaming the model connection.
    """
    why_not = (
        "Offline is selected in the model menu, and drafting or changing a scenario needs an AI model. "
        "Choose a connected model in the model menu below and send your message again."
        if no_model == "offline"
        else "No AI model is connected, and drafting or changing a scenario needs one. "
        "Connect one under Connections → AI models, then send your message again."
        if no_model == "none"
        else None
    )
    if current:
        if _has_scenario_recall_intent(prompt):
            return ChatResponse(
                message=f"Here’s the current draft for {current.title}. Review it below; choose Generate dataset when you’re ready to start generation.",
                scenario=current,
            )
        if not _has_scenario_change_intent(prompt):
            return ChatResponse(
                message="I’m here to help refine this scenario. What would you like to change or understand?",
                scenario=None,
            )
        return ChatResponse(
            message=f"I couldn’t update the saved draft. {why_not} The draft is unchanged." if why_not
            else "I couldn’t update the saved draft because the scenario agent is unavailable. The draft is unchanged; please try again when the configured model is available.",
            scenario=current if _scenario_is_useful(current) else None,
        )

    context = conversation_context or prompt
    if not _is_initial_scenario_request(context):
        return ChatResponse(
            message="Hi! What kind of data are you trying to model? Tell me the process or main entities involved, and I’ll help shape a scenario.",
            scenario=None,
        )

    return ChatResponse(
        message=f"I couldn’t create a scenario. {why_not}" if why_not
        else "I couldn’t create a scenario because the configured scenario agent is unavailable. Please check the model connection and try again.",
        scenario=None,
    )


def _export_tests_message(tests: dict[str, dict[str, Any]], database: str) -> str:
    """Plain-words result of this turn's test writes (append and/or replace), for when the agent stops early."""
    lines = [f"I test-wrote the latest run into {database} and rolled it back, so nothing in the database changed."]
    for mode, result in tests.items():
        how = "Adding the rows" if mode == "append" else "Replacing the rows"
        if result.get("ok"):
            tables = ", ".join(str(t) for t in result.get("tables") or [])
            lines.append(f"{how} passed: {result.get('rows')} rows into {tables}.")
            if result.get("notTested"):
                lines.append(f"Not tested (they don't exist yet): {', '.join(map(str, result['notTested']))}.")
            if result.get("leftOut"):
                lines.append(f"Left out (not in this database): {', '.join(map(str, result['leftOut']))}.")
        else:
            lines.append(f"{how} failed: {result.get('reason') or 'the database refused it'}.")
    if any(result.get("ok") for result in tests.values()):
        lines.append("To write it for real, use Export to database on the run card.")
    return "\n\n".join(lines)


async def compile_scenario_agent(
    prompt: str,
    current_scenario: Optional[ScenarioConfiguration] = None,
    history: Optional[List[Dict[str, Any]]] = None,
    provider_selection: Optional[dict[str, Any]] = None,
    dataset_dir: Optional[str] = None,
    export_tester: Optional[tuple[str, Callable[[str], dict[str, Any]]]] = None,
    on_status: Optional[Callable[[str], None]] = None,
    drafts: Optional[Dict[str, ScenarioConfiguration]] = None,
    uploads: Optional[List[Dict[str, str]]] = None,
    read_upload: Optional[Callable[[str], Optional[Sample]]] = None,
    store_form: Optional[Callable[[bytes], str]] = None,
) -> ChatResponse:
    """
    Uses the configured conversational agent and validated draft tools. Safe fallback replies
    preserve the canonical draft and never synthesize an edit when the provider is unavailable.
    """
    def status(text: str) -> None:
        # ponytail: tools report their own progress; event_stream_handler would also
        # switch model calls to streaming requests, which this doesn't need.
        if on_status:
            on_status(text)

    # Every scenario in the chat, most recently changed last; the last one is the active draft.
    if drafts is None:
        drafts = {"main": current_scenario} if current_scenario is not None else {}
    drafts = dict(drafts)
    active_id = next(reversed(drafts), None) if drafts else None
    current_scenario = drafts[active_id] if active_id else None

    provider = provider_selection or resolve_provider()
    recent_user_context = "\n".join(
        item["content"]
        for item in (history or [])[-12:]
        if item.get("role") == "user" and isinstance(item.get("content"), str) and item["content"].strip()
    )
    conversation_context = "\n".join(part for part in (recent_user_context, prompt) if part)
    should_attach_scenario = (
        _has_scenario_change_intent(prompt)
        if current_scenario is not None
        else _is_initial_scenario_request(conversation_context)
    )

    if provider["agent_model"]:
        try:
            from syda.llm import LLMClient
            from pydantic_ai import ModelRetry, UsageLimits
            from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded

            agent = LLMClient(provider_model_config(provider, max_tokens=model_max_tokens())).create_agent(
                ScenarioAgentReply, system_prompt=SYSTEM_PROMPT, retries=1
            )

            context_str = f"User Request: {prompt}\n"
            if history:
                context_str += "\nRecent Conversation:\n"
                context_str += "\n".join(
                    f"{item.get('role', 'user').capitalize()}: {item.get('content', '')}"
                    for item in history[-12:]
                    if isinstance(item.get("content"), str) and item["content"].strip()
                )
            if len(drafts) > 1:
                context_str += (
                    "\nScenarios in this chat (most recently changed last; the last one is the one the user "
                    "worked on most recently). Pass scenario_id to update_scenario_draft:\n"
                )
                for draft_key, draft in drafts.items():
                    context_str += f"\n--- scenario_id: {draft_key} · {draft.title}\n{draft.model_dump_json()}\n"
            elif current_scenario:
                context_str += f"\nExisting Scenario Configuration (scenario_id: {active_id}):\n{current_scenario.model_dump_json(indent=2)}\n"
            for draft_key, draft in drafts.items():
                context_str += (
                    f"\nWhat scenario_id {draft_key} tests now: "
                    f"{json.dumps(evaluation_summary(draft.model_dump(by_alias=True)), ensure_ascii=False)}\n"
                )
            if drafts:
                starter = _starter_scenario_for_context(conversation_context)
                context_str += (
                    "\nTo add a different scenario, create_scenario_draft starts from a domain starter with tables: "
                    f"{', '.join(starter.schemas or {})}. Pass `tables` to keep some of them, or complete `schemas`.\n"
                )
            elif should_attach_scenario:
                starter = _starter_scenario_for_context(conversation_context)
                context_str += (
                    "\nValidated domain starter. Keep only the starter tables the user's request covers "
                    f"(its tables: {', '.join(starter.schemas or {})}); pass the ones to keep as `tables` to "
                    "create_scenario_draft. For kept tables, preserve the starter's columns and executable checks "
                    "unless the user asks to change them:\n"
                    f"{starter.model_dump_json(indent=2)}\n"
                )

            # The model decides which fields to change; tools merge and validate
            # that intent against the canonical draft loaded for this turn.
            staged_candidate: dict[str, Optional[ScenarioConfiguration]] = {"scenario": None}
            # Each draft created or changed this turn, by draft id, most recent last.
            staged_drafts: dict[str, ScenarioConfiguration] = {}
            shortlist: dict[str, Optional[list[ScenarioIdea]]] = {"ideas": None}
            dataset_queried = {"used": False}

            def stage(draft_key: str, scenario: ScenarioConfiguration) -> None:
                staged_drafts.pop(draft_key, None)
                staged_drafts[draft_key] = scenario
                staged_candidate["scenario"] = scenario

            evaluation_changes: dict[str, dict[str, Any]] = {}

            def respond(message: str, scenario: Optional[ScenarioConfiguration] = None) -> ChatResponse:
                return ChatResponse(
                    message=message,
                    scenario=scenario,
                    scenarios=[ChatDraft(draft_id=key, scenario=value) for key, value in staged_drafts.items()],
                    shortlist=shortlist["ideas"],
                    evaluation_changes={key: value for key, value in evaluation_changes.items() if key in staged_drafts},
                )

            # After a draft exists, tool calls that change nothing (empty patches, repeats, failed
            # no-ops) mean the model is done but circling; after two in a row its tools are
            # withdrawn so the only way left is to reply.
            idle_calls = {"count": 0}
            # Test writes made this turn, by mode, so their result is never lost.
            export_tests: dict[str, dict[str, Any]] = {}
            export_repeats = {"count": 0}

            def counted(tool: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
                @functools.wraps(tool)
                def run_tool(*args: Any, **kwargs: Any) -> dict[str, Any]:
                    result = tool(*args, **kwargs)
                    if staged_drafts and isinstance(result, dict):
                        idle = result.get("valid") is False or bool(result.get("unchanged")) or bool(result.get("errors"))
                        idle_calls["count"] = idle_calls["count"] + 1 if idle else 0
                    return result
                return run_tool

            async def while_useful(ctx: Any, tool_def: Any) -> Any:
                return None if idle_calls["count"] >= 2 else tool_def

            @agent.tool_plain(prepare=while_useful, sequential=True)
            @counted
            def propose_scenarios(ideas: List[ScenarioIdea]) -> dict[str, Any]:
                """Show the user a shortlist of scenario ideas to pick from, for brainstorming. Creates nothing."""
                if evaluation_changes:
                    return {"valid": False, "errors": [TESTS_CHANGED]}
                status("Listing scenario ideas…")
                if not ideas:
                    return {"shown": 0, "errors": ["Give at least one idea."]}
                shortlist["ideas"] = list(ideas[:8])
                return {"shown": len(shortlist["ideas"]), "next": "Ask which ideas to create. Do not create drafts this turn."}

            if dataset_dir:
                context_str += (
                    "\nThis chat's latest generation run produced a dataset. Answer questions "
                    "about the generated data with query_dataset.\n"
                )

                @agent.tool_plain(prepare=while_useful, sequential=True)
                @counted
                def query_dataset(sql: Optional[str] = None) -> dict[str, Any]:
                    """Run one read-only SQLite SELECT over this chat's latest generated dataset (each CSV is a table). Omit sql to list tables, columns and row counts."""
                    from syda.query import query_dataset as run_query

                    if evaluation_changes:
                        # Checking old data against new tests sent the model in circles; Re-test does that.
                        return {"valid": False, "errors": [TESTS_CHANGED]}
                    dataset_queried["used"] = True
                    status("Querying the generated data…")
                    return run_query(dataset_dir, sql)

            if export_tester:
                export_db, run_export_test = export_tester
                context_str += (
                    f"\nThis chat's database is \"{export_db}\" (a saved connection). test_export_to_database "
                    "test-writes the latest run into it inside a transaction and rolls back: it checks the "
                    "database's own keys, CHECK rules, column lengths and rights, and changes nothing. Only the "
                    "tables the database has are written; helper tables of the scenario are left out. Use it "
                    "when the user asks to export, save or write the data to the database, or whether it fits. "
                    "If it fails, explain the reason in plain words, read databaseRules (that table's current "
                    "rules), and fix the scenario with update_scenario_draft so new data passes (for example "
                    "the allowed values of a column); then tell the user to regenerate and try again. You "
                    "cannot write for real: after a passing test, the user writes with Export to database on "
                    "the run card. Never say data was written.\n"
                )

                async def while_export_useful(ctx: Any, tool_def: Any) -> Any:
                    # A repeat of a test already made this turn gives the same answer: after
                    # two repeats the tool is withdrawn, so the model replies.
                    return None if export_repeats["count"] >= 2 else await while_useful(ctx, tool_def)

                @agent.tool_plain(prepare=while_export_useful, sequential=True)
                @counted
                def test_export_to_database(mode: Literal["append", "replace"] = "append") -> dict[str, Any]:
                    """Test-write this chat's latest run into the chat's database and roll it back (nothing changes). mode: append adds rows; replace first deletes the rows in those tables. Returns ok, or the database's reason and the failing table's rules. Test each mode at most once per message."""
                    if evaluation_changes:
                        return {"valid": False, "errors": [TESTS_CHANGED]}
                    if mode in export_tests:
                        export_repeats["count"] += 1
                        return {**export_tests[mode], "alreadyTested": "This mode was already tested in this message and the result is above. Don't test it again: reply to the user now."}
                    status(f"Testing a write to {export_db} (rolled back)…")
                    tested = run_export_test(mode)
                    export_tests[mode] = tested
                    return tested

            @agent.tool_plain(prepare=while_useful, sequential=True)
            @counted
            def create_scenario_draft(patch: ScenarioCreationPatch) -> dict[str, Any]:
                """Apply requested changes to a validated domain starter, then validate and stage the new draft."""
                if evaluation_changes:
                    return {"valid": False, "errors": [TESTS_CHANGED]}
                status("Drafting the scenario…")
                # The new scenario's own title and description pick the starter first.
                patch_context = f"{patch.title or ''} {patch.description or ''}\n{conversation_context}"
                candidate_data = _starter_scenario_for_context(patch_context).model_dump(by_alias=True)
                # A field sent as null means "not given" (smaller models send every field).
                changes = {key: value for key, value in patch.model_dump(by_alias=True, exclude_unset=True).items() if value is not None}
                if changes.get("recordCount") is None:
                    # The model left the size out: use the one the user gave, else the starter's small default.
                    named = _requested_size(prompt)
                    if named:
                        changes["recordCount"] = named
                _catalog_requests_for_model_templates(changes, {})
                documents = changes.pop("documents", None) or []
                _without_document_steps(changes, documents, {})
                keep_tables = _tables_to_keep(candidate_data, changes, conversation_context)
                starter_tables = list(candidate_data.get("schemas") or {})
                if keep_tables and documents:
                    # A document needs the table it is attached to and that table's parents.
                    for request in documents:
                        wanted = str(request.get("attach_to") or "").lower()
                        for table in starter_tables:
                            if table.lower() in (wanted, wanted.rstrip("s")):
                                keep_tables += [name for name, _, _ in ancestry(candidate_data["schemas"], table)]
                    keep_tables = list(dict.fromkeys(keep_tables))
                if keep_tables:
                    candidate_data = _keep_starter_tables(candidate_data, keep_tables)
                    kept = set(candidate_data["schemas"])
                    # The model's own workflow/paths must not re-add dropped tables
                    # (reconcile would scaffold empty schemas for them).
                    if "workflow" in changes:
                        changes["workflow"] = [step for step in changes["workflow"] if step in kept]
                    if changes.get("rules"):
                        rules = _rules_without_tables(changes["rules"], [t for t in starter_tables if t not in kept])
                        changes["rules"] = rules or candidate_data.get("rules") or []
                    if "paths" in changes:
                        changes["paths"] = [
                            {
                                **path,
                                "steps": [step for step in path["steps"] if step in kept],
                                "rowsPerInstance": {
                                    step: rows for step, rows in (path.get("rowsPerInstance") or {}).items() if step in kept
                                },
                            }
                            for path in changes["paths"]
                            if any(step in kept for step in path["steps"])
                        ]
                candidate_data.update(changes)
                if keep_tables is None and isinstance(changes.get("schemas"), dict):
                    # The model wrote the whole table set; starter tables it copied in
                    # that the user never asked for go, with their paths, checks and rules.
                    attached = [
                        table for request in documents for table in candidate_data["schemas"]
                        if table.lower() in {str(request.get("attach_to") or "").lower(),
                                             str(request.get("attach_to") or "").lower().rstrip("s")}
                    ]
                    unrequested = _unrequested_starter_tables(
                        starter_tables, candidate_data["schemas"], conversation_context, attached
                    )
                    if unrequested:
                        candidate_data = _keep_starter_tables(
                            candidate_data, [t for t in candidate_data["schemas"] if t not in unrequested]
                        )
                candidate_data = _auto_reconcile_scenario_candidate(candidate_data)
                document_errors = _apply_document_requests(candidate_data, documents)
                if document_errors:
                    status("Fixing validation issues…")
                    return {"valid": False, "errors": document_errors}
                try:
                    candidate = ScenarioConfiguration.model_validate(candidate_data)
                except Exception as error:
                    return {"valid": False, "errors": [str(error)]}
                validated, errors = _validate_scenario_candidate(candidate)
                if validated is None:
                    status("Fixing validation issues…")
                    return {"valid": False, "errors": errors}
                draft_key = new_draft_id()
                stage(draft_key, validated)
                return {
                    "valid": True,
                    "scenario_id": draft_key,
                    "title": validated.title,
                    "tables": list(validated.schemas or {}),
                    **_removed_tables_note(starter_tables, validated),
                    "table_count": len(validated.schemas or {}),
                    "record_count": validated.record_count,
                    "next": "The draft is ready. Reply to the user now, unless their message asks for more changes.",
                }

            @agent.tool_plain(prepare=while_useful, sequential=True)
            @counted
            def update_scenario_draft(patch: ScenarioDraftPatch) -> dict[str, Any]:
                """Apply only the model-selected fields to one of the chat's scenarios (scenario_id; required when the chat has several), preserving all unspecified values."""
                status("Updating the draft…")
                scenario_id = patch.scenario_id
                known = {**drafts, **staged_drafts}
                if not known:
                    return {"valid": False, "errors": ["There is no saved scenario to update. Create a new draft instead."]}
                if scenario_id is None:
                    if len(known) > 1:
                        listed = "; ".join(f"{key} ({value.title})" for key, value in known.items())
                        return {"valid": False, "errors": [f"This chat has several scenarios. Pass scenario_id, one of: {listed}."]}
                    scenario_id = next(iter(known))
                base = known.get(scenario_id)
                if base is None:
                    return {"valid": False, "errors": [f"Unknown scenario_id {scenario_id!r}. Use one of: {', '.join(known)}."]}
                # A field sent as null means "not given" (smaller models send every field).
                changes = {
                    key: value
                    for key, value in patch.model_dump(by_alias=True, exclude_unset=True, exclude={"scenario_id"}).items()
                    if value is not None
                }
                if not changes:
                    return {"valid": False, "errors": ["The update patch is empty."]}
                merged = base.model_dump(by_alias=True)
                _catalog_requests_for_model_templates(changes, merged.get("schemas") or {})
                documents = changes.pop("documents", None) or []
                _without_document_steps(changes, documents, merged.get("schemas") or {})
                if "schemas" in changes and isinstance(changes["schemas"], dict):
                    merged_schemas = dict(merged.get("schemas", {}))
                    merged_schemas.update(changes["schemas"])
                    changes["schemas"] = merged_schemas
                merged.update(changes)
                merged = _auto_reconcile_scenario_candidate(merged)
                document_errors = _apply_document_requests(merged, documents)
                if document_errors:
                    status("Fixing validation issues…")
                    return {"valid": False, "errors": document_errors}
                try:
                    candidate = ScenarioConfiguration.model_validate(merged)
                except Exception as error:
                    return {"valid": False, "errors": [str(error)]}
                validated, errors = _validate_scenario_candidate(candidate)
                if validated is None:
                    status("Fixing validation issues…")
                    return {"valid": False, "errors": errors}
                if validated.model_dump() == base.model_dump():
                    # Repeating an update that is already applied can loop until the request limit.
                    return {
                        "valid": True,
                        "scenario_id": scenario_id,
                        "unchanged": True,
                        "done": "Nothing changed: the draft already has these values. Don't call update_scenario_draft again for them; reply to the user.",
                    }
                stage(scenario_id, validated)
                return {
                    "valid": True,
                    "scenario_id": scenario_id,
                    "changed_fields": sorted([*changes.keys(), *(["documents"] if documents else [])]),
                    "title": validated.title,
                    "table_count": len(validated.schemas or {}),
                    "record_count": validated.record_count,
                }

            if uploads and read_upload:
                context_str += "\nTemplates the user attached in this chat (newest last); add_document_from_template turns one into a document:\n" + "\n".join(
                    f"upload_id: {item['id']} · {item['filename']}" for item in uploads
                ) + "\n"

                @agent.tool_plain(prepare=while_useful, sequential=True)
                async def add_document_from_template(
                    upload_id: str,
                    attach_to: str,
                    scenario_id: Optional[str] = None,
                    name: Optional[str] = None,
                    format: Literal["pdf", "html"] = "pdf",
                ) -> dict[str, Any]:
                    """Add a document table in the layout of a template the user attached: one document per row of attach_to. A fillable PDF form stays a form and is filled per row. scenario_id is required when the chat has several scenarios."""
                    def failed(*errors: str) -> dict[str, Any]:
                        if staged_drafts:
                            idle_calls["count"] += 1
                        return {"valid": False, "errors": list(errors)}

                    if evaluation_changes:
                        return failed(TESTS_CHANGED)
                    known = {**drafts, **staged_drafts}
                    if not known:
                        return failed("There is no scenario yet. Create one with create_scenario_draft that includes the table the document belongs to, then call this with its scenario_id.")
                    key = scenario_id
                    if key is None:
                        if len(known) > 1:
                            listed = "; ".join(f"{k} ({v.title})" for k, v in known.items())
                            return failed(f"This chat has several scenarios. Pass scenario_id, one of: {listed}.")
                        key = next(iter(known))
                    base = known.get(key)
                    if base is None:
                        return failed(f"Unknown scenario_id {key!r}. Use one of: {', '.join(known)}.")
                    if upload_id not in {item["id"] for item in uploads}:
                        return failed(f"Unknown upload_id. Use one of: {', '.join(item['id'] for item in uploads)}.")
                    status("Reading the template…")
                    try:
                        sample = await asyncio.to_thread(read_upload, upload_id)
                    except ValueError as error:
                        return failed(str(error))
                    if sample is None:
                        return failed("That attachment is no longer kept; ask the user to attach it again.")
                    data = base.model_dump(by_alias=True)
                    schemas = data.get("schemas") or {}
                    wanted = attach_to.strip().lower()
                    parent = next(
                        (table for table in schemas if table.lower() in (wanted, wanted.rstrip("s"))
                         and not schemas[table].get("__template__")),
                        None,
                    )
                    if parent is None:
                        tables = [table for table in schemas if not schemas[table].get("__template__")]
                        return failed(f"attach_to '{attach_to}' is not a table in this scenario. Use one of: {', '.join(tables)}, or ask the user.")
                    status("Building the document from your template…")
                    try:
                        built = await import_sample(
                            sample, data, parent=parent, provider=provider, name=name, output=format, store_form=store_form,
                        )
                    except ValueError as error:  # includes TemplateImportError
                        return failed(str(error))
                    data.update(schemas=built["schemas"], workflow=built["workflow"], paths=built["paths"],
                                rowsPerInstance=built["rowsPerInstance"])
                    try:
                        candidate = ScenarioConfiguration.model_validate(data)
                    except Exception as error:
                        return failed(str(error))
                    validated, errors = _validate_scenario_candidate(candidate)
                    if validated is None:
                        return failed(*errors)
                    stage(key, validated)
                    idle_calls["count"] = 0
                    fields = [field for field in built["schema"] if not field.startswith("__")]
                    return {
                        "valid": True,
                        "scenario_id": key,
                        "document_table": built["table"],
                        "one_per_row_of": parent,
                        "kind": "fillable PDF form" if built.get("kind") == "form" else f"{built['schema'].get('__output_file_type__', 'pdf')} from the template's layout",
                        "fields": fields[:60],
                        "new_tables": built.get("newTables") or [],
                        "notes": built.get("notes") or [],
                        "next": "Done. Reply to the user now: which table each document belongs to, what it shows, and the notes, if any. No other tool call is needed unless the user asked for more changes.",
                    }

            @agent.tool_plain(prepare=while_useful, sequential=True)
            @counted
            def change_evaluations(change: EvaluationChange) -> dict[str, Any]:
                """Add, replace (same name) or remove one scenario's checks, and set built-in evaluations or checks to off, report or must_pass. Changes only what is passed."""
                status("Updating the evaluations…")
                scenario_id, add_checks, remove_checks, settings = (
                    change.scenario_id, change.add_checks, change.remove_checks, change.settings,
                )
                if not (add_checks or remove_checks or settings or change.add_document_reviews):
                    return {"valid": False, "errors": [
                        "Nothing to change. Pass add_checks, remove_checks or settings (and scenario_id when the chat has several scenarios)."
                    ]}
                known = {**drafts, **staged_drafts}
                if not known:
                    return {"valid": False, "errors": ["There is no scenario yet. Create one first."]}
                if scenario_id is None:
                    if len(known) > 1:
                        listed = "; ".join(f"{key} ({value.title})" for key, value in known.items())
                        return {"valid": False, "errors": [f"This chat has several scenarios. Pass scenario_id, one of: {listed}."]}
                    scenario_id = next(iter(known))
                base = known.get(scenario_id)
                if base is None:
                    return {"valid": False, "errors": [f"Unknown scenario_id {scenario_id!r}. Use one of: {', '.join(known)}."]}
                base_data = base.model_dump(by_alias=True)
                updated, changes, errors = apply_evaluation_changes(
                    base_data, add_checks, remove_checks, settings, change.add_document_reviews,
                )
                if errors:
                    return {"valid": False, "errors": errors}
                if not changes:
                    return {"valid": True, "scenario_id": scenario_id, "changed": [],
                            "next": "Nothing changed: it was already set that way. Tell the user; no other tool call is needed."}
                try:
                    candidate = ScenarioConfiguration.model_validate(updated)
                except Exception as error:
                    return {"valid": False, "errors": [str(error)]}
                validated, errors = _validate_scenario_candidate(candidate)
                if validated is None:
                    status("Fixing validation issues…")
                    return {"valid": False, "errors": errors}
                stage(scenario_id, validated)
                entry = evaluation_changes.setdefault(scenario_id, {
                    "changes": [],
                    "before": {
                        "checks": base_data.get("checks") or [], "evaluations": base_data.get("evaluations") or {},
                        "documentReviews": base_data.get("documentReviews") or [],
                    },
                })
                entry["changes"].extend(changes)
                validated_data = validated.model_dump(by_alias=True)
                touched = {str(item.check.get("name")) for item in add_checks or []}
                conflicts = [conflict["message"] for conflict in conflicts_with(validated_data, touched)]
                entry["conflicts"] = conflicts
                return {
                    "valid": True, "scenario_id": scenario_id, "title": validated.title,
                    "table_count": len(validated.schemas or {}), "record_count": validated.record_count,
                    "changed": changes, "conflicts": conflicts,
                    "next": "Done. Confirm these changes to the user in plain words; no other tool call is needed.",
                }

            @cast(Any, agent).output_validator
            def require_created_draft(reply: ScenarioAgentReply) -> ScenarioAgentReply:
                if (
                    should_attach_scenario and current_scenario is None
                    and staged_candidate["scenario"] is None and not dataset_queried["used"]
                    and shortlist["ideas"] is None
                ):
                    raise ModelRetry(
                        "No scenario has been created. Call create_scenario_draft and correct any "
                        "validation errors before confirming the scenario. If the starter already "
                        "matches, call create_scenario_draft with an empty patch."
                    )
                return reply

            # The agent is not capped at 120 seconds; it runs until completion unless an error occurs.
            try:
                result = await agent.run(
                    context_str,
                    usage_limits=UsageLimits(request_limit=40, tool_calls_limit=40),
                )
            except (UsageLimitExceeded, UnexpectedModelBehavior) as stopped:
                # Out of steps, or a model that keeps answering in plain text instead of the reply
                # format (common with small local models) after the tools already did the work.
                why = "hit its request limit" if isinstance(stopped, UsageLimitExceeded) else f"stopped early ({stopped})"
                if evaluation_changes:
                    # The tests were changed; report that rather than lose it.
                    logger.warning("Scenario agent %s after changing tests; replying with the changes", why)
                    return respond(_evaluation_changes_message(evaluation_changes, staged_drafts))
                if export_tests and not staged_drafts:
                    # The test write is what the user asked for; report it rather than lose it.
                    logger.warning("Scenario agent %s after a test write; replying with its result", why)
                    return respond(_export_tests_message(export_tests, export_tester[0] if export_tester else "the database"))
                if not staged_drafts:
                    raise
                # A valid draft was already made; show it rather than lose it.
                logger.warning("Scenario agent %s after staging drafts; replying with them", why)
                titles = ", ".join(f'"{draft.title}"' for draft in staged_drafts.values())
                verb = "updated" if all(key in drafts for key in staged_drafts) else "set up"
                return respond(
                    f"I {verb} {titles}. Have a look at the plan below and tell me what to change.",
                    staged_candidate["scenario"],
                )
            request_count, tool_call_count = _run_usage_counts(result)
            logger.info(
                "Scenario agent turn completed (requests=%s, tool_calls=%s)",
                request_count,
                tool_call_count,
            )
            output = getattr(result, "output", getattr(result, "data", None))
            if output:
                reply = (
                    output if isinstance(output, ScenarioAgentReply)
                    else ScenarioAgentReply.model_validate(output)
                )
                clean_msg = _clean_agent_message(reply.message)
                # The keyword gate decides when a draft is *required*; it must never
                # discard one the model actually staged ("split Payment" has no keyword).
                if (not should_attach_scenario or shortlist["ideas"] is not None) and staged_candidate["scenario"] is None:
                    return respond(clean_msg)
                validated_output = staged_candidate["scenario"]
                if validated_output is None and dataset_queried["used"]:
                    # A data question that happened to match change-intent words.
                    return respond(
                        clean_msg,
                        current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                    )
                if validated_output is None and uploads and "?" in clean_msg:
                    # Asking which table an attached template belongs to is the right answer, not a failed change.
                    return respond(clean_msg)
                if validated_output is None:
                    return ChatResponse(
                        message=(
                            "I haven’t changed the saved draft yet. What specific value or scenario change should I apply?"
                            if current_scenario
                            else "I couldn’t create a scenario draft yet. Please retry your request."
                        ),
                        scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                    )
                return respond(clean_msg, validated_output)
        except Exception as e:
            response = getattr(e, "response", None)
            status_code = getattr(e, "status_code", None) or getattr(response, "status_code", None)
            logger.warning(
                "Pydantic AI agent call failed (error_type=%s, status_code=%s)",
                type(e).__name__,
                status_code,
            )
            error_str = str(e).lower()
            provider_name = provider.get("name") or provider.get("id") or "AI provider"
            if isinstance(e, (asyncio.TimeoutError, TimeoutError)) or "timeout" in error_str:
                return ChatResponse(
                    message=(
                        f"The AI model ({provider_name}) took longer than expected to complete its scenario design and timed out. "
                        "Please try sending your message again."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            if status_code == 429 or "spending cap" in error_str or "quota" in error_str or "resource_exhausted" in error_str:
                spend_msg = ""
                if "spending cap" in error_str:
                    spend_msg = " Google AI Studio reports that your project has exceeded its monthly spending cap (visit https://ai.studio/spend to adjust)."
                return ChatResponse(
                    message=(
                        f"{provider_name} turned the request away: your key or project has reached its rate limit, quota or spending cap.{spend_msg} "
                        "Wait a minute and try again, raise the limit in the provider's console, or choose another model in the model menu."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            if status_code in (401, 403):
                return ChatResponse(
                    message=(
                        f"{provider_name} didn't accept the saved key. "
                        "Check it, or enter it again, under Connections → AI models."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            if status_code == 404:
                return ChatResponse(
                    message=(
                        f"{provider_name} doesn't offer the model '{provider.get('model')}' to this key; it may be retired or restricted. "
                        "Choose another model from the model menu in the chat box."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            if status_code == 503:
                return ChatResponse(
                    message=(
                        f"{provider_name} is busy right now with model '{provider.get('model')}'. "
                        "Try again in a moment."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            if "usagelimit" in type(e).__name__.lower() or "usage limit" in error_str:
                return ChatResponse(
                    message=(
                        "I ran out of steps before the scenario was ready. "
                        "Please try again, or ask for fewer changes in one message."
                    ),
                    scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
                )
            from ..user_errors import log_failure
            reference = log_failure("a scenario chat reply", e, logger)
            return ChatResponse(
                message=(
                    f"I couldn’t {'change the scenario' if current_scenario else 'create a scenario'} because something went wrong while talking to the AI model. "
                    f"Try sending your message again; if it keeps happening, choose another model in the model menu (reference {reference})."
                ),
                scenario=current_scenario if current_scenario and _scenario_is_useful(current_scenario) else None,
            )

    no_model = None
    if provider.get("id") == "offline":
        no_model = "offline" if provider.get("preference") == "offline" else "none"
    return _heuristic_compile_scenario(prompt, current_scenario, conversation_context, no_model=no_model)


class DraftedCheck(BaseModel):
    """A rule in words turned into one check, or the reason it can't be one yet."""

    status: Literal["check", "document_review", "unclear"]
    meaning: str = Field(default="", description="The rule as one plain sentence, naming the tables and columns it tests.")
    check_json: Optional[str] = Field(
        default=None,
        description='status=check: the check as a JSON object, e.g. {"name": "born_before_enrollment", "kind": "temporal_order", "before": "Member.dob", "after": "Enrollment.coverage_start"}.',
    )
    review_table: Optional[str] = Field(default=None, description="status=document_review: the document table to read.")
    suggestions: List[str] = Field(default_factory=list, description="status=unclear: two or three specific rules in plain words.")


DRAFT_CHECK_PROMPT = """You turn one rule a user wrote in plain words into one machine-checkable check for their synthetic data scenario.
- status=check: give the check and its meaning, one plain sentence naming the tables and columns it tests, e.g. "Member date of birth is before Enrollment coverage start".
- status=document_review: only for what can't be checked from columns, about what a document's text says (e.g. "each note mentions the diagnosis"); give review_table, one of the scenario's document tables, and the meaning.
- status=unclear: the rule is vague ("realistic", "sensible") or names nothing in the scenario; give two or three specific rules in plain words that use the scenario's own tables and columns.
Use only tables and columns that exist.
Checks: """ + SYSTEM_PROMPT.split("10. checks:", 1)[1].split("Response formatting", 1)[0]


async def draft_check(text: str, scenario: ScenarioConfiguration, provider_selection: dict[str, Any]) -> dict[str, Any]:
    """One model call that turns a rule in words into a validated check (or document review, or suggestions)."""
    from pydantic_ai import ModelRetry
    from syda.llm import LLMClient

    agent = LLMClient(provider_model_config(provider_selection, max_tokens=2048)).create_agent(
        DraftedCheck, system_prompt=DRAFT_CHECK_PROMPT, retries=2,
    )
    schemas = scenario.schemas or {}
    documents = [name for name, schema in schemas.items() if isinstance(schema, dict) and schema.get("__template__")]

    valid: dict[str, ScenarioCheck] = {}

    @cast(Any, agent).output_validator
    def validate(reply: DraftedCheck) -> DraftedCheck:
        if reply.status == "check":
            if not reply.check_json:
                raise ModelRetry("status=check needs check_json: the check as a JSON object with name, kind and the fields for that kind.")
            try:
                check = ScenarioCheck.model_validate(json.loads(reply.check_json))
                check.validate_references({table: validate_schema(schema) for table, schema in schemas.items()})
            except Exception as error:
                raise ModelRetry(f"That check is not valid for this scenario: {error}. Fix it.") from None
            valid["check"] = check
        elif reply.status == "document_review" and reply.review_table not in documents:
            raise ModelRetry(f"review_table must be one of the document tables: {', '.join(documents) or 'none'}.")
        return reply

    tables = {
        table: [field for field in schema if not field.startswith("__")]
        for table, schema in schemas.items() if isinstance(schema, dict)
    }
    existing = [check.name for check in scenario.checks]
    result = await agent.run(
        f"Rule: {text}\n\nTables and columns: {json.dumps(tables)}\nDocument tables: {documents}\n"
        f"Existing check names (use a new one): {existing}"
    )
    output = result.output.model_dump(exclude={"check_json"})
    checked = valid.get("check")
    output["check"] = checked.model_dump(exclude_none=True, exclude_defaults=True) | {"name": checked.name, "kind": checked.kind} if checked else None
    return output
