"""Document types for Studio document tables, and the builder that wires them.

A document table is a schema with ``"__template__": true``: each generated row
becomes one PDF or HTML document, rendered from ``"__template_source__"`` in
syda's sandboxed Jinja environment. Fields shown from parent tables are bound
through ``"__foreign_keys__"`` to their ``Table.field`` source.

Each catalog type has a print-ready layout, the roles it looks for in parent
tables (a customer's name, an order total...) and the fields it generates
itself (an invoice number, an issue date...). ``build_document_table`` turns a
type, the table to attach to and the chosen fields into a complete schema, so
neither users nor the chat agent hand-write HTML or bindings.
"""

from __future__ import annotations

import html
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import jinja2
import jinja2.meta
import jinja2.sandbox

TABLE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
NUMERIC = {"integer", "int", "float", "number", "decimal"}
DATES = {"date", "datetime"}
# Field names too vague to show without their table, e.g. Customer.name -> customer_name.
GENERIC_NAMES = {
    "id", "name", "email", "phone", "address", "city", "state", "country", "zip", "zip_code",
    "postal_code", "status", "type", "category", "code", "title", "description", "notes",
    "date", "amount", "created_at", "updated_at",
}
PEOPLE = (
    r"customer|client|patient|member|user|person|applicant|borrower|employee|account|contact|"
    r"subscriber|policyholder|holder|guest|student|tenant|buyer|recipient|insured|beneficiary|party"
)
LONG_TEXT = re.compile(
    r"notes?$|body|summary|assessment|plan$|subjective|objective|findings|history|reason|comments?|"
    r"message|terms|obligations|instructions|narrative|description"
)
MONEY = re.compile(
    r"amount|total|price|cost|fee|balance|tax|vat|subtotal|discount|shipping|paid|due$|charge|"
    r"premium|principal|payment|credit|debit|refund|salary|value|limit"
)


@dataclass(frozen=True)
class Role:
    """A field a document type looks for in the attached table and its parents."""

    key: str
    section: str  # party | meta | items | details | totals | text
    matchers: tuple  # (field-name regex, table-name regex or None)
    kind: str = "any"  # any | text | number | date
    label: Optional[str] = None
    limit: int = 1
    attached_only: bool = False


@dataclass(frozen=True)
class OwnField:
    """A field the document generates itself, e.g. an invoice number."""

    name: str
    type: str
    label: str
    section: str  # meta | details | totals | text | signature | subject | letterhead
    description: str
    enum: tuple = ()
    strong: bool = False


@dataclass(frozen=True)
class DocumentType:
    key: str
    label: str
    description: str
    accent: str
    party_heading: str
    details_heading: str
    attach_hint: str  # tables this type usually attaches to
    roles: tuple
    own_fields: tuple
    layout: str = "standard"  # standard | billing | letter
    number_field: Optional[str] = None
    total_label: str = "Total"
    examples: tuple = field(default_factory=tuple)


def _role(key, section, *matchers, kind="any", label=None, limit=1, attached_only=False) -> Role:
    return Role(key, section, tuple(matchers), kind, label, limit, attached_only)


_NAME = r"^(full_)?name$"
_NAMED = (
    r"^(customer|client|buyer|patient|member|holder|account_holder|recipient|applicant|borrower|employee|"
    r"user|contact|subscriber|policyholder|insured|tenant|guest|student|company|business)_name$"
)


def _party_roles(label_prefix: str = "") -> tuple:
    return (
        _role("party_name", "party", (_NAME, PEOPLE), (_NAMED, None), (r"^(first|last)_name$", None), kind="text", limit=2),
        _role("party_email", "party", (r"(^|_)email(_address)?$", None), kind="text", label="Email"),
        _role("party_phone", "party", (r"(^|_)(phone|mobile|telephone)(_number)?$", None), kind="text", label="Phone"),
        _role(
            "party_address", "party",
            (r"(^|_)(address|street|address_line_?\d?|city|state|province|region|zip|zip_code|postal_code|postcode|country)$", None),
            kind="text", limit=5,
        ),
    )


_ATTACHED_DATE = _role("attached_date", "meta", (r"date|_at$|time|_on$", None), kind="date", attached_only=True)
_STATUS = _role("status", "details", (r"(^|_)status$", None), kind="text")


def _own(name, type_, label, section, description, enum=(), strong=False) -> OwnField:
    return OwnField(name, type_, label, section, description, tuple(enum), strong)


DOCUMENT_TYPES: Dict[str, DocumentType] = {
    doc.key: doc
    for doc in (
        DocumentType(
            key="invoice", label="Invoice",
            description="A bill for a sale or service, with line items, totals and payment terms.",
            accent="#1d4ed8", party_heading="Bill to", details_heading="Details",
            attach_hint=r"order|sale|purchase|booking|subscription|service|job|shipment|transaction|visit|appointment|claim",
            layout="billing", number_field="invoice_number", total_label="Total due",
            roles=(
                *_party_roles(),
                _ATTACHED_DATE,
                _role("item", "items", (r"^(product|item|service|plan|sku|description)(_name)?$", None),
                      (r"^name$", r"product|item|service|plan|sku|catalog|course|room|ticket"), kind="text", limit=2),
                _role("quantity", "items", (r"^(quantity|qty|units|unit_count|item_count|seats)$", None), kind="number", label="Qty"),
                _role("unit_price", "items", (r"^(unit_price|price|rate|unit_cost|price_per_unit)$", None), kind="number", label="Unit price"),
                _role("subtotal", "totals", (r"sub_?total", None), kind="number", label="Subtotal"),
                _role("discount", "totals", (r"discount", None), kind="number", label="Discount"),
                _role("shipping", "totals", (r"shipping|delivery_fee|freight", None), kind="number", label="Shipping"),
                _role("tax", "totals", (r"(^|_)(tax|vat|gst)(_amount)?$", None), kind="number", label="Tax"),
                _role("total", "totals", (r"^(total|total_amount|grand_total|order_total|amount_due|total_price|invoice_amount|net_amount|amount)$", None),
                      (r"amount|total", None), kind="number", label="Total due"),
                _role("currency", "meta", (r"currency", None), kind="text", label="Currency"),
                _STATUS,
            ),
            own_fields=(
                _own("invoice_number", "text", "Invoice no.", "meta", "Invoice number, e.g. INV-2026-00042; unique per invoice."),
                _own("issue_date", "date", "Issue date", "meta", "Date the invoice was issued, on or after the order or service date."),
                _own("due_date", "date", "Due date", "meta", "Payment due date, typically 14 to 30 days after issue_date."),
                _own("payment_terms", "text", "Payment terms", "details", "Short payment terms, e.g. Net 30 or Due on receipt.",
                     enum=("Due on receipt", "Net 15", "Net 30", "Net 45")),
                _own("notes", "text", "Notes", "text", "One or two friendly sentences thanking the customer or explaining how to pay."),
            ),
            examples=("an invoice for each order", "a PDF invoice per booking"),
        ),
        DocumentType(
            key="receipt", label="Receipt",
            description="Proof of payment for a purchase, with the amount paid and payment method.",
            accent="#047857", party_heading="Received from", details_heading="Details",
            attach_hint=r"payment|transaction|order|sale|purchase|donation|charge",
            layout="billing", number_field="receipt_number", total_label="Amount paid",
            roles=(
                *_party_roles(),
                _ATTACHED_DATE,
                _role("item", "items", (r"^(product|item|service|plan|sku|description)(_name)?$", None),
                      (r"^name$", r"product|item|service|plan|sku|catalog"), kind="text", limit=2),
                _role("quantity", "items", (r"^(quantity|qty|units|seats)$", None), kind="number", label="Qty"),
                _role("unit_price", "items", (r"^(unit_price|price|rate)$", None), kind="number", label="Unit price"),
                _role("tax", "totals", (r"(^|_)(tax|vat|gst)(_amount)?$", None), kind="number", label="Tax"),
                _role("total", "totals", (r"^(amount_paid|paid_amount|payment_amount|amount|total|total_amount|charge)$", None),
                      (r"amount|total|paid", None), kind="number", label="Amount paid"),
                _role("payment_method_linked", "meta", (r"payment_method|^method$|card_type|channel", None), kind="text", label="Payment method"),
                _role("currency", "meta", (r"currency", None), kind="text", label="Currency"),
                _STATUS,
            ),
            own_fields=(
                _own("receipt_number", "text", "Receipt no.", "meta", "Receipt number, e.g. RCPT-104233; unique per receipt."),
                _own("receipt_date", "date", "Receipt date", "meta", "Date the payment was received, on or after the purchase date."),
                _own("payment_method", "text", "Paid by", "meta", "How the customer paid.",
                     enum=("Credit card", "Debit card", "Bank transfer", "Cash", "Digital wallet")),
                _own("notes", "text", "Notes", "text", "A short thank-you line for the customer."),
            ),
            examples=("a receipt for every payment",),
        ),
        DocumentType(
            key="statement", label="Account statement",
            description="A periodic account summary with balances, credits and debits.",
            accent="#0f766e", party_heading="Account holder", details_heading="Account",
            attach_hint=r"account|customer|member|card|wallet|loan|policy|subscription|client",
            number_field="statement_number",
            roles=(
                *_party_roles(),
                _role("account_number", "details", (r"^(account_number|account_no|iban|card_number|member_number|customer_number|policy_number)$", None),
                      kind="any", label="Account number"),
                _role("account_type", "details", (r"(account_type|product|plan|tier)$", None), kind="text"),
                _role("balance", "details", (r"balance", None), kind="number", limit=2),
                _role("credit_limit", "details", (r"credit_limit|(^|_)limit$", None), kind="number"),
                _role("open_date", "details", (r"(open|opened|start|created)(_date|_at|_on)?$", None), kind="date"),
                _STATUS,
            ),
            own_fields=(
                _own("statement_number", "text", "Statement no.", "meta", "Statement reference, e.g. ST-2026-0412."),
                _own("statement_date", "date", "Statement date", "meta", "Date the statement was issued, after period_end."),
                _own("period_start", "date", "Period from", "meta", "First day of the statement period."),
                _own("period_end", "date", "Period to", "meta", "Last day of the statement period, about one month after period_start."),
                _own("opening_balance", "float", "Opening balance", "totals", "Balance at the start of the period."),
                _own("total_credits", "float", "Credits", "totals", "Sum of money paid in during the period; zero or more."),
                _own("total_debits", "float", "Debits", "totals", "Sum of money paid out during the period; zero or more."),
                _own("closing_balance", "float", "Closing balance", "totals",
                     "Balance at the end: opening_balance + total_credits - total_debits.", strong=True),
                _own("message", "text", "Message", "text", "One or two sentences about the account or this period."),
            ),
            examples=("a monthly statement per account",),
        ),
        DocumentType(
            key="letter", label="Letter",
            description="A formal letter to a person, e.g. a welcome, approval, denial or discharge letter.",
            accent="#334155", party_heading="To", details_heading="Reference details",
            attach_hint=r"application|claim|decision|underwriting|visit|encounter|admission|discharge|customer|patient|member|employee|applicant|policy|account",
            layout="letter",
            roles=(
                *_party_roles(),
                _ATTACHED_DATE,
                _role("decision", "details", (r"status|decision|outcome|result", None), kind="text", limit=2),
                _role("amount", "details", (r"amount|total|premium|balance|limit|salary", None), kind="number"),
            ),
            own_fields=(
                _own("sender_organization", "text", "From", "letterhead", "Name of the organization sending the letter."),
                _own("letter_date", "date", "Date", "meta", "Date the letter was written, after the event it refers to."),
                _own("subject", "text", "Subject", "subject", "Short subject line for the letter."),
                _own("body", "text", "Letter", "body",
                     "Two or three short paragraphs separated by blank lines, consistent with the referenced records."),
                _own("sender_name", "text", "Signed", "signature", "Full name of the person signing the letter."),
                _own("sender_title", "text", "Title", "signature", "Job title of the signer."),
            ),
            examples=("a welcome letter per customer", "a discharge letter per visit", "a decision letter per application"),
        ),
        DocumentType(
            key="clinical_note", label="Clinical note",
            description="A SOAP-style clinical note for a visit or encounter.",
            accent="#0e7490", party_heading="Patient", details_heading="Encounter",
            attach_hint=r"visit|encounter|admission|appointment|consult|procedure|episode|discharge",
            number_field="note_number",
            roles=(
                _role("party_name", "party", (_NAME, PEOPLE), (_NAMED, None), (r"^(first|last)_name$", None), kind="text", limit=2),
                _role("birth_date", "party", (r"birth|dob", None), kind="date", label="Date of birth"),
                _role("sex", "party", (r"^(sex|gender)$", None), kind="text"),
                _role("record_number", "party", (r"mrn|medical_record|^patient_id$|^member_id$", None), kind="any", label="Record no."),
                _ATTACHED_DATE,
                _role("clinician", "details", (r"(provider|physician|doctor|clinician|practitioner|attending)(_name)?$", None),
                      (r"^name$", r"provider|physician|doctor|clinician|practitioner"), kind="text", label="Clinician"),
                _role("department", "details", (r"department|specialty|ward|clinic|facility|location", None), kind="text"),
                _role("reason", "details", (r"reason|chief_complaint|complaint|symptom|visit_type|encounter_type", None), kind="text"),
                _role("diagnosis", "details", (r"diagnos|icd|condition", None), kind="any", limit=2),
                _role("medications", "details", (r"medication|drug|prescription", None), kind="text"),
                _role("allergies", "details", (r"allerg", None), kind="text"),
            ),
            own_fields=(
                _own("note_number", "text", "Note no.", "meta", "Note reference, e.g. CN-88213."),
                _own("note_date", "date", "Note date", "meta", "Date the note was written, on or after the visit."),
                _own("note_type", "text", "Note type", "meta", "Kind of clinical note.",
                     enum=("Progress note", "Consultation", "Discharge summary", "Follow-up")),
                _own("subjective", "text", "Subjective", "text", "Patient-reported symptoms and history, two or three sentences."),
                _own("objective", "text", "Objective", "text", "Examination findings and vital signs, two or three sentences."),
                _own("assessment", "text", "Assessment", "text", "Clinical assessment consistent with the diagnosis, one or two sentences."),
                _own("plan", "text", "Plan", "text", "Treatment plan and follow-up, one to three sentences."),
                _own("clinician_name", "text", "Signed", "signature", "Full name and credentials of the signing clinician, e.g. Dr. Ana Ruiz, MD."),
            ),
            examples=("a clinical note per visit", "a discharge summary per admission"),
        ),
        DocumentType(
            key="contract_summary", label="Contract summary",
            description="A one-page summary of an agreement: parties, key terms, obligations and termination.",
            accent="#92400e", party_heading="Parties", details_heading="Key terms",
            attach_hint=r"contract|agreement|policy|loan|lease|subscription|account|enrollment|disbursement|underwriting",
            number_field="summary_number",
            roles=(
                _role("party_name", "party", (_NAME, PEOPLE), (_NAMED, None), (r"^(first|last)_name$", None), kind="text", limit=2),
                _role("party_email", "party", (r"(^|_)email(_address)?$", None), kind="text", label="Email"),
                _role("counterparty", "party", (r"(provider|insurer|lender|vendor|supplier|company|carrier|landlord)(_name)?$", None), kind="text"),
                _role("start_date", "details", (r"(start|effective|begin|commence|issue|disbursement)(_date|_on)?$", None), kind="date"),
                _role("end_date", "details", (r"(end|expir|maturity|termination|renewal)(_date|_on)?", None), kind="date"),
                _role("value", "details", (r"amount|value|premium|principal|fee|price|limit|coverage", None), kind="number", limit=2),
                _role("rate", "details", (r"rate|interest|apr", None), kind="number"),
                _role("term", "details", (r"term|duration|months", None), kind="any"),
                _role("plan", "details", (r"plan|product|tier|coverage_type|^type$", None), kind="text"),
                _ATTACHED_DATE,
                _STATUS,
            ),
            own_fields=(
                _own("summary_number", "text", "Summary no.", "meta", "Summary reference, e.g. CS-2026-117."),
                _own("summary_date", "date", "Summary date", "meta", "Date the summary was prepared, after the agreement started."),
                _own("summary", "text", "Summary", "text", "Two or three sentences describing the agreement in plain language."),
                _own("key_obligations", "text", "Key obligations", "text", "The main obligations of each party, two or three sentences."),
                _own("termination_terms", "text", "Termination", "text", "How and when either party can end the agreement, one or two sentences."),
                _own("signatory_name", "text", "Prepared by", "signature", "Full name of the person who prepared the summary."),
            ),
            examples=("a contract summary per policy", "a loan agreement summary per disbursement"),
        ),
    )
}
CUSTOM = DocumentType(
    key="custom", label="Custom HTML",
    description="A plain, styled starting point that lists the chosen fields; edit its HTML afterwards.",
    accent="#475569", party_heading="", details_heading="Details", attach_hint=r".", roles=(), own_fields=(),
)


def document_type(key: str) -> DocumentType:
    if key == CUSTOM.key:
        return CUSTOM
    try:
        return DOCUMENT_TYPES[key]
    except KeyError:
        raise ValueError(f"Unknown document type '{key}'. Choose one of: {', '.join(DOCUMENT_TYPES)}, custom.") from None


def catalog() -> List[Dict[str, Any]]:
    """The document types, for the editor and the agent prompt."""
    return [
        {
            "key": doc.key, "label": doc.label, "description": doc.description,
            "defaultName": _default_table_name(doc), "attachHint": doc.attach_hint,
            "linkedRoles": sorted({role.key for role in doc.roles}),
            "ownFields": [{"name": own.name, "type": own.type, "label": own.label} for own in doc.own_fields],
        }
        for doc in [*DOCUMENT_TYPES.values(), CUSTOM]
    ]


# ---------------------------------------------------------------------------
# Schema helpers


def field_type(definition: Any) -> str:
    if isinstance(definition, str):
        return definition.lower()
    if isinstance(definition, Mapping):
        return str(definition.get("type", "text")).lower()
    return "text"


def schema_fields(schema: Mapping[str, Any]) -> Dict[str, Any]:
    return {name: value for name, value in schema.items() if not name.startswith("__")}


def foreign_keys(schema: Mapping[str, Any]) -> Dict[str, tuple]:
    """Field -> (table, field) for each declared foreign key, in any accepted shape."""
    from syda.scenarios._utils import _foreign_keys

    return _foreign_keys(schema)


def primary_key(table: str, schema: Mapping[str, Any]) -> Optional[str]:
    fields = schema_fields(schema)
    for name, definition in fields.items():
        if isinstance(definition, Mapping) and (
            definition.get("primary_key") or (definition.get("constraints") or {}).get("primary_key")
        ):
            return name
    for candidate in (f"{_snake(table)}_id", "id"):
        if candidate in fields:
            return candidate
    return next(iter(fields), None)


def _snake(name: str) -> str:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).replace("-", "_")
    return re.sub(r"_+", "_", snake).strip("_").lower()


def humanize(name: str) -> str:
    words = re.sub(r"_id$", " ID", name).replace("_", " ").strip()
    return words[:1].upper() + words[1:]


def _kind(name: str, definition: Any) -> str:
    type_ = field_type(definition)
    if type_ in DATES:
        return type_
    if type_ in NUMERIC:
        if MONEY.search(name.lower()) and not re.search(r"rate|count|quantity|qty|units|_id$|months|term", name.lower()):
            return "money"
        return "integer" if type_ in ("integer", "int") else "number"
    if type_ == "email":
        return "text"
    if LONG_TEXT.search(name.lower()):
        return "longtext"
    return "text"


def _kind_matches(role: Role, definition: Any) -> bool:
    type_ = field_type(definition)
    if role.kind == "number":
        return type_ in NUMERIC
    if role.kind == "date":
        return type_ in DATES
    if role.kind == "text":
        return type_ not in NUMERIC and type_ not in DATES
    return True


# ---------------------------------------------------------------------------
# Candidate fields: the attached table and its ancestors along foreign keys


def ancestry(schemas: Mapping[str, Mapping[str, Any]], table: str) -> List[tuple]:
    """(table, depth, path) for ``table`` and every table it reaches through foreign keys.

    ``path`` lists the (fk_field, parent_table, parent_field) hops from ``table``.
    """
    seen = {table: (0, [])}
    queue = [table]
    while queue:
        current = queue.pop(0)
        depth, path = seen[current]
        for fk_field, (parent, parent_field) in foreign_keys(schemas.get(current, {})).items():
            if parent in schemas and parent not in seen and not schemas[parent].get("__template__"):
                seen[parent] = (depth + 1, [*path, (fk_field, parent, parent_field)])
                queue.append(parent)
    return [(name, depth, path) for name, (depth, path) in seen.items()]


def candidate_fields(schemas: Mapping[str, Mapping[str, Any]], parent: str) -> List[Dict[str, Any]]:
    """Fields a document attached to ``parent`` can show, nearest table first."""
    candidates = []
    for table, depth, _ in ancestry(schemas, parent):
        keys = foreign_keys(schemas[table])
        pk = primary_key(table, schemas[table])
        for name, definition in schema_fields(schemas[table]).items():
            if name in keys or field_type(definition) == "foreign_key":
                continue  # a link; the table it points to is listed itself
            candidates.append({
                "source": f"{table}.{name}", "table": table, "field": name,
                "type": field_type(definition), "depth": depth, "primaryKey": name == pk,
            })
    return candidates


def _matches(role: Role, candidate: Mapping[str, Any], definition: Any, attached: str) -> int:
    """Rank of the first matcher the candidate satisfies (lower is better), or -1."""
    if role.attached_only and candidate["table"] != attached:
        return -1
    if not _kind_matches(role, definition):
        return -1
    for rank, (field_pattern, table_pattern) in enumerate(role.matchers):
        if re.search(field_pattern, candidate["field"].lower()) and (
            table_pattern is None or re.search(table_pattern, _snake(candidate["table"]))
        ):
            return rank
    return -1


def suggest_roles(doc: DocumentType, schemas: Mapping[str, Mapping[str, Any]], parent: str,
                  candidates: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """source -> role key for the fields a document type wants, best match first."""
    assigned: Dict[str, str] = {}
    for candidate in candidates:
        if candidate["table"] == parent and candidate["primaryKey"]:
            assigned[candidate["source"]] = "reference"
    for role in doc.roles:
        ranked = []
        for index, candidate in enumerate(candidates):
            if candidate["source"] in assigned:
                continue
            definition = schemas[candidate["table"]][candidate["field"]]
            rank = _matches(role, candidate, definition, parent)
            if rank >= 0:
                ranked.append((rank, candidate["depth"], index, candidate["source"]))
        for *_, source in sorted(ranked)[: role.limit]:
            assigned[source] = role.key
    return assigned


# ---------------------------------------------------------------------------
# Building the document table


def _default_table_name(doc: DocumentType) -> str:
    return "Document" if doc is CUSTOM else re.sub(r"[^A-Za-z0-9]", "", doc.label.title())


def default_table_name(doc_type: str) -> str:
    return _default_table_name(document_type(doc_type))


def _unique_table_name(name: str, schemas: Mapping[str, Any]) -> str:
    if name not in schemas:
        return name
    index = 2
    while f"{name}_{index}" in schemas:
        index += 1
    return f"{name}_{index}"


def _field_name(table: str, name: str, taken: set) -> str:
    base = f"{_snake(table)}_{name}" if name.lower() in GENERIC_NAMES or name in taken else name
    candidate, index = base, 2
    while candidate in taken:
        candidate, index = f"{base}_{index}", index + 1
    return candidate


def _copied_definition(definition: Any, source: str) -> Dict[str, Any]:
    copied = {"type": field_type(definition)} if isinstance(definition, str) else dict(definition)
    constraints = {
        key: value for key, value in (copied.get("constraints") or {}).items()
        if key not in ("primary_key", "unique")
    }
    copied.pop("primary_key", None)
    copied.pop("unique", None)
    if constraints:
        copied["constraints"] = constraints
    else:
        copied.pop("constraints", None)
    copied["description"] = f"Copied from {source}."
    return copied


def _own_definition(own: OwnField) -> Dict[str, Any]:
    definition: Dict[str, Any] = {"type": own.type, "description": own.description}
    constraints: Dict[str, Any] = {}
    if own.enum:
        constraints["enum"] = list(own.enum)
    if own.type in NUMERIC and own.name != "closing_balance" and own.name != "opening_balance":
        constraints["min"] = 0
    if constraints:
        definition["constraints"] = constraints
    return definition


def _binding_label(parent: str, candidate: Mapping[str, Any], field_name: str,
                   role_key: Optional[str], role: Optional[Role], own: Optional[OwnField]) -> str:
    parent_label = humanize(_snake(parent))
    if role_key == "reference":
        return f"{parent_label} ref."
    if own:
        return own.label
    if role_key == "attached_date" and candidate["field"].lower() in ("created_at", "created_on", "created_date"):
        return f"{parent_label} since" if re.search(PEOPLE, _snake(parent)) else f"{parent_label} date"
    if role and role.label:
        return role.label
    return humanize(field_name)


def _insert_after(steps: List[str], parent: str, name: str) -> List[str]:
    steps = [step for step in steps if step != name]
    if parent in steps:
        index = steps.index(parent) + 1
        return [*steps[:index], name, *steps[index:]]
    return [*steps, name]


def build_document_table(
    schemas: Mapping[str, Mapping[str, Any]],
    *,
    doc_type: str,
    parent: str,
    name: Optional[str] = None,
    output: str = "pdf",
    fields: Optional[Sequence[str]] = None,
    workflow: Sequence[str] = (),
    paths: Sequence[Mapping[str, Any]] = (),
    replace: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a document table attached to ``parent``: one document per ``parent`` row.

    ``fields`` lists ``Table.field`` sources to show; ``None`` picks the type's
    suggested fields. Returns the table name, its schema, the workflow and paths
    with the document placed after its parent, and the candidate fields with
    their suggested roles.
    """
    doc = document_type(doc_type)
    if parent not in schemas or schemas[parent].get("__template__"):
        raise ValueError(f"Choose a data table to attach the document to; '{parent}' is not one.")
    if output not in ("pdf", "html"):
        raise ValueError("Documents are rendered as 'pdf' or 'html'.")
    others = {table: schema for table, schema in schemas.items() if table != replace}
    name = (name or "").strip() or _unique_table_name(_default_table_name(doc), others)
    if not TABLE_NAME.fullmatch(name):
        raise ValueError("Document names may only use letters, digits, '_' and '-'.")
    if name in others:
        raise ValueError(f"A table named '{name}' already exists. Choose another name.")

    candidates = candidate_fields(schemas, parent)
    roles = suggest_roles(doc, schemas, parent, candidates)
    by_source = {candidate["source"]: candidate for candidate in candidates}
    if fields is None and doc is CUSTOM:
        fields = [candidate["source"] for candidate in candidates if candidate["table"] == parent]
    chosen = list(roles) if fields is None else list(dict.fromkeys(fields))
    unknown = [source for source in chosen if source not in by_source]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} cannot be shown: use fields of {parent} or the tables it links to.")
    chosen = [candidate["source"] for candidate in candidates if candidate["source"] in chosen]

    parent_key = primary_key(parent, schemas[parent])
    if parent_key is None:
        raise ValueError(f"{parent} has no fields to link a document to.")
    anchor = parent_key if parent_key not in ("id",) else f"{_snake(parent)}_id"
    # A chosen parent field with an own field's name replaces it: the data already exists.
    replaced = {
        own.name: own for own in doc.own_fields
        if any(by_source[source]["field"] == own.name for source in chosen)
    }
    own_fields = [own for own in doc.own_fields if own.name not in replaced]
    own_names = {own.name for own in own_fields}
    document_key = f"{_snake(name)}_id"
    if document_key in (anchor, *own_names):
        document_key = f"{_snake(name)}_document_id"
    taken = {document_key, anchor, *own_names}

    schema: Dict[str, Any] = {
        "__template__": True,
        "__document_type__": doc.key,
        "__output_file_type__": output,
        "__description__": f"One {doc.label.lower()} per {parent} record.",
        document_key: {"type": "integer", "constraints": {"primary_key": True}},
        anchor: "foreign_key",
    }
    links: Dict[str, str] = {anchor: f"{parent}.{parent_key}"}
    bindings: List[Dict[str, Any]] = []
    for source in chosen:
        candidate = by_source[source]
        definition = schemas[candidate["table"]][candidate["field"]]
        own = None
        if candidate["table"] == parent and candidate["field"] == parent_key:
            field_name = anchor
        else:
            own = replaced.pop(candidate["field"], None)
            field_name = own.name if own else _field_name(candidate["table"], candidate["field"], taken)
            taken.add(field_name)
            schema[field_name] = _copied_definition(definition, source)
            links[field_name] = source
        role_key = roles.get(source)
        role = next((item for item in doc.roles if item.key == role_key), None)
        section = "meta" if role_key == "reference" else own.section if own else role.section if role else "details"
        label = _binding_label(parent, candidate, field_name, role_key, role, own)
        bindings.append({
            "field": field_name, "source": source, "role": role_key, "section": section, "label": label,
            "kind": "integer" if role_key == "reference" and field_type(definition) in ("integer", "int")
            else _kind(field_name, definition),
        })
    for own in own_fields:
        schema[own.name] = _own_definition(own)
        bindings.append({
            "field": own.name, "source": None, "role": None, "section": own.section, "label": own.label,
            "kind": "longtext" if own.section in ("text", "body") else _kind(own.name, own.type), "strong": own.strong,
        })
    schema["__foreign_keys__"] = links
    schema["__template_source__"] = render_template(doc, bindings, parent=parent)

    return {
        "table": name,
        "schema": schema,
        "workflow": _insert_after(list(workflow), parent, name),
        "paths": [
            {**path, "steps": _insert_after(list(path.get("steps") or []), parent, name)}
            if parent in (path.get("steps") or []) else dict(path)
            for path in paths
        ],
        "candidates": [
            {**candidate, "role": roles.get(candidate["source"]), "checked": candidate["source"] in chosen}
            for candidate in candidates
        ],
        "bindings": bindings,
    }


def suggest_parent(doc_type: str, schemas: Mapping[str, Mapping[str, Any]], workflow: Sequence[str] = ()) -> Optional[str]:
    """The data table a document type most likely belongs to, e.g. Order for an invoice."""
    doc = document_type(doc_type)
    tables = [table for table in [*workflow, *schemas] if table in schemas and not schemas[table].get("__template__")]
    tables = list(dict.fromkeys(tables))
    hinted = [table for table in tables if re.search(doc.attach_hint, _snake(table))]
    if hinted:
        # The deepest hinted table sees the most parents, e.g. Order rather than Customer.
        return max(hinted, key=lambda table: (len(ancestry(schemas, table)), -tables.index(table)))
    return tables[-1] if tables else None


# ---------------------------------------------------------------------------
# Rendering the template source

_CSS = """
@page { size: A4; margin: 16mm 15mm 18mm; @bottom-right { content: "Page " counter(page) " of " counter(pages); font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 7.5pt; color: #94a3b8; } }
* { box-sizing: border-box; }
html { background: #ffffff; }
body { margin: 0; color: #1e293b; font-family: "Helvetica Neue", Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 10pt; line-height: 1.5; }
.page { max-width: 180mm; margin: 0 auto; }
table { border-collapse: collapse; width: 100%; }
th, td { text-align: left; vertical-align: top; }
.head td { padding: 0; }
.head .meta-cell { width: 46%; }
.kicker { margin: 0 0 2pt; color: ACCENT; font-size: 8pt; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
h1 { margin: 0; font-size: 22pt; line-height: 1.15; font-weight: 700; color: #0f172a; }
.number { margin: 4pt 0 0; color: #475569; font-size: 10pt; }
.rule { height: 3pt; margin: 12pt 0 16pt; background: ACCENT; border-radius: 2pt; }
.kv th { width: 44%; padding: 2.5pt 8pt 2.5pt 0; color: #64748b; font-weight: 400; font-size: 8.5pt; }
.kv td { padding: 2.5pt 0; font-weight: 600; word-break: break-word; }
.meta-cell .kv th { text-align: right; }
.meta-cell .kv td { text-align: right; }
.cols > tbody > tr > td { width: 50%; padding: 0 8pt 0 0; }
.cols > tbody > tr > td + td { padding: 0 0 0 8pt; }
.card { margin: 0 0 14pt; padding: 10pt 12pt; border: 1px solid #e2e8f0; border-radius: 6pt; background: #f8fafc; page-break-inside: avoid; }
h2 { margin: 0 0 6pt; color: ACCENT; font-size: 8pt; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.card p { margin: 0 0 2pt; }
.name { font-size: 11.5pt; font-weight: 700; color: #0f172a; }
.items { margin: 4pt 0 0; }
.items th { padding: 6pt 8pt; background: ACCENT; color: #ffffff; font-size: 8pt; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; }
.items td { padding: 8pt; border-bottom: 1px solid #e2e8f0; }
.items .num { text-align: right; white-space: nowrap; }
.item { font-weight: 600; }
.sub { color: #64748b; font-size: 8.5pt; }
.totals { width: 56%; margin: 10pt 0 14pt auto; }
.totals th { padding: 3pt 10pt 3pt 0; color: #475569; font-weight: 400; }
.totals td { padding: 3pt 0; text-align: right; white-space: nowrap; }
.totals .strong th, .totals .strong td { padding-top: 7pt; border-top: 2px solid ACCENT; color: #0f172a; font-size: 12pt; font-weight: 700; }
.block { margin: 0 0 12pt; page-break-inside: avoid; }
.prose { margin: 0; white-space: pre-line; }
.letterhead { margin: 0 0 18pt; padding: 0 0 10pt; border-bottom: 3pt solid ACCENT; }
.org { margin: 0; color: #0f172a; font-size: 16pt; font-weight: 700; }
.recipient { margin: 0 0 16pt; }
.recipient p { margin: 0; }
.subject { margin: 0 0 12pt; font-weight: 700; }
.letter-body { margin: 0 0 16pt; white-space: pre-line; }
.sign { margin: 22pt 0 14pt; page-break-inside: avoid; }
.sign .line { width: 60mm; margin: 22pt 0 4pt; border-top: 1px solid #94a3b8; }
.sign p { margin: 0; }
.muted { color: #64748b; }
.foot { margin-top: 18pt; padding-top: 8pt; border-top: 1px solid #e2e8f0; color: #94a3b8; font-size: 7.5pt; }
@media screen {
  html { background: #e2e8f0; }
  body { padding: 24px 12px; background: #e2e8f0; }
  .page { max-width: 210mm; padding: 16mm 15mm; background: #ffffff; box-shadow: 0 1px 4px rgba(15, 23, 42, .18); }
}
@media screen and (max-width: 640px) {
  body { padding: 0; font-size: 9.5pt; }
  .page { padding: 18px 16px; box-shadow: none; }
  h1 { font-size: 18pt; }
  .head td, .cols > tbody > tr > td, .cols > tbody > tr > td + td { display: block; width: 100%; padding: 0; }
  .head .meta-cell { margin-top: 10px; }
  .meta-cell .kv th, .meta-cell .kv td { text-align: left; }
  .kv th { width: 1%; white-space: nowrap; }
  .totals { width: 100%; }
}
"""


def _present(field_name: str) -> str:
    return f"{field_name} is defined and {field_name} is not none and {field_name}|string|trim != ''"


def _when(binding: Mapping[str, Any], inner: str) -> str:
    return f"{{% if {_present(binding['field'])} %}}{inner}{{% endif %}}"


def _any_present(bindings: Sequence[Mapping[str, Any]]) -> str:
    return " or ".join(f"({_present(binding['field'])})" for binding in bindings)


def _value(binding: Mapping[str, Any]) -> str:
    name, kind = binding["field"], binding["kind"]
    if kind == "money":
        return "{{ '{:,.2f}'.format(%s|float) }}" % name
    if kind == "integer":
        return "{{ %s|int if %s is number else %s }}" % (name, name, name)
    if kind == "date":
        return "{{ (%s|string)[:10] }}" % name
    if kind == "datetime":
        return "{{ (%s|string)[:16]|replace('T', ' ') }}" % name
    return "{{ %s }}" % name


def _kv(bindings: Sequence[Mapping[str, Any]]) -> str:
    rows = "".join(
        _when(binding, f"<tr><th>{html.escape(binding['label'])}</th><td>{_value(binding)}</td></tr>")
        for binding in bindings
    )
    return f'<table class="kv">{rows}</table>'


def _card(heading: str, body: str, bindings: Sequence[Mapping[str, Any]]) -> str:
    if not bindings:
        return ""
    title = f"<h2>{html.escape(heading)}</h2>" if heading else ""
    return f'{{% if {_any_present(bindings)} %}}<section class="card">{title}{body}</section>{{% endif %}}'


def _party(bindings: Sequence[Mapping[str, Any]]) -> str:
    names = [binding for binding in bindings if binding.get("role") == "party_name"]
    rest = [binding for binding in bindings if binding not in names]
    lines = ""
    if names:
        joined = " ".join(_when(binding, _value(binding)) for binding in names)
        lines += f'{{% if {_any_present(names)} %}}<p class="name">{joined}</p>{{% endif %}}'
    for binding in rest:
        label = "" if binding.get("role") in ("party_address", "party_email", "party_phone") else (
            f'<span class="muted">{html.escape(binding["label"])}:</span> '
        )
        lines += _when(binding, f"<p>{label}{_value(binding)}</p>")
    return lines


def _blocks(bindings: Sequence[Mapping[str, Any]]) -> str:
    return "".join(
        _when(binding, f'<section class="block"><h2>{html.escape(binding["label"])}</h2><p class="prose">{_value(binding)}</p></section>')
        for binding in bindings
    )


def _totals(bindings: Sequence[Mapping[str, Any]], total_label: str) -> str:
    if not bindings:
        return ""
    strong = [binding for binding in bindings if binding.get("strong") or binding.get("role") == "total"][-1:]
    rows = ""
    for binding in bindings:
        is_strong = binding in strong
        label = total_label if is_strong and binding.get("role") == "total" else binding["label"]
        css = ' class="strong"' if is_strong else ""
        rows += _when(binding, f"<tr{css}><th>{html.escape(label)}</th><td>{_value(binding)}</td></tr>")
    return f'{{% if {_any_present(bindings)} %}}<table class="totals">{rows}</table>{{% endif %}}'


def _items(bindings: Sequence[Mapping[str, Any]], reference: Optional[Mapping[str, Any]],
           totals: Sequence[Mapping[str, Any]], parent: str, attached_date: Optional[Mapping[str, Any]]) -> str:
    described = [binding for binding in bindings if binding.get("role") == "item"]
    quantity = next((binding for binding in bindings if binding.get("role") == "quantity"), None)
    unit_price = next((binding for binding in bindings if binding.get("role") == "unit_price"), None)
    amount = next((binding for binding in totals if binding.get("role") == "subtotal"), None) or next(
        (binding for binding in totals if binding.get("role") == "total"), None
    )
    parent_label = html.escape(humanize(_snake(parent)))
    if described:
        title = " &middot; ".join(_when(binding, _value(binding)) for binding in described)
    elif reference:
        title = f"{parent_label} {_when(reference, _value(reference))}"
    else:
        title = parent_label
    sub = []
    if described and reference:
        sub.append(_when(reference, f"{parent_label} {_value(reference)}"))
    if attached_date:
        sub.append(_when(attached_date, f"{html.escape(attached_date['label'])} {_value(attached_date)}"))
    sub_html = f'<div class="sub">{" ".join(sub)}</div>' if sub else ""
    head = "<th>Description</th>"
    cells = f'<td><div class="item">{title}</div>{sub_html}</td>'
    for binding, label in ((quantity, "Qty"), (unit_price, "Unit price"), (amount, "Amount")):
        if binding:
            head += f'<th class="num">{label}</th>'
            cells += f'<td class="num">{_when(binding, _value(binding))}</td>'
    return f'<table class="items"><thead><tr>{head}</tr></thead><tbody><tr>{cells}</tr></tbody></table>'


def _signature(bindings: Sequence[Mapping[str, Any]], closing: str = "") -> str:
    if not bindings:
        return ""
    lines = "".join(
        _when(binding, ('<p class="name">' if index == 0 else "<p>") + f"{_value(binding)}</p>")
        for index, binding in enumerate(bindings)
    )
    opener = f"<p>{html.escape(closing)}</p>" if closing else ""
    return f'<section class="sign">{opener}<div class="line"></div>{lines}</section>'


def _footer(title: str, number: Optional[Mapping[str, Any]]) -> str:
    reference = _when(number, f" {_value(number)}") if number else ""
    return (
        f'<footer class="foot">{html.escape(title)}{reference} &middot; '
        "Synthetic document generated as test data; it does not describe a real person or transaction.</footer>"
    )


def render_template(doc: DocumentType, bindings: Sequence[Mapping[str, Any]], *, parent: str, title: Optional[str] = None) -> str:
    """Jinja/HTML source for a document type and its field bindings.

    Every placeholder is a field of the document table, and each one is
    wrapped in a condition so a missing value hides its row instead of
    rendering "None".
    """
    title = title or doc.label
    by_section: Dict[str, List[Mapping[str, Any]]] = {}
    for binding in bindings:
        by_section.setdefault(binding["section"], []).append(binding)
    section = lambda key: by_section.get(key, [])  # noqa: E731
    number = next((binding for binding in bindings if binding["field"] == doc.number_field), None)
    reference = next((binding for binding in bindings if binding.get("role") == "reference"), None)
    attached_date = next((binding for binding in bindings if binding.get("role") == "attached_date"), None)
    meta = [binding for binding in section("meta") if binding is not number]
    css = _CSS.replace("ACCENT", doc.accent)
    kicker = f'<p class="kicker">{html.escape(doc.label)}</p>' if title != doc.label else ""

    if doc.layout == "letter":
        letterhead = section("letterhead")
        org = (
            f'<p class="org">{_when(letterhead[0], _value(letterhead[0]))}'
            f'{{% if not ({_present(letterhead[0]["field"])}) %}}{html.escape(title)}{{% endif %}}</p>'
            if letterhead else f'<p class="org">{html.escape(title)}</p>'
        )
        names = [binding for binding in section("party") if binding.get("role") == "party_name"]
        greeting = (
            "Dear " + " ".join(_when(binding, _value(binding)) for binding in names)
            + f'{{% if not ({_any_present(names)}) %}}Sir or Madam{{% endif %}},'
            if names else "Dear Sir or Madam,"
        )
        subjects = "".join(_when(binding, f'<p class="subject">Re: {_value(binding)}</p>') for binding in section("subject"))
        body = "".join(_when(binding, f'<div class="letter-body">{_value(binding)}</div>') for binding in section("body"))
        content = (
            f'<header class="letterhead"><table class="head"><tr><td>{kicker}{org}</td>'
            f'<td class="meta-cell">{_kv(meta)}</td></tr></table></header>'
            f'<section class="recipient">{_party(section("party"))}</section>'
            f"{subjects}<p>{greeting}</p>{body}"
            f'{_signature(section("signature"), "Sincerely,")}'
            f'{_card(doc.details_heading, _kv(section("details")), section("details"))}'
            f'{_blocks(section("text"))}'
        )
    else:
        number_line = _when(number, f'<p class="number">No. {_value(number)}</p>') if number else ""
        party = _card(doc.party_heading, _party(section("party")), section("party"))
        details = _card(doc.details_heading, _kv(section("details")), section("details"))
        columns = (
            f'<table class="cols"><tr><td>{party}</td><td>{details}</td></tr></table>'
            if party and details else party + details
        )
        items = (
            _items(section("items"), reference, section("totals"), parent, attached_date)
            if doc.layout == "billing" else ""
        )
        content = (
            f'<table class="head"><tr><td>{kicker}<h1>{html.escape(title)}</h1>{number_line}</td>'
            f'<td class="meta-cell">{_kv(meta)}</td></tr></table><div class="rule"></div>'
            f"{columns}{items}{_totals(section('totals'), doc.total_label)}"
            f"{_blocks(section('text'))}{_signature(section('signature'))}"
        )
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>{html.escape(title)}</title>\n<style>{css}</style>\n</head>\n"
        f'<body>\n<div class="page">\n{content}\n{_footer(title, number)}\n</div>\n</body>\n</html>\n'
    )


# ---------------------------------------------------------------------------
# Validation and previews

_SANDBOX = jinja2.sandbox.SandboxedEnvironment(autoescape=True)


def template_problems(table: str, schema: Mapping[str, Any]) -> List[str]:
    """Plain-language problems with a document table's template, if any."""
    source = schema.get("__template_source__")
    if not isinstance(source, str):
        return [f"Document table '{table}' needs inline HTML in __template_source__."]
    try:
        parsed = _SANDBOX.parse(source)
        _SANDBOX.compile(source)  # also catches unknown filters and tests
    except jinja2.TemplateSyntaxError as error:  # TemplateAssertionError included
        message = str(error.message).rstrip(".")
        return [f"The {table} template has a template syntax error on line {error.lineno}: {message}."]
    fields = set(schema_fields(schema)) | set(schema.get("__line_items__") or {})
    return [
        f"The {table} template uses {{{{ {name} }}}} but the table has no '{name}' field."
        for name in sorted(jinja2.meta.find_undeclared_variables(parsed) - fields)
    ]


_SAMPLE_TEXT = {
    "notes": "Thank you for your business. Payment can be made by bank transfer or card.",
    "message": "Thank you for banking with us. Your account remained in good standing this period.",
    "body": (
        "Thank you for your recent request. We have reviewed the details on file and are pleased to confirm "
        "the outcome described below.\n\nIf anything looks incorrect, reply to this letter or contact us using "
        "the reference above and we will help straight away."
    ),
    "subject": "Confirmation of your request",
    "subjective": "Reports two days of mild headache and fatigue. No fever. Sleeping poorly.",
    "objective": "BP 128/82, HR 76, temperature 36.8 °C. Alert and oriented; no focal deficits.",
    "assessment": "Tension-type headache, likely related to poor sleep. No red-flag features.",
    "plan": "Sleep hygiene advice, simple analgesia as needed. Review in two weeks if not improving.",
    "summary": "A twelve-month agreement covering the services listed below at the stated monthly fee.",
    "key_obligations": "The provider delivers the service as described; the customer pays each invoice within 30 days.",
    "termination_terms": "Either party may end the agreement with 30 days' written notice.",
}


_SAMPLE_NUMBERS = {
    "opening_balance": 1200.0, "total_credits": 350.0, "total_debits": 300.5, "closing_balance": 1249.5,
}


def _sample_value(name: str, definition: Any, index: int = 0) -> Any:
    lower, type_ = name.lower(), field_type(definition)
    if lower in _SAMPLE_NUMBERS:
        return _SAMPLE_NUMBERS[lower]
    if type_ == "foreign_key" or (type_ in NUMERIC and (lower.endswith("_id") or lower == "id")):
        return 1040 + index
    enum = (definition.get("constraints") or {}).get("enum") if isinstance(definition, Mapping) else None
    if enum:
        return enum[index % len(enum)]
    if lower in _SAMPLE_TEXT:
        return _SAMPLE_TEXT[lower]
    if type_ in DATES:
        if re.search(r"birth|dob", lower):
            return "1984-06-12"
        if re.search(r"created|since|open|start", lower):
            return "2025-11-04"
        # Later fields get later dates, so a document's own dates follow its parent's.
        day = min(28, 2 + index * 2) if not re.search(r"due|end|expir", lower) else 28
        return f"2026-03-{day:02d}" + ("T10:30:00" if type_ == "datetime" else "")
    if type_ in NUMERIC:
        if re.search(r"rate|interest|apr", lower):
            return 4.9
        if re.search(r"quantity|qty|units|count|seats|months|term", lower):
            return 2
        return [1249.5, 89.0, 12.75, 310.4][index % 4]
    if re.search(r"number|_no$|reference|code", lower):
        return f"{re.sub('[^A-Z]', '', name.title())[:3] or 'REF'}-2026-{1040 + index:05d}"
    if "email" in lower or type_ == "email":
        return "jordan.lee@example.com"
    if re.search(r"phone|mobile", lower):
        return "+1 555 0142"
    if re.search(r"address|street", lower):
        return "18 Harbour Street"
    if "city" in lower:
        return "Springfield"
    if re.search(r"state|province|region", lower):
        return "OR"
    if re.search(r"zip|postal|postcode", lower):
        return "97477"
    if "country" in lower:
        return "United States"
    if re.search(r"(^|_)(first)_name$", lower):
        return "Jordan"
    if re.search(r"(^|_)(last)_name$", lower):
        return "Lee"
    if re.search(r"organization|company|org", lower):
        return "Northwind Services"
    if re.search(r"clinician|physician|doctor|provider", lower):
        return "Dr. Ana Ruiz, MD"
    if re.search(r"sender_name|signatory|prepared", lower):
        return "Morgan Patel"
    if re.search(r"job_title|position|role|(sender|signatory|contact|author)_title", lower):
        return "Customer Relations Manager"
    if re.search(r"book|novel", lower) and "title" in lower:
        return "The Midnight Garden"
    if "title" in lower:
        return f"Sample {humanize(name).lower()}"
    if re.search(r"name$", lower):
        return "Jordan Lee"
    if re.search(r"status", lower):
        return "Approved"
    if re.search(r"^(sex|gender)$", lower):
        return "Female"
    if lower.endswith("_type") or lower == "type":
        return "Standard"
    if re.search(r"diagnos", lower):
        return "Tension-type headache (G44.2)"
    if LONG_TEXT.search(lower):
        return "Sample text for this field."
    return humanize(name)


def sample_row(schema: Mapping[str, Any]) -> Dict[str, Any]:
    return {name: _sample_value(name, definition, index) for index, (name, definition) in enumerate(schema_fields(schema).items())}


def preview_html(table: str, schema: Mapping[str, Any], row: Optional[Mapping[str, Any]] = None) -> str:
    """Render a document table's template with sample values in syda's sandbox."""
    from syda.templates import TemplateProcessor

    problems = template_problems(table, schema)
    if problems:
        raise ValueError(" ".join(problems))
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "template.html"
        source.write_text(schema["__template_source__"], encoding="utf-8")
        try:
            return TemplateProcessor().render_jinja2_template(str(source), dict(row or sample_row(schema)))
        except ValueError as error:
            cause = error.__context__ or error
            raise ValueError(f"The {table} template could not be rendered: {cause}") from None
