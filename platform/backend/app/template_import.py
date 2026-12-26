"""Turn an uploaded sample document into a document table.

Two routes:

* A fillable PDF form keeps the user's own file. Each form field becomes a
  table field, and every generated row fills a copy of the form.
* Anything else (a flat PDF, a photo or scan, a Word file, HTML) is rebuilt
  by the configured AI model as an HTML template with ``{{ field }}``
  placeholders, styled to match the sample.

The sample itself is never stored; only a fillable form's blank file is kept,
with any values it arrived with cleared.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import io
import logging
import os
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence

from pydantic import BaseModel, Field

from .document_templates import (
    NUMERIC,
    TABLE_NAME,
    _copied_definition,
    _insert_after,
    _snake,
    _unique_table_name,
    candidate_fields,
    field_type,
    foreign_keys,
    humanize,
    preview_html,
    primary_key,
    schema_fields,
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PAGES = 3
MAX_FORM_FIELDS = 300
MAX_IMAGE_PIXELS = 40_000_000
IMAGE_SIDE = 1600
MAX_TEXT = 20_000
FIELD_TYPES = ("text", "integer", "number", "date", "datetime", "boolean", "email", "phone", "address")
FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,59}$")
LINE_VARIABLE = "items"
logger = logging.getLogger(__name__)

# Values that change per document; seen in a template's fixed text they are left over from the sample.
_LEFTOVER = re.compile(
    r"(?<![\w.,])\$?\d{1,3}(?:,\d{3})*\.\d{2}(?![\d%])"  # amounts like 26.13 or $1,850.00
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"  # dates
)

FORM_DIR = Path(os.getenv("TEMPLATE_DATA_DIR", str(Path(os.getenv("JOB_DATA_DIR", "data/jobs")) / "templates")))


class TemplateImportError(ValueError):
    """A problem the person can fix, in plain language."""


# ---------------------------------------------------------------------------
# Reading the upload


@dataclass
class FormField:
    number: int
    name: str  # fully qualified PDF field name
    kind: Literal["text", "checkbox", "radio", "choice"]
    options: List[str] = field(default_factory=list)
    on_state: Optional[str] = None
    page: int = 0
    rect: Optional[tuple] = None


@dataclass
class Sample:
    kind: Literal["pdf", "form", "image", "docx", "html"]
    filename: str
    images: List[bytes] = field(default_factory=list)  # PNG pages shown to the model
    text: str = ""
    form_fields: List[FormField] = field(default_factory=list)
    form_pdf: Optional[bytes] = None  # the blank form, values cleared
    page_count: int = 1


def read_sample(data: bytes, filename: str) -> Sample:
    """Recognise and read an uploaded sample. Raises TemplateImportError."""
    if not data:
        raise TemplateImportError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise TemplateImportError("Choose a file under 8 MB.")
    filename = Path(filename or "sample").name[:120]
    if data.startswith(b"%PDF-"):
        return _read_pdf(data, filename)
    if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff" or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        return Sample(kind="image", filename=filename, images=[_normalise_image(data)])
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftyphevc"):
        raise TemplateImportError("HEIC photos aren't supported. Export the photo as JPEG or PNG and upload that.")
    if data[:2] == b"PK":
        return _read_docx(data, filename)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = ""
    if re.search(r"<(html|body|div|table|p)\b", text[:5000], re.IGNORECASE):
        return Sample(kind="html", filename=filename, text=text[:MAX_TEXT * 3])
    raise TemplateImportError("Upload a PDF, a JPEG or PNG photo, a Word (.docx) file or an HTML file.")


def _normalise_image(data: bytes) -> bytes:
    """Decode, cap and re-encode an image as PNG; this also drops EXIF metadata such as location."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            image.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
            if image.mode not in ("RGB", "L"):
                image = image.convert("RGB")
            out = io.BytesIO()
            image.save(out, format="PNG", optimize=True)
            return out.getvalue()
    except Image.DecompressionBombError:
        raise TemplateImportError("This image is too large. Upload a smaller photo or scan.") from None
    except Exception:
        raise TemplateImportError("This image could not be read. Try a JPEG or PNG.") from None


def _read_pdf(data: bytes, filename: str) -> Sample:
    import pypdfium2 as pdfium
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise TemplateImportError("This PDF is password-protected. Upload an unprotected copy.")
        form_fields = _form_fields(reader)
    except TemplateImportError:
        raise
    except (PdfReadError, Exception):
        raise TemplateImportError("This PDF could not be read. Try exporting it again.") from None

    try:
        document = pdfium.PdfDocument(data)
    except Exception:
        raise TemplateImportError("This PDF could not be read. Try exporting it again.") from None
    try:
        page_count = len(document)
        images: List[bytes] = []
        texts: List[str] = []
        for index in range(min(page_count, MAX_PAGES)):
            page = document[index]
            width, height = page.get_size()
            scale = min(2.0, IMAGE_SIDE / max(width, height, 1))
            image = page.render(scale=scale).to_pil().convert("RGB")
            marks = [item for item in form_fields if item.page == index and item.rect]
            if marks:
                image = _outline_fields(image, marks, scale, height)
            out = io.BytesIO()
            image.save(out, format="PNG", optimize=True)
            images.append(out.getvalue())
            textpage = page.get_textpage()
            texts.append(textpage.get_text_range())
    finally:
        document.close()
    text = "\n\n".join(f"--- Page {number} ---\n{content.strip()}" for number, content in enumerate(texts, start=1))
    if form_fields:
        return Sample(
            kind="form", filename=filename, images=images, text=text[:MAX_TEXT],
            form_fields=form_fields, form_pdf=_blank_form(data, form_fields), page_count=page_count,
        )
    if not text.strip() and not images:
        raise TemplateImportError("This PDF has no pages.")
    return Sample(kind="pdf", filename=filename, images=images, text=text[:MAX_TEXT], page_count=page_count)


def _qualified_name(annotation: Any) -> Optional[str]:
    parts = []
    node = annotation
    for _ in range(20):
        if node is None:
            break
        title = node.get("/T")
        if title is not None:
            parts.append(str(title))
        parent = node.get("/Parent")
        node = parent.get_object() if parent is not None else None
    return ".".join(reversed(parts)) or None


def _inherited(annotation: Any, key: str) -> Any:
    node = annotation
    for _ in range(20):
        if node is None:
            return None
        if key in node:
            return node[key]
        parent = node.get("/Parent")
        node = parent.get_object() if parent is not None else None
    return None


def _form_fields(reader: Any) -> List[FormField]:
    """Fillable fields in page order: text boxes, checkboxes, radio groups and choice lists."""
    if "/AcroForm" not in reader.trailer["/Root"]:
        return []
    found: Dict[str, FormField] = {}
    for page_index, page in enumerate(reader.pages):
        for reference in page.get("/Annots") or []:
            annotation = reference.get_object()
            if annotation.get("/Subtype") != "/Widget":
                continue
            name = _qualified_name(annotation)
            kind_key = _inherited(annotation, "/FT")
            flags = int(_inherited(annotation, "/Ff") or 0)
            if not name or kind_key not in ("/Tx", "/Btn", "/Ch"):
                continue
            if kind_key == "/Btn" and flags & (1 << 16):  # push button
                continue
            if flags & 1:  # read-only
                continue
            states = [str(state) for state in ((annotation.get("/AP") or {}).get("/N") or {}).keys() if str(state) != "/Off"]
            rect = tuple(float(value) for value in annotation.get("/Rect") or ()) or None
            if name in found:
                item = found[name]
                if item.kind == "radio":
                    item.options.extend(state.lstrip("/") for state in states if state.lstrip("/") not in item.options)
                continue
            if kind_key == "/Tx":
                item = FormField(number=0, name=name, kind="text")
            elif kind_key == "/Ch":
                options = []
                for option in _inherited(annotation, "/Opt") or []:
                    option = option.get_object() if hasattr(option, "get_object") else option
                    options.append(str(option[0] if isinstance(option, list) else option))
                item = FormField(number=0, name=name, kind="choice", options=options[:50])
            elif flags & (1 << 15):
                item = FormField(number=0, name=name, kind="radio", options=[state.lstrip("/") for state in states])
            else:
                item = FormField(number=0, name=name, kind="checkbox", on_state=states[0] if states else "/Yes")
            item.page = page_index
            item.rect = rect if rect and len(rect) == 4 else None
            found[name] = item
            if len(found) > MAX_FORM_FIELDS:
                raise TemplateImportError(f"This form has more than {MAX_FORM_FIELDS} fields.")
    for number, item in enumerate(found.values(), start=1):
        item.number = number
    return list(found.values())


def _outline_fields(image: Any, fields: Sequence[FormField], scale: float, page_height: float) -> Any:
    """Outline each fillable field with its number so the model can tell them apart."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for item in fields:
        x1, y1, x2, y2 = item.rect
        box = (min(x1, x2) * scale, (page_height - max(y1, y2)) * scale, max(x1, x2) * scale, (page_height - min(y1, y2)) * scale)
        draw.rectangle(box, outline=(220, 38, 38), width=2)
        label = str(item.number)
        draw.rectangle((box[0], box[1] - 12, box[0] + 7 * len(label) + 4, box[1]), fill=(220, 38, 38))
        draw.text((box[0] + 2, box[1] - 12), label, fill=(255, 255, 255))
    return image


def _blank_form(data: bytes, fields: Sequence[FormField]) -> bytes:
    """The form with every value cleared, so the stored copy holds no one's data.

    Text and choice fields get fresh, empty appearances; the old ones (which
    draw the old values) are dropped along with any other unreferenced object.
    """
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import NameObject

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    empty = {item.name: "" for item in fields if item.kind in ("text", "choice")}
    if empty:
        writer.update_page_form_field_values(None, empty, auto_regenerate=False)
    for page in writer.pages:
        for reference in page.get("/Annots") or []:
            annotation = reference.get_object()
            if annotation.get("/Subtype") != "/Widget" or _inherited(annotation, "/FT") != "/Btn":
                continue
            annotation[NameObject("/AS")] = NameObject("/Off")
            for target in (annotation, (annotation.get("/Parent") or annotation).get_object()):
                if "/V" in target:
                    target[NameObject("/V")] = NameObject("/Off")
    writer.compress_identical_objects(remove_duplicates=False, remove_unreferenced=True)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _read_docx(data: bytes, filename: str) -> Sample:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise TemplateImportError("Upload a PDF, a JPEG or PNG photo, a Word (.docx) file or an HTML file.")
            if sum(info.file_size for info in archive.infolist()) > 60 * 1024 * 1024:
                raise TemplateImportError("This Word file is too large.")
    except zipfile.BadZipFile:
        raise TemplateImportError("This Word file could not be read.") from None
    from docx import Document

    try:
        document = Document(io.BytesIO(data))
    except Exception:
        raise TemplateImportError("This Word file could not be read.") from None
    return Sample(kind="docx", filename=filename, text=_docx_outline(document)[:MAX_TEXT])


def _docx_outline(document: Any) -> str:
    """The Word file as simple HTML: paragraphs with their style, alignment and emphasis, and tables."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    parts: List[str] = []
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            runs = []
            for run in paragraph.runs:
                text = html.escape(run.text)
                if not text:
                    continue
                if run.bold:
                    text = f"<b>{text}</b>"
                if run.italic:
                    text = f"<i>{text}</i>"
                size = run.font.size.pt if run.font.size else None
                if size:
                    text = f'<span style="font-size:{size:g}pt">{text}</span>'
                runs.append(text)
            if not runs:
                continue
            align = paragraph.alignment
            style = f' style="text-align:{str(align).split(".")[-1].split(" ")[0].lower()}"' if align is not None else ""
            parts.append(f'<p data-style="{html.escape(paragraph.style.name)}"{style}>{"".join(runs)}</p>')
        elif tag == "tbl":
            table = Table(child, document)
            rows = []
            for row in table.rows[:60]:
                cells = "".join(f"<td>{html.escape(cell.text)}</td>" for cell in row.cells)
                rows.append(f"<tr>{cells}</tr>")
            parts.append(f'<table border="1">{"".join(rows)}</table>')
    section = document.sections[0] if document.sections else None
    page = ""
    if section is not None and section.page_width and section.page_height:
        page = f"<!-- page {section.page_width.mm:.0f}mm x {section.page_height.mm:.0f}mm -->\n"
    return page + "\n".join(parts)


# ---------------------------------------------------------------------------
# Stored forms


def form_path(user_id: Any, digest: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
        raise TemplateImportError("This document's form file reference is not valid.")
    return FORM_DIR / str(user_id) / f"{digest}.pdf"


def save_form(user_id: Any, pdf: bytes) -> str:
    digest = hashlib.sha256(pdf).hexdigest()
    path = form_path(user_id, digest)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(pdf)
        os.replace(temporary, path)
    return digest


def load_form(user_id: Any, digest: str) -> bytes:
    path = form_path(user_id, digest)
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise TemplateImportError(
            "The uploaded PDF form for this document isn't in this workspace. Upload the form again."
        ) from None


def fill_form(pdf: bytes, form: Mapping[str, Any], row: Mapping[str, Any]) -> bytes:
    """One filled copy of a stored form for a generated row."""
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf)))
    values: Dict[str, Any] = {}
    for table_field, spec in (form.get("fields") or {}).items():
        value = row.get(table_field)
        kind = spec.get("kind", "text")
        if kind == "checkbox":
            values[spec["pdf"]] = (spec.get("on") or "/Yes") if _truthy(value) else "/Off"
        elif kind == "radio":
            values[spec["pdf"]] = f"/{value}" if value not in (None, "") else "/Off"
        else:
            values[spec["pdf"]] = "" if value is None else _form_text(value)
    # Flattened: values are drawn into the page, so every viewer, printer and
    # OCR tool sees the same filled document.
    writer.update_page_form_field_values(None, values, auto_regenerate=False, flatten=True)
    writer.remove_annotations(subtypes="/Widget")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "y", "1", "x", "on", "checked")
    return bool(value)


def _form_text(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}" if value != int(value) or abs(value) >= 1 else f"{value:g}"
    return str(value)


# ---------------------------------------------------------------------------
# What the model returns


class ImportedField(BaseModel):
    name: str = Field(description="snake_case placeholder name")
    type: Literal["text", "integer", "number", "date", "datetime", "boolean", "email", "phone", "address"] = "text"
    description: str = Field(description="What realistic value to generate, with format and range")
    source: Optional[str] = Field(default=None, description="'Table.field' from the linked tables, or null when the document adds it")
    options: Optional[List[str]] = Field(default=None, description="Allowed values, when only a few are possible")
    examples: List[str] = Field(default_factory=list, description="One to three invented, realistic values in the sample's format; never values copied from the sample")


class ImportedLineItems(BaseModel):
    table: Optional[str] = Field(default=None, description="Existing child table to list, or null to add a new one")
    new_table_name: Optional[str] = Field(default=None, description="Name for the new table, e.g. ReceiptLine")
    fields: List[ImportedField] = Field(default_factory=list, description="Fields of the new table, or of the existing table with examples for previews")
    min_rows: int = Field(default=1, ge=1, le=50)
    max_rows: int = Field(default=5, ge=1, le=50)


class RebuiltTemplate(BaseModel):
    title: str = Field(description="What the document is, e.g. 'Explanation of benefits'")
    html: str = Field(description="The complete HTML document with Jinja placeholders")
    fields: List[ImportedField]
    line_items: Optional[ImportedLineItems] = None
    notes: List[str] = Field(default_factory=list, description="Anything from the sample that could not be reproduced, e.g. a logo image")


class FormFieldMapping(BaseModel):
    number: int
    name: str
    type: Literal["text", "integer", "number", "date", "datetime", "boolean", "email", "phone", "address"] = "text"
    description: str
    source: Optional[str] = None
    example: Optional[str] = Field(default=None, description="An invented, realistic value; never one written on the form")


class FormMapping(BaseModel):
    title: str
    fields: List[FormFieldMapping]


REBUILD_PROMPT = """You rebuild a sample business document as a reusable HTML template for a synthetic data tool. Each generated record fills one copy of the template, so every copy must look like the sample but show that record's values.

Rules:
1. Match the sample's look closely: page size and margins, header and footer, column grid, boxes, borders and rules, shading, font style (serif, sans-serif or monospace), sizes, weights, colours, alignment, letter-spacing and uppercase labels. Put all CSS in one <style> block.
2. No scripts, external files, web fonts, images or url(). Draw a logo as styled text or a simple inline <svg>. Only these fonts exist: 'DejaVu Sans', 'DejaVu Serif', 'DejaVu Sans Mono'; end every font-family with one of them.
3. Set @page from the sample: size A4 or Letter with suitable margins, or a narrow till receipt such as `@page { size: 80mm 260mm; margin: 4mm }`. Also give the body that paper's width (e.g. `body { width: 72mm; margin: 0 auto }` for a receipt) so on-screen previews match.
4. The renderer is WeasyPrint. Prefer tables and block layout; avoid CSS grid and position: fixed.
5. Keep fixed wording as text: the issuer's name and address, headings, labels, column headers, legal fine print, contact lines. Replace every value that changes from one document to the next (people's names, addresses, IDs, account and claim numbers, dates, amounts, codes, statuses, messages) with a placeholder {{ field_name }}. Never keep personal data from the sample.
6. List every placeholder in `fields` with a snake_case name, a type and a description a generator can follow (format, typical range, style, e.g. "Member ID: a letter followed by 9 digits"). Use `options` when only a few values are possible (e.g. claim status). Give `examples`: one to three invented values in the sample's format (for rows, three different ones) so previews look real. Never copy the sample's values into examples.
7. When one of the linked tables below already holds a value, set `source` to "Table.field" and keep the field's type. Use null for values the document itself adds (document number, issue date, messages, codes).
8. A table or list whose rows belong to the record (purchased items of an order, claim service lines, invoice lines, transactions on a statement) MUST become one loop, even when the sample shows a single row or always the same rows: {% for line in items %} ... {{ line.some_field }} ... {% endfor %}. Describe them in `line_items`: name an existing child table listed below when it fits (use its field names), otherwise propose `new_table_name` and its `fields`. Do not list loop fields in the top-level `fields`. Exception: a single table row that shows the record itself is not a list. When the row's columns match the record's own fields in the linked tables (e.g. one order row with its book, date and amount on a slip made for each order), fill it with top-level fields sourced from that record and use no loop.
9. Compute totals and counts from the rows instead of adding fields for them (a count is {{ items|length }}), e.g. {% set ns = namespace(total=0) %}{% for line in items %}{% set ns.total = ns.total + (line.quantity or 0) * (line.unit_price or 0) %}{% endfor %}{{ '%.2f'|format(ns.total) }}. Derive line amounts the same way when the sample shows quantity and price.
10. Any value may be missing: format numbers as {{ '%.2f'|format(value or 0) }}, never call methods on a value that might be empty, and use {% if value %} for optional lines.
11. Dates arrive as 'YYYY-MM-DD' text. Print them as they are or rearrange with slicing, e.g. {{ (d or '')[5:7] }}/{{ (d or '')[8:10] }}/{{ (d or '')[:4] }}.
12. Return the complete HTML document, starting with <!DOCTYPE html>."""

FORM_PROMPT = """The page images show a fillable PDF form. Each fillable field is outlined in red with its number. For every numbered field, give:
- name: a short snake_case name for what the field holds (e.g. member_id, date_of_service, patient_signature_date)
- type: text, integer, number, date, datetime, boolean (checkboxes), email, phone or address
- description: what realistic value to generate, with format and range
- source: "Table.field" when one of the linked tables below already holds that value, otherwise null
- example: an invented realistic value for previews (never one from the form).
Use the printed labels next to each box to decide. Return one entry per numbered field."""


def _linked_tables_text(schemas: Mapping[str, Mapping[str, Any]], parent: str) -> str:
    lines = []
    for candidate in candidate_fields(schemas, parent):
        lines.append(f"- {candidate['source']} ({candidate['type']})")
    return "\n".join(lines) or "(none)"


def child_tables(schemas: Mapping[str, Mapping[str, Any]], parent: str) -> Dict[str, str]:
    """Data tables with a foreign key to ``parent``'s key: table -> that foreign key field."""
    parent_key = primary_key(parent, schemas[parent])
    children: Dict[str, str] = {}
    for table, schema in schemas.items():
        if table == parent or schema.get("__template__"):
            continue
        for fk_field, (target, target_field) in foreign_keys(schema).items():
            if target == parent and target_field == parent_key:
                children[table] = fk_field
                break
    return children


def _children_text(schemas: Mapping[str, Mapping[str, Any]], parent: str) -> str:
    lines = []
    for table, fk_field in child_tables(schemas, parent).items():
        fields = ", ".join(
            f"{name} ({field_type(definition)})" for name, definition in schema_fields(schemas[table]).items()
            if name != fk_field
        )
        lines.append(f"- {table}: {fields}")
    return "\n".join(lines) or "(none)"


def rebuild_prompt(sample: Sample, schemas: Mapping[str, Mapping[str, Any]], parent: str) -> str:
    kind = {"pdf": "a PDF", "image": "a photo or scan", "docx": "a Word file (shown as simplified HTML)",
            "html": "an HTML file", "form": "a PDF form"}[sample.kind]
    prompt = (
        f"One document is made for each {parent} row.\n\n"
        f"Linked tables (values a document can show):\n{_linked_tables_text(schemas, parent)}\n\n"
        f"Child tables of {parent} that can fill a repeating section:\n{_children_text(schemas, parent)}\n\n"
        f"The sample is {kind}"
    )
    if sample.images:
        prompt += f"; {len(sample.images)} page image(s) follow"
    if sample.page_count > len(sample.images):
        prompt += f" (only the first {len(sample.images)} of {sample.page_count} pages are shown)"
    prompt += "."
    if sample.text.strip():
        label = "Its markup" if sample.kind in ("html", "docx") else "Its text"
        prompt += f"\n\n{label}:\n```\n{sample.text}\n```"
    return prompt


def form_prompt(sample: Sample, schemas: Mapping[str, Mapping[str, Any]], parent: str) -> str:
    fields = "\n".join(
        f"{item.number}. {item.kind}" + (f" (options: {', '.join(item.options[:12])})" if item.options else "")
        + f" — PDF name '{item.name}', page {item.page + 1}"
        for item in sample.form_fields
    )
    return (
        f"One filled form is made for each {parent} row.\n\n"
        f"Linked tables (values a form can show):\n{_linked_tables_text(schemas, parent)}\n\n"
        f"Numbered form fields:\n{fields}\n\nForm text:\n```\n{sample.text}\n```"
    )


# ---------------------------------------------------------------------------
# Building the document table


def _clean_name(name: str, taken: set, fallback: str = "field") -> str:
    cleaned = _snake(re.sub(r"[^A-Za-z0-9_]+", "_", name or "")) or fallback
    if not cleaned[0].isalpha():
        cleaned = f"f_{cleaned}"
    cleaned = cleaned[:60]
    candidate, suffix = cleaned, 2
    while candidate in taken:
        candidate = f"{cleaned[:56]}_{suffix}"
        suffix += 1
    return candidate


def _table_name(title: str, schemas: Mapping[str, Any], requested: Optional[str]) -> str:
    if requested and requested.strip():
        name = requested.strip()
        if not TABLE_NAME.fullmatch(name):
            raise TemplateImportError("Document names may only use letters, digits, '_' and '-'.")
        if name in schemas:
            raise TemplateImportError(f"A table named '{name}' already exists. Choose another name.")
        return name
    words = re.findall(r"[A-Za-z0-9]+", title or "") or ["Uploaded", "Document"]
    base = "".join(word[:1].upper() + word[1:] for word in words)[:40]
    if not base[0].isalpha():
        base = f"Doc{base}"
    return _unique_table_name(base, schemas)


def _own_definition(item: ImportedField, strict: bool = False) -> Dict[str, Any]:
    """A generated field. Only a PDF form's own choices are a strict list; values the model
    suggests are guidance in the description, so a guess can't make a run fail validation."""
    type_ = item.type if item.type in FIELD_TYPES else "text"
    description = item.description.strip()[:400] or humanize(item.name)
    definition: Dict[str, Any] = {"type": type_, "description": description}
    options = [str(option)[:80] for option in (item.options or []) if str(option).strip()][:30]
    if options and type_ not in ("boolean", "date", "datetime"):
        if strict:
            definition["constraints"] = {"enum": options}
        else:
            definition["description"] = f"{description.rstrip('.')}. Typically one of: {', '.join(options)}."[:600]
            if type_ in NUMERIC:
                definition["constraints"] = {"min": 0}
    elif type_ in NUMERIC:
        definition["constraints"] = {"min": 0}
    return definition


def _repeat_ceiling(scenario: Mapping[str, Any], schemas: Mapping[str, Mapping[str, Any]], table: str) -> int:
    """Most rows ``table`` can have in one lifecycle instance (mirrors scenario_definition)."""
    ranges = scenario.get("rowsPerInstance") or {}
    workflow = [step for step in scenario.get("workflow") or [] if step in schemas]
    seen: set = set()

    def ceiling(name: str) -> int:
        if name in seen:
            return 1
        seen.add(name)
        row_range = ranges.get(name)
        if row_range:
            return int(row_range.get("max") or row_range.get("min") or 1)
        parents = {parent for parent, _ in foreign_keys(schemas.get(name, {})).values()}
        index = workflow.index(name) if name in workflow else len(workflow)
        for earlier in reversed(workflow[:index]):
            if earlier in parents:
                value = ceiling(earlier)
                if value > 1:
                    return value
        return 1

    return ceiling(table)


def build_imported_table(
    scenario: Mapping[str, Any],
    *,
    parent: str,
    title: str,
    fields: Sequence[ImportedField],
    template_html: Optional[str] = None,
    line_items: Optional[ImportedLineItems] = None,
    form: Optional[Dict[str, Any]] = None,
    name: Optional[str] = None,
    output: str = "pdf",
) -> Dict[str, Any]:
    """Add a document table built from an upload to ``scenario``.

    Returns the table name, its schema, and the scenario's updated schemas,
    workflow, paths and row ranges (a new line-item table may be added).
    """
    schemas: Dict[str, Dict[str, Any]] = dict(scenario.get("schemas") or {})
    if parent not in schemas or schemas[parent].get("__template__"):
        raise TemplateImportError(f"Choose a data table to attach the document to; '{parent}' is not one.")
    parent_key = primary_key(parent, schemas[parent])
    if parent_key is None:
        raise TemplateImportError(f"{parent} has no fields to link a document to.")
    table = _table_name(title, schemas, name)
    candidates = {candidate["source"]: candidate for candidate in candidate_fields(schemas, parent)}
    anchor = parent_key if parent_key != "id" else f"{_snake(parent)}_id"
    document_key = f"{_snake(table)}_id"
    if document_key == anchor:
        document_key = f"{_snake(table)}_document_id"
    taken = {document_key, anchor}
    schema: Dict[str, Any] = {
        "__template__": True,
        "__document_type__": "pdf_form" if form else "uploaded",
        "__output_file_type__": "pdf" if form else output,
        "__description__": f"One {title.strip().lower() or 'document'} per {parent} record, in the uploaded layout.",
        document_key: {"type": "integer", "constraints": {"primary_key": True}},
        anchor: "foreign_key",
    }
    links: Dict[str, str] = {anchor: f"{parent}.{parent_key}"}
    renames: Dict[str, str] = {}
    for item in fields:
        field_name = _clean_name(item.name, taken)
        if field_name != item.name:
            renames[item.name] = field_name
        taken.add(field_name)
        source = (item.source or "").strip()
        if source and source in candidates:
            candidate = candidates[source]
            schema[field_name] = _copied_definition(schemas[candidate["table"]][candidate["field"]], source)
            links[field_name] = source
        else:
            schema[field_name] = _own_definition(item, strict=form is not None)

    preview_row = _typed_examples(fields, renames, 0)
    workflow = list(scenario.get("workflow") or [])
    paths = [dict(path) for path in scenario.get("paths") or []]
    ranges = dict(scenario.get("rowsPerInstance") or {})
    new_tables: Dict[str, Dict[str, Any]] = {}
    loops = _undeclared_loops(template_html, set(schema_fields(schema)) | set(renames)) if template_html else {}
    if loops and line_items is None:
        raise TemplateImportError(
            f"The template loops over '{next(iter(loops))}', but line_items is empty; describe those rows in line_items."
        )
    if len(loops) > 1:
        raise TemplateImportError(f"Use one loop for the repeating rows; the template loops over {', '.join(sorted(loops))}.")
    variable = next(iter(loops), LINE_VARIABLE)
    targets = loops.get(variable) or ["line"]
    if line_items is not None and template_html is not None:
        if variable not in loops:
            raise TemplateImportError("line_items is set, but the template has no {% for line in items %} loop over those rows.")
        children = child_tables(schemas, parent)
        if line_items.table and line_items.table in children:
            schema["__line_items__"] = {variable: {"table": line_items.table, "key": children[line_items.table]}}
        else:
            if not line_items.fields:
                raise TemplateImportError("The repeating rows need fields or an existing table.")
            line_table = _table_name(line_items.new_table_name or f"{table}Line", {**schemas, table: {}}, None)
            line_key = f"{_snake(line_table)}_id"
            line_fk = anchor if anchor != line_key else f"{_snake(parent)}_ref"
            line_schema: Dict[str, Any] = {
                "__description__": f"Rows listed on each {title.strip().lower() or 'document'}.",
                line_key: {"type": "integer", "constraints": {"primary_key": True}},
                line_fk: "foreign_key",
            }
            line_taken = {line_key, line_fk}
            for item in line_items.fields:
                line_field = _clean_name(item.name, line_taken)
                line_taken.add(line_field)
                if line_field != item.name:
                    for target in targets:
                        template_html = re.sub(rf"\b{re.escape(target)}\.{re.escape(item.name)}\b", f"{target}.{line_field}", template_html)
                line_schema[line_field] = _own_definition(item)
            line_schema["__foreign_keys__"] = {line_fk: f"{parent}.{parent_key}"}
            ceiling = _repeat_ceiling(scenario, schemas, parent)
            low = max(line_items.min_rows, ceiling)
            high = min(1000, max(low, line_items.max_rows * ceiling))
            ranges[line_table] = {"min": low, **({"max": high} if high != low else {})}
            new_tables[line_table] = line_schema
            workflow = _insert_after(workflow, parent, line_table)
            paths = [
                {**path, "steps": _insert_after(list(path.get("steps") or []), parent, line_table)}
                if parent in (path.get("steps") or []) else path
                for path in paths
            ]
            schema["__line_items__"] = {variable: {"table": line_table, "key": line_fk}}
    schema["__foreign_keys__"] = links
    if line_items is not None and "__line_items__" in schema:
        line_names = {}
        line_table_schema = (new_tables.get(schema["__line_items__"][variable]["table"])
                             or schemas.get(schema["__line_items__"][variable]["table"]) or {})
        known = set(schema_fields(line_table_schema))
        for item in line_items.fields:
            cleaned = _clean_name(item.name, set())
            line_names[item.name] = cleaned if cleaned in known else item.name
        rows = [_typed_examples(line_items.fields, line_names, index) for index in range(3)]
        rows = [{key: value for key, value in row.items() if key in known} for row in rows]
        if any(rows):
            preview_lines = {variable: rows}
        else:
            preview_lines = {}
    else:
        preview_lines = {}
    if preview_row or preview_lines:
        schema["__preview__"] = {"row": preview_row, "lines": preview_lines}
    if form is not None:
        schema["__form__"] = form
        schema["__template_source__"] = _form_summary_html(title, schema)
    else:
        for old, new in renames.items():
            template_html = re.sub(rf"(?<![\w.]){re.escape(old)}(?!\w)", new, template_html)
        schema["__template_source__"] = template_html

    # The document comes after its parent, and after the rows it lists.
    anchor_step = next(iter(new_tables), parent)
    workflow = _insert_after(workflow, anchor_step, table)
    paths = [
        {**path, "steps": _insert_after(list(path.get("steps") or []), anchor_step, table)}
        if anchor_step in (path.get("steps") or []) else path
        for path in paths
    ]
    all_schemas = {**schemas, **new_tables, table: schema}
    return {
        "table": table,
        "schema": schema,
        "schemas": all_schemas,
        "newTables": sorted(new_tables),
        "workflow": workflow,
        "paths": paths,
        "rowsPerInstance": ranges,
    }


def _undeclared_loops(template_html: str, declared: set) -> Dict[str, List[str]]:
    """Loops over a name that is not a field, e.g. {% for line in items %}: name -> loop variable names."""
    import jinja2
    from jinja2 import nodes
    from jinja2.sandbox import SandboxedEnvironment

    try:
        parsed = SandboxedEnvironment().parse(template_html)
    except jinja2.TemplateSyntaxError:
        return {}  # reported by template_problems
    loops: Dict[str, List[str]] = {}
    for loop in parsed.find_all(nodes.For):
        if isinstance(loop.iter, nodes.Name) and loop.iter.name not in declared:
            target = [node.name for node in loop.target.find_all(nodes.Name)] if not isinstance(loop.target, nodes.Name) else [loop.target.name]
            loops.setdefault(loop.iter.name, [])
            loops[loop.iter.name].extend(name for name in target if name not in loops[loop.iter.name])
    return loops


def _typed_examples(fields: Sequence[ImportedField], renames: Mapping[str, str], index: int) -> Dict[str, Any]:
    """The ``index``-th invented example of each field, as its type, keyed by the field's table name."""
    row: Dict[str, Any] = {}
    for item in fields:
        examples = item.examples or (_description_examples(item.description) if item.type == "text" else [])
        if not examples:
            continue
        raw = str(examples[index % len(examples)]).strip()[:200]
        value: Any = raw
        if item.type in ("integer", "number"):
            number = re.sub(r"[^\d.\-]", "", raw)
            try:
                value = int(float(number)) if item.type == "integer" else float(number)
            except ValueError:
                continue
        elif item.type == "boolean":
            value = _truthy(raw)
        row[renames.get(item.name, item.name)] = value
    return row


def _description_examples(description: str) -> List[str]:
    """Examples a description gives, e.g. "(e.g., 'Office visit', 'Lipid panel')"."""
    match = re.search(r"(?i)\b(?:e\.g\.|for example|such as|like)\s*,?\s*(.+?)(?:\)|$)", description or "")
    if not match:
        return []
    quoted = [a or b for a, b in re.findall(r"'([^']{1,60})'|\"([^\"]{1,60})\"", match.group(1))]
    return quoted[:3]


def _drop_copied_examples(result: "RebuiltTemplate", sample_text: str) -> None:
    """Remove examples that repeat text from the sample, which may be someone's real data."""
    text = re.sub(r"\s+", " ", sample_text or "").lower()
    if not text.strip():
        return
    fields = list(result.fields) + list(result.line_items.fields if result.line_items else [])
    for item in fields:
        item.examples = [
            example for example in item.examples
            if len(str(example).strip()) < 4 or re.sub(r"\s+", " ", str(example)).strip().lower() not in text
        ]


def _form_summary_html(title: str, schema: Mapping[str, Any]) -> str:
    rows = "".join(
        f"<tr><th>{html.escape(humanize(name))}</th><td>{{{{ {name} if {name} is not none else '' }}}}</td></tr>"
        for name in schema_fields(schema)
    )
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>"
        f"{html.escape(title)}</title><style>body{{font-family:'DejaVu Sans',sans-serif;font-size:11pt}}"
        "th{text-align:left;padding:4px 12px 4px 0;color:#555}td{padding:4px 0}</style></head>"
        f"<body><h1>{html.escape(title)}</h1><table>{rows}</table></body></html>\n"
    )


def heuristic_form_mapping(sample: Sample, schemas: Mapping[str, Mapping[str, Any]], parent: str) -> FormMapping:
    """Name form fields after their PDF names when no model is configured."""
    by_field = {}
    for candidate in candidate_fields(schemas, parent):
        by_field.setdefault(candidate["field"], candidate)
    mapped = []
    for item in sample.form_fields:
        name = _snake(re.sub(r"[^A-Za-z0-9]+", "_", item.name.rsplit(".", 1)[-1])) or f"field_{item.number}"
        candidate = by_field.get(name)
        type_ = "boolean" if item.kind == "checkbox" else "text"
        mapped.append(FormFieldMapping(
            number=item.number, name=name, type=candidate["type"] if candidate and candidate["type"] in FIELD_TYPES else type_,
            description=f"{humanize(name)} as written on the form.", source=candidate["source"] if candidate else None,
        ))
    title = Path(sample.filename).stem.replace("_", " ").replace("-", " ").strip() or "Form"
    return FormMapping(title=title, fields=mapped)


def form_spec(sample: Sample, mapping: FormMapping) -> tuple[List[ImportedField], Dict[str, Dict[str, Any]], List[str]]:
    """Table fields for a form mapping and the field -> PDF field links, in form order."""
    by_number = {item.number: item for item in mapping.fields}
    fields: List[ImportedField] = []
    specs: Dict[str, Dict[str, Any]] = {}
    taken: set = set()
    for form_field in sample.form_fields:
        mapped = by_number.get(form_field.number)
        name = _clean_name(mapped.name if mapped else f"field_{form_field.number}", taken)
        taken.add(name)
        type_ = "boolean" if form_field.kind == "checkbox" else (mapped.type if mapped else "text")
        if form_field.kind in ("radio", "choice") and type_ == "boolean":
            type_ = "text"
        fields.append(ImportedField(
            name=name, type=type_,
            examples=[mapped.example] if mapped and mapped.example else [],
            description=(mapped.description if mapped else humanize(name)),
            source=(mapped.source if mapped and form_field.kind == "text" else None),
            options=form_field.options or None,
        ))
        spec: Dict[str, Any] = {"pdf": form_field.name, "kind": form_field.kind}
        if form_field.on_state:
            spec["on"] = form_field.on_state
        specs[name] = spec
    return fields, specs, list(specs)


def line_sample_rows(schemas: Mapping[str, Mapping[str, Any]], schema: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Three sample rows for each repeating section, for previews."""
    from .document_templates import _sample_value

    rows: Dict[str, List[Dict[str, Any]]] = {}
    for variable, spec in (schema.get("__line_items__") or {}).items():
        child = schemas.get(spec.get("table"), {})
        rows[variable] = [
            {name: _sample_value(name, definition, index + offset) for index, (name, definition) in enumerate(schema_fields(child).items())}
            for offset in range(3)
        ]
    return rows


def preview(table: str, schema: Mapping[str, Any], schemas: Mapping[str, Mapping[str, Any]], *, empty: bool = False) -> str:
    """Render the template with sample values, or with every value missing when ``empty``."""
    from .document_templates import sample_row

    examples = schema.get("__preview__") if isinstance(schema.get("__preview__"), dict) else {}
    row: Dict[str, Any] = {name: None for name in schema_fields(schema)} if empty else {
        **sample_row(schema),
        **{key: value for key, value in (examples.get("row") or {}).items() if key in schema_fields(schema)},
    }
    lines = {**line_sample_rows(schemas, schema), **{
        variable: [{**base, **given} for base, given in zip(line_sample_rows(schemas, schema).get(variable, [{}] * len(values)), values)]
        for variable, values in (examples.get("lines") or {}).items() if isinstance(values, list) and values
    }}
    if empty:
        lines = {variable: [{key: None for key in values[0]}] if values else [] for variable, values in lines.items()}
    row.update(lines)
    return preview_html(table, schema, row)


def encode_pdf(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ---------------------------------------------------------------------------
# The whole import


def _agent(provider: Mapping[str, Any], output_type: Any, system_prompt: str) -> Any:
    from syda.llm import LLMClient

    from .provider_settings import model_max_tokens, provider_model_config

    return LLMClient(provider_model_config(dict(provider), max_tokens=model_max_tokens())).create_agent(
        output_type, system_prompt=system_prompt, retries=2
    )


def _model_failure(error: Exception) -> TemplateImportError:
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        return TemplateImportError("Your AI model rejected the request. Check its key in Connections.")
    if status == 429:
        return TemplateImportError("Your AI model is busy or out of quota. Try again in a minute.")
    if type(error).__name__ in ("UnexpectedModelBehavior", "ToolRetryError"):
        return TemplateImportError("The AI model couldn't produce a working template from this sample. Try a clearer scan or another page.")
    from .user_errors import log_failure
    reference = log_failure("reading a template sample with the AI model", error, logger)
    return TemplateImportError(f"The AI model couldn't read this sample. Try again, or try a PDF (reference {reference}).")


async def _run_model(agent: Any, prompt: str, images: Sequence[bytes]) -> Any:
    from pydantic_ai import BinaryContent

    content: List[Any] = [prompt, *(BinaryContent(data=image, media_type="image/png") for image in images)]
    result = await agent.run(content)
    return result.output


async def import_sample(
    sample: Sample,
    scenario: Mapping[str, Any],
    *,
    parent: str,
    provider: Mapping[str, Any],
    name: Optional[str] = None,
    output: str = "pdf",
    store_form: Any = None,
) -> Dict[str, Any]:
    """Build a document table from a sample. ``store_form(pdf) -> digest`` keeps a fillable form's blank file."""
    from pydantic_ai import ModelRetry

    schemas = dict(scenario.get("schemas") or {})
    if parent not in schemas or schemas[parent].get("__template__"):
        raise TemplateImportError("Choose the data table that gets one document per row.")
    has_model = bool(provider.get("agent_model"))
    notes: List[str] = []

    if sample.kind == "form":
        mapping = None
        if has_model:
            agent = _agent(provider, FormMapping, FORM_PROMPT)
            try:
                mapping = await _run_model(agent, form_prompt(sample, schemas, parent), sample.images)
            except Exception:
                notes.append("The AI model couldn't label the form's fields, so they're named after the form's own field names.")
        else:
            notes.append("No AI model is connected, so the form's fields are named after the form's own field names.")
        mapping = mapping or heuristic_form_mapping(sample, schemas, parent)

        def build_form() -> Dict[str, Any]:
            fields, specs, _ = form_spec(sample, mapping)
            digest = store_form(sample.form_pdf) if store_form else hashlib.sha256(sample.form_pdf or b"").hexdigest()
            built = build_imported_table(
                scenario, parent=parent, title=mapping.title, fields=fields,
                form={"file": digest, "fields": specs}, name=name,
            )
            preview_pdf = fill_form(sample.form_pdf or b"", built["schema"]["__form__"], _form_preview_row(built["schema"]))
            return {**built, "kind": "form", "title": mapping.title, "notes": notes, "previewPdf": encode_pdf(preview_pdf),
                    "previewHtml": None}

        # Filling a form can take seconds; in a thread, other requests keep being answered.
        return await asyncio.to_thread(build_form)

    if not has_model:
        raise TemplateImportError(
            "Connect an AI model in Connections to rebuild a template from a sample. Fillable PDF forms work without one."
        )

    def assemble(result: RebuiltTemplate) -> Dict[str, Any]:
        built = build_imported_table(
            scenario, parent=parent, title=result.title, fields=result.fields,
            template_html=result.html, line_items=result.line_items, name=name, output=output,
        )
        if "{{" not in built["schema"]["__template_source__"]:
            raise TemplateImportError("The template has no placeholders; replace the sample's values with {{ field }} placeholders.")
        built["previewHtml"] = preview(built["table"], built["schema"], built["schemas"])
        preview(built["table"], built["schema"], built["schemas"], empty=True)
        return built

    agent = _agent(provider, RebuiltTemplate, REBUILD_PROMPT)
    leftovers_reported: List[str] = []
    rows_asked: List[bool] = []

    @agent.output_validator
    def _works(result: RebuiltTemplate) -> RebuiltTemplate:
        try:
            assemble(result)
        except ValueError as error:  # includes TemplateImportError
            logger.warning("Template rebuild attempt refused: %s", error)
            raise ModelRetry(f"{error} Fix the template and return the whole result again.") from None
        if result.line_items is None and not rows_asked and _has_row_table(result.html):
            rows_asked.append(True)
            raise ModelRetry(
                "The template has a table with a header row and several body rows but no loop. If those rows are items, "
                "services, charges or transactions, they must be one {% for line in items %} loop described in line_items, "
                "with totals computed from it. If they are fixed labels, return the same result again."
            )
        leftovers = leftover_values(result.html)
        if len(leftovers) >= 2 and not leftovers_reported:
            # Asked once; a second answer that keeps some is accepted with a note.
            leftovers_reported.extend(leftovers)
            logger.warning("Template rebuild attempt kept %d sample values", len(leftovers))
            raise ModelRetry(
                "The template still shows the sample's own values as fixed text: "
                + ", ".join(leftovers[:15])
                + ". Replace each with a placeholder; put item, service or transaction rows in the items loop and compute totals from it."
                " Return the whole result again."
            )
        return result

    prompt = rebuild_prompt(sample, schemas, parent)
    try:
        result = await _run_model(agent, prompt, sample.images)
    except Exception as error:
        status = getattr(error, "status_code", None)
        # Some compatible endpoints take text only; retry without the page images when there is text.
        if sample.images and sample.text.strip() and status in (400, 404, 415, 422):
            try:
                result = await _run_model(agent, prompt, [])
                notes.append("Your AI model doesn't read images, so the layout was rebuilt from the text alone.")
            except Exception as retry_error:
                raise _model_failure(retry_error) from None
        else:
            logger.warning("Template rebuild failed: %s", type(error).__name__)
            raise _model_failure(error) from None
    _drop_copied_examples(result, sample.text)
    built = await asyncio.to_thread(assemble, result)
    remaining = leftover_values(result.html)
    if len(remaining) >= 2:
        notes.append(f"Some values from the sample may still be fixed text ({', '.join(remaining[:5])}). Check the template under Advanced: edit HTML.")
    notes.extend(note.strip() for note in result.notes if note.strip())
    return {**built, "kind": sample.kind, "title": result.title, "notes": notes[:6], "previewPdf": None}


def _has_row_table(template_html: str) -> bool:
    """A table with header cells and two or more rows below them, the usual shape of a list of items."""
    for table in re.findall(r"(?is)<table\b.*?</table>", template_html):
        if re.search(r"(?i)<th\b", table) and len(re.findall(r"(?i)<tr\b", table)) >= 3:
            return True
    return False


def leftover_values(template_html: str) -> List[str]:
    """Amounts and dates in a template's fixed text, which are most likely the sample's own values."""
    text = re.sub(r"(?is)<style.*?</style>|\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", " ", template_html)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return list(dict.fromkeys(match.group(0) for match in _LEFTOVER.finditer(text)))


def _form_preview_row(schema: Mapping[str, Any]) -> Dict[str, Any]:
    from .document_templates import sample_row

    row = {**sample_row(schema), **((schema.get("__preview__") or {}).get("row") or {})}
    for name, spec in (schema.get("__form__") or {}).get("fields", {}).items():
        definition = schema.get(name)
        enum = ((definition or {}).get("constraints") or {}).get("enum") if isinstance(definition, dict) else None
        if spec.get("kind") == "checkbox":
            row[name] = True
        elif enum:
            row[name] = enum[0]
    return row
