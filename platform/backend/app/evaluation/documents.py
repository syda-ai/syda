"""Evaluate the documents a run rendered: are they complete, and do they show their row's data?

Both read each rendered document's text (PDF pages, filled form fields, or HTML without
tags) and need no model, so they cost nothing.
"""
from __future__ import annotations

import html as html_lib
import math
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

# Signs that a value was not filled in: template syntax left over, or a missing value printed as text.
_LEFTOVER = re.compile(r"\{\{|\}\}|\{%|%\}")
_MISSING_WORDS = re.compile(r"(?<![\w.])(None|nan|NaN|null|undefined)(?![\w.])")
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_]\w*)")
_MIN_TEXT = 10
_MAX_REPORTED = 200


def document_text(path: Path) -> str:
    """The visible text of one rendered document."""
    if path.suffix == ".html":
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
        return html_lib.unescape(re.sub(r"<[^>]+>", " ", raw))
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts = [page.extract_text() or "" for page in reader.pages]
    for field in (reader.get_fields() or {}).values():
        value = field.get("/V") if isinstance(field, dict) else None
        if value not in (None, ""):
            parts.append(str(value))
    return "\n".join(parts)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _spellings(value: Any) -> List[str]:
    """Ways a value may be printed in a document."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            return []
        whole = float(value).is_integer()
        options = {str(value), f"{value:,.2f}", f"{value:.2f}"}
        if whole:
            options |= {str(int(value)), f"{int(value):,}"}
        return sorted(options)
    text = str(value).strip()
    parsed: Optional[date] = None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}([ T].*)?", text):
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00")) if len(text) > 10 else datetime.fromisoformat(text)
        except ValueError:
            parsed = None
    if parsed is not None:
        day = parsed.date() if isinstance(parsed, datetime) else parsed
        return [
            text, day.isoformat(), day.strftime("%d/%m/%Y"), day.strftime("%m/%d/%Y"),
            day.strftime("%B %-d, %Y"), day.strftime("%-d %B %Y"), day.strftime("%b %-d, %Y"),
            day.strftime("%d %b %Y"), day.strftime("%B %d, %Y"),
        ]
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        return _spellings(float(text)) + [text]
    return [text]


def _shown_fields(schema: Dict[str, Any]) -> List[str]:
    """Fields the template prints directly, e.g. {{ customer_name }}."""
    source = str(schema.get("__template_source__") or "")
    fields = [name for name in dict.fromkeys(_PLACEHOLDER.findall(source)) if name in schema]
    form = schema.get("__form__")
    if not fields and isinstance(form, dict):
        mapping = form.get("fields") or form.get("mapping") or {}
        if isinstance(mapping, dict):
            fields = [name for name in mapping.values() if isinstance(name, str) and name in schema]
    return fields


def _documents(job_dir: Path, table: str) -> List[Tuple[int, Path]]:
    folder = job_dir / table
    found = []
    for path in folder.glob("document_*") if folder.exists() else []:
        match = re.fullmatch(r"document_(\d+)\.(pdf|html)", path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def evaluate_documents(
    job_dir: Path,
    dfs: Dict[str, pd.DataFrame],
    schemas: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Check every rendered document. None when the run has no documents.

    Returns {"checked", "incomplete", "missing_data", "data_checked", "problems": [{table, row, rule, error}]}.
    """
    tables = [name for name, schema in schemas.items() if isinstance(schema, dict) and schema.get("__template__")]
    rendered = {table: _documents(job_dir, table) for table in tables}
    if not any(rendered.values()):
        return None
    checked = incomplete = missing_data = data_checked = 0
    problems: List[Dict[str, str]] = []

    def problem(table: str, number: int, rule: str, error: str) -> None:
        if len(problems) < _MAX_REPORTED:
            problems.append({"table": table, "row": f"document_{number}", "rule": rule, "error": error})

    for table, documents in rendered.items():
        frame = dfs.get(table)
        rows: List[Dict[str, Any]] = frame.to_dict(orient="records") if frame is not None else []
        fields = _shown_fields(schemas[table])
        for number, path in documents:
            checked += 1
            try:
                text = document_text(path)
            except Exception as error:  # An unreadable file is incomplete, not a crash.
                incomplete += 1
                problem(table, number, "documents.complete", f"{table} document {number} could not be read; the file may be damaged.")
                continue
            flat = _normalize(text)
            # A long value can wrap at its hyphen ("ALPHA-\nORD-1"); also look in the text with those joined.
            unwrapped = re.sub(r"(?<=\w)- (?=\w)", "-", flat)
            reasons = []
            if len(flat) < _MIN_TEXT:
                reasons.append("it is empty")
            if _LEFTOVER.search(text):
                reasons.append("it has unfilled template placeholders")
            if _MISSING_WORDS.search(text):
                reasons.append(f"it prints a missing value as \"{_MISSING_WORDS.search(text).group(1)}\"")
            if reasons:
                incomplete += 1
                problem(table, number, "documents.complete", f"{table} document {number}: {'; '.join(reasons)}.")
            row = rows[number - 1] if 0 < number <= len(rows) else None
            if row is None or not fields:
                continue
            data_checked += 1
            missing = []
            for field in fields:
                value = row.get(field)
                if value is None or (isinstance(value, float) and math.isnan(value)):
                    continue
                spellings = [_normalize(option) for option in _spellings(value) if str(option).strip()]
                # Whole words only, so 20 isn't found inside 2026.
                if spellings and not any(
                    re.search(rf"(?<![\w.]){re.escape(option)}(?![\w]|\.\d)", text_form)
                    for option in spellings for text_form in (flat, unwrapped)
                ):
                    missing.append(f"{field} ({value})")
            if missing:
                missing_data += 1
                problem(table, number, "documents.data", f"{table} document {number} doesn't show {', '.join(missing[:3])}.")
    return {
        "checked": checked, "incomplete": incomplete, "missing_data": missing_data,
        "data_checked": data_checked, "problems": problems,
    }


def shown_field_summary(schemas: Dict[str, Any]) -> Dict[str, List[str]]:
    """Which fields each document table prints, for describing the check."""
    return {name: _shown_fields(schema) for name, schema in schemas.items() if isinstance(schema, dict) and schema.get("__template__")}


__all__: Iterable[str] = ("evaluate_documents", "document_text", "shown_field_summary")
