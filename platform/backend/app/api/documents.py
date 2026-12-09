"""Document types and the document-table builder used by the scenario editor."""

import json
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from .auth import require_authenticated
from .settings import vetted_endpoint
from ..database import get_db
from ..document_templates import build_document_table, catalog, preview_html, suggest_parent
from ..limits import check_chat_rate
from ..models.user import User
from ..provider_settings import resolve_provider
from ..template_import import MAX_UPLOAD_BYTES, TemplateImportError, import_sample, preview, read_sample, save_form

router = APIRouter(prefix="/document-templates", tags=["Documents"])


class DocumentBuildRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: str = Field(description="Catalog type key, or 'custom'")
    parent: Optional[str] = Field(default=None, description="Data table to attach to; one document per row. Suggested when omitted.")
    name: Optional[str] = Field(default=None, description="Document table name")
    format: Literal["pdf", "html"] = "pdf"
    fields: Optional[List[str]] = Field(default=None, description="Table.field sources to show; the type's suggestions when omitted")
    schemas: Dict[str, Dict[str, Any]]
    workflow: List[str] = Field(default_factory=list)
    paths: List[Dict[str, Any]] = Field(default_factory=list)
    replace: Optional[str] = Field(default=None, description="Existing document table this build replaces")


class DocumentPreviewRequest(BaseModel):
    table: str
    table_schema: Dict[str, Any] = Field(alias="schema")
    schemas: Optional[Dict[str, Dict[str, Any]]] = Field(default=None, description="The draft's tables, for documents that list rows of another table")


@router.get("")
def list_document_types():
    """The catalog of document types."""
    return {"types": catalog()}


@router.post("/build")
def build_document(request: DocumentBuildRequest):
    """Build a document table schema and a preview with sample values."""
    try:
        parent = request.parent or suggest_parent(request.type, request.schemas, request.workflow)
        if parent is None:
            raise ValueError("Add a data table before adding documents.")
        built = build_document_table(
            request.schemas, doc_type=request.type, parent=parent, name=request.name,
            output=request.format, fields=request.fields, workflow=request.workflow,
            paths=request.paths, replace=request.replace,
        )
        built["previewHtml"] = preview_html(built["table"], built["schema"])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**built, "parent": parent}


@router.post("/preview")
def preview_document(request: DocumentPreviewRequest):
    """Render a document table's template with sample values in the sandbox."""
    try:
        if request.table_schema.get("__line_items__") or request.table_schema.get("__preview__"):
            return {"html": preview(request.table, request.table_schema, request.schemas or {})}
        return {"html": preview_html(request.table, request.table_schema)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/import")
async def import_document_template(
    file: UploadFile = File(..., description="A sample document: PDF (flat or fillable form), JPEG/PNG photo, Word .docx or HTML"),
    scenario: str = Form(..., description="JSON with the draft's schemas, workflow, paths and rowsPerInstance"),
    parent: str = Form(..., description="Data table that gets one document per row"),
    name: Optional[str] = Form(default=None),
    format: Literal["pdf", "html"] = Form(default="pdf"),
    user: User = Depends(require_authenticated),
    db: Session = Depends(get_db),
):
    """Build a document table in the layout of an uploaded sample.

    A fillable PDF form is kept and filled per row; any other sample is
    rebuilt as an HTML template by the person's AI model. The sample itself
    is not stored.
    """
    check_chat_rate(user.id)
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        draft = json.loads(scenario)
        if not isinstance(draft, dict) or not isinstance(draft.get("schemas"), dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=422, detail="The scenario draft could not be read.") from None
    provider = resolve_provider(db, user.id)
    if provider.get("base_url"):
        await vetted_endpoint(provider["base_url"])
    try:
        sample = await run_in_threadpool(read_sample, data, file.filename or "sample")
        return await import_sample(
            sample, draft, parent=parent, provider=provider, name=name, output=format,
            store_form=lambda pdf: save_form(user.id, pdf),
        )
    except TemplateImportError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
