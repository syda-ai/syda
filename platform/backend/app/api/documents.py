"""Document types and the document-table builder used by the scenario editor."""

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..document_templates import build_document_table, catalog, preview_html, suggest_parent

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
        return {"html": preview_html(request.table, request.table_schema)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
