"""Document templates attached to a chat message.

The file is kept for a while under the account's own folder so the chat's AI
can turn it into a document table, in that message or a later one.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

from .template_import import FORM_DIR, Sample, read_sample

UPLOAD_DIR = FORM_DIR.parent / "chat-uploads"
KEEP_SECONDS = 7 * 24 * 3600
URL_PREFIX = "/api/agent/uploads/"
_ID = re.compile(r"^[0-9a-f]{32}$")


def _folder(user_id: Any) -> Path:
    return UPLOAD_DIR / str(user_id)


def _drop_old(folder: Path) -> None:
    cutoff = time.time() - KEEP_SECONDS
    for path in folder.glob("*"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def save(user_id: Any, data: bytes, filename: str) -> dict[str, Any]:
    """Check the file is a template Studio can read, keep it, and describe it."""
    sample = read_sample(data, filename)  # raises TemplateImportError for anything else
    folder = _folder(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    _drop_old(folder)
    upload_id = uuid.uuid4().hex
    name = Path(filename).name[:120] or "template"
    (folder / upload_id).write_bytes(data)
    (folder / f"{upload_id}.json").write_text(json.dumps({"filename": name, "kind": sample.kind}))
    return {"id": upload_id, "filename": name, "kind": sample.kind, "url": f"{URL_PREFIX}{upload_id}"}


def load(user_id: Any, upload_id: str) -> Optional[tuple[str, bytes]]:
    """The file's name and bytes, if this account uploaded it and it is still kept."""
    if not _ID.match(upload_id or ""):
        return None
    path = _folder(user_id) / upload_id
    try:
        meta = json.loads((_folder(user_id) / f"{upload_id}.json").read_text())
        return str(meta.get("filename") or "template"), path.read_bytes()
    except (OSError, ValueError):
        return None


def read(user_id: Any, upload_id: str) -> Optional[Sample]:
    found = load(user_id, upload_id)
    return read_sample(found[1], found[0]) if found else None


def in_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Templates attached to the chat's user messages, oldest first, newest last."""
    found: dict[str, dict[str, str]] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        for part in message.get("parts") or []:
            if not isinstance(part, dict) or part.get("type") != "file":
                continue
            url = str(part.get("url") or "")
            upload_id = url[len(URL_PREFIX):] if url.startswith(URL_PREFIX) else ""
            if _ID.match(upload_id):
                found.pop(upload_id, None)
                found[upload_id] = {"id": upload_id, "filename": str(part.get("filename") or "template")}
    return list(found.values())
