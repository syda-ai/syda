"""A small client for the Syda Studio API (/api/v1).

    from syda.studio_client import StudioClient
    studio = StudioClient("https://studio.example.com", token="syda_pat_...")
    run = studio.run_scenario(scenario_id, wait=True)
    studio.download_run(run["id"], "out/")

Create a token in Studio under Connections → API tokens. `StudioClient.from_env()`
reads SYDA_STUDIO_URL and SYDA_STUDIO_TOKEN.
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

FINISHED = ("complete", "failed", "cancelled")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class StudioError(RuntimeError):
    """The Studio API refused a request; `status` is the HTTP status and the message Studio's reason."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class StudioClient:
    def __init__(self, url: str, token: str, timeout: float = 60.0, transport: Optional[httpx.BaseTransport] = None):
        if not url:
            raise ValueError("Set the Studio address, for example https://studio.example.com (SYDA_STUDIO_URL).")
        if not token or not token.startswith("syda_pat_"):
            raise ValueError("Set a Studio API token (SYDA_STUDIO_TOKEN). Create one in Studio under Connections → API tokens.")
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme not in ("https", "http") or not host:
            raise ValueError(f"Not a web address: {url!r}")
        # The token would travel in the clear; allow plain http only to this machine.
        if parts.scheme == "http" and host not in LOCAL_HOSTS and not host.endswith(".localhost"):
            raise ValueError("Use an https:// Studio address; plain http is allowed only for localhost.")
        self.base = url.rstrip("/") + "/api/v1"
        self._http = httpx.Client(headers={"Authorization": f"Bearer {token}", "User-Agent": "syda-studio-client"},
                                  timeout=timeout, transport=transport, follow_redirects=False)

    @classmethod
    def from_env(cls) -> "StudioClient":
        return cls(os.getenv("SYDA_STUDIO_URL", ""), os.getenv("SYDA_STUDIO_TOKEN", ""))

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _request(self, method: str, path: str, **kwargs) -> httpx.Response:
        response = self._http.request(method, self.base + path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str):
                detail = f"Studio answered {response.status_code}."
            raise StudioError(response.status_code, detail)
        return response

    # ── Reading ──────────────────────────────────────────────────────────────

    def me(self) -> Dict[str, Any]:
        return self._request("GET", "/me").json()

    def list_scenarios(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/scenarios").json()

    def get_scenario(self, scenario_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/scenarios/{scenario_id}").json()

    def list_runs(self, scenario_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"limit": limit}
        if scenario_id:
            params["scenarioId"] = scenario_id
        return self._request("GET", "/runs", params=params).json()

    def get_run(self, run_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/runs/{run_id}").json()

    def get_evaluation(self, run_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/runs/{run_id}/evaluation").json()

    def list_connections(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/connections").json()

    def download_run(self, run_id: str, output_dir: str, table: Optional[str] = None, format: str = "csv") -> List[str]:
        """Save a finished run's files into output_dir (a zip is unpacked). Returns the saved paths."""
        params: Dict[str, Any] = {"format": format}
        if table:
            params["table"] = table
        response = self._request("GET", f"/runs/{run_id}/download", params=params)
        target = Path(output_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        root = target.resolve()
        if response.content[:2] == b"PK":
            saved = []
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    path = (target / member.filename).resolve()
                    # Never write outside output_dir, whatever names the archive holds.
                    if root not in path.parents:
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(member))
                    saved.append(str(path))
            return saved
        name = Path(table or run_id).name + "." + format
        path = target / name
        path.write_bytes(response.content)
        return [str(path)]

    # ── Running and exporting ────────────────────────────────────────────────

    def run_scenario(self, scenario_id: str, record_count: Optional[int] = None, wait: bool = False,
                     timeout: float = 1800, poll_seconds: float = 5) -> Dict[str, Any]:
        """Start a run of a saved scenario. With wait=True, return once it has finished (or timeout passes)."""
        body = {"recordCount": record_count} if record_count else None
        run = self._request("POST", f"/scenarios/{scenario_id}/runs", json=body).json()
        return self.wait_for_run(run["id"], timeout=timeout, poll_seconds=poll_seconds) if wait else run

    def wait_for_run(self, run_id: str, timeout: float = 1800, poll_seconds: float = 5) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            run = self.get_run(run_id)
            if run["status"] in FINISHED or time.monotonic() >= deadline:
                return run
            time.sleep(poll_seconds)

    def cancel_run(self, run_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/runs/{run_id}/cancel").json()

    def retest_run(self, run_id: str, checks: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Run the checks again on a finished run's data: the saved scenario's current checks, or these."""
        body = {"checks": checks} if checks is not None else None
        return self._request("POST", f"/runs/{run_id}/retest", json=body, timeout=600).json()

    def get_rows(self, run_id: str, table: Optional[str] = None, limit: int = 25, offset: int = 0) -> Dict[str, Any]:
        """A page of a finished run's rows, by table (at most 100 rows per table)."""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if table:
            params["table"] = table
        return self._request("GET", f"/runs/{run_id}/rows", params=params).json()

    def get_evaluation_html(self, run_id: str) -> str:
        """The evaluation report of a finished run, as an HTML page."""
        return self._request("GET", f"/runs/{run_id}/evaluation", params={"format": "html"}).text

    # ── Scenarios ────────────────────────────────────────────────────────────

    def create_scenario(self, definition: Dict[str, Any]) -> Dict[str, Any]:
        """Save a new scenario (needs edit access). A definition that can't run is refused with the reason."""
        return self._request("POST", "/scenarios", json={"definition": definition}).json()

    def update_scenario(self, scenario_id: str, definition: Dict[str, Any]) -> Dict[str, Any]:
        """Replace a saved scenario's definition (needs edit access)."""
        return self._request("PUT", f"/scenarios/{scenario_id}", json={"definition": definition}).json()

    def delete_scenario(self, scenario_id: str) -> None:
        """Delete a saved scenario (needs edit access). Its runs stay."""
        self._request("DELETE", f"/scenarios/{scenario_id}")

    def validate_scenario(self, definition: Dict[str, Any]) -> Dict[str, Any]:
        """Check a definition without saving it: valid, errors, warnings, conflicts."""
        return self._request("POST", "/scenarios/validate", json={"definition": definition}).json()

    def estimate_scenario(self, definition: Dict[str, Any]) -> Dict[str, Any]:
        """Rows per table and the estimated model cost of a run of this definition."""
        return self._request("POST", "/scenarios/estimate", json={"definition": definition}).json()

    def draft_scenario(self, prompt: str, connection_id: Optional[str] = None,
                       definition: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Ask Studio's AI to draft a scenario from a description (needs run access; nothing is saved).

        With connection_id it is built from that saved database's tables, columns and rules.
        With definition, that scenario is changed instead. Returns message, definitions, ideas.
        """
        body: Dict[str, Any] = {"prompt": prompt}
        if connection_id:
            body["connectionId"] = connection_id
        if definition:
            body["definition"] = definition
        return self._request("POST", "/scenarios/draft", json=body, timeout=600).json()

    # ── Databases ────────────────────────────────────────────────────────────

    def connection_tables(self, connection_id: str) -> Dict[str, Any]:
        """A saved connection's tables, columns and rules, in scenario schema form."""
        return self._request("GET", f"/connections/{connection_id}/tables", timeout=120).json()

    def ready_made(self) -> Dict[str, Any]:
        """Ready-made value generators a field can name, e.g. "person.email"."""
        return self._request("GET", "/ready-made").json()

    def export_run(self, run_id: str, connection_id: str, mode: str = "append", dry_run: bool = True,
                   tables: Optional[List[str]] = None) -> Dict[str, Any]:
        """Write a finished run into a saved connection. dry_run=True (the default) tests the write and rolls it back."""
        body: Dict[str, Any] = {"connectionId": connection_id, "mode": mode, "dryRun": dry_run}
        if tables:
            body["tables"] = tables
        return self._request("POST", f"/runs/{run_id}/export", json=body, timeout=600).json()
