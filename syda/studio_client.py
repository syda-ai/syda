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

    def export_run(self, run_id: str, connection_id: str, mode: str = "append", dry_run: bool = True,
                   tables: Optional[List[str]] = None) -> Dict[str, Any]:
        """Write a finished run into a saved connection. dry_run=True (the default) tests the write and rolls it back."""
        body: Dict[str, Any] = {"connectionId": connection_id, "mode": mode, "dryRun": dry_run}
        if tables:
            body["tables"] = tables
        return self._request("POST", f"/runs/{run_id}/export", json=body, timeout=600).json()
