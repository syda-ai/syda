"""syda.studio_client and the MCP server's studio_* tools, against a fake Studio API."""

import io
import json
import zipfile

import httpx
import pytest

from syda.studio_client import StudioClient, StudioError

TOKEN = "syda_pat_test-only"
RUN = {"id": "run-1", "scenarioId": "sc-1", "status": "complete", "progress": 100, "result": "pass", "tableRowCounts": {"Customer": 1}}


def fake_studio(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.headers["authorization"] == f"Bearer {TOKEN}"
        path = request.url.path
        if path == "/api/v1/scenarios" and request.method == "GET":
            return httpx.Response(200, json=[{"id": "sc-1", "title": "Shop", "tables": ["Customer"]}])
        if path == "/api/v1/scenarios/sc-1/runs":
            return httpx.Response(202, json={"id": "run-1", "status": "queued"})
        if path == "/api/v1/scenarios/missing/runs":
            return httpx.Response(404, json={"detail": "Scenario not found"})
        if path == "/api/v1/runs/run-1":
            return httpx.Response(200, json=RUN)
        if path == "/api/v1/runs/run-1/export":
            body = json.loads(request.content)
            if body["dryRun"] is False:
                return httpx.Response(403, json={"detail": "This token can't write into databases."})
            return httpx.Response(200, json={"ok": True, "dryRun": True, "tablesExported": ["Customer"], "totalRows": 1})
        if path == "/api/v1/runs/run-1/download":
            if request.url.params.get("table"):
                return httpx.Response(200, content=b"customer_id,name\n1,Ada\n")
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("Customer.csv", "customer_id,name\n1,Ada\n")
                archive.writestr("../escape.csv", "nope")
            return httpx.Response(200, content=buffer.getvalue())
        if path == "/api/v1/scenarios/draft":
            body = json.loads(request.content)
            return httpx.Response(200, json={"message": f"Drafted: {body['prompt']}", "ideas": [],
                                             "definitions": [{"title": "Orders", "connection": body.get("connectionId")}]})
        if path == "/api/v1/scenarios" and request.method == "POST":
            definition = json.loads(request.content)["definition"]
            if definition.get("title") == "Broken":
                return httpx.Response(422, json={"detail": "Scenario path 'a' sets 'Order.status' to a value that doesn't fit the column."})
            return httpx.Response(201, json={"id": "sc-2", "title": definition["title"], "definition": definition})
        if path == "/api/v1/scenarios/sc-1" and request.method == "PUT":
            return httpx.Response(200, json={"id": "sc-1", "title": json.loads(request.content)["definition"]["title"]})
        if path == "/api/v1/scenarios/sc-1":
            return httpx.Response(200, json={"id": "sc-1", "title": "Shop", "definition": {"title": "Shop"}})
        if path == "/api/v1/runs/run-1/rows":
            return httpx.Response(200, json={"runId": "run-1", "tables": {"Customer": {"rows": [{"customer_id": 1}],
                                             "limit": request.url.params.get("limit")}}, "documents": []})
        if path == "/api/v1/connections/conn-1/tables":
            return httpx.Response(200, json={"connectionId": "conn-1", "name": "Shop", "schemas": {"orders": {}}})
        if path == "/api/v1/runs/run-1/retest":
            return httpx.Response(200, json={**RUN, "checks": json.loads(request.content or b"null")})
        return httpx.Response(404, json={"detail": "Not found"})
    return httpx.MockTransport(handler)


@pytest.fixture
def studio():
    calls = []
    client = StudioClient("https://studio.example.com", TOKEN, transport=fake_studio(calls))
    client.calls = calls
    yield client
    client.close()


def test_refuses_missing_settings_and_plain_http_to_other_hosts():
    with pytest.raises(ValueError, match="SYDA_STUDIO_URL"):
        StudioClient("", TOKEN)
    with pytest.raises(ValueError, match="token"):
        StudioClient("https://studio.example.com", "not-a-token")
    with pytest.raises(ValueError, match="https"):
        StudioClient("http://studio.example.com", TOKEN)
    StudioClient("http://localhost:3000", TOKEN).close()


def test_runs_a_scenario_and_waits(studio):
    run = studio.run_scenario("sc-1", record_count=5, wait=True, poll_seconds=0)
    assert run["status"] == "complete"
    started = [c for c in studio.calls if c.method == "POST"][0]
    assert json.loads(started.content) == {"recordCount": 5}


def test_studio_reasons_come_back_as_errors(studio):
    with pytest.raises(StudioError) as error:
        studio.run_scenario("missing")
    assert error.value.status == 404 and str(error.value) == "Scenario not found"


def test_export_is_a_test_write_by_default(studio):
    assert studio.export_run("run-1", "conn-1")["dryRun"] is True
    assert json.loads(studio.calls[-1].content) == {"connectionId": "conn-1", "mode": "append", "dryRun": True}


def test_retest_sends_checks_only_when_given(studio):
    assert studio.retest_run("run-1")["checks"] is None
    assert studio.retest_run("run-1", checks=[{"name": "x"}])["checks"] == {"checks": [{"name": "x"}]}


def test_download_unpacks_inside_the_folder_only(studio, tmp_path):
    saved = studio.download_run("run-1", str(tmp_path / "out"))
    assert [p.split("/")[-1] for p in saved] == ["Customer.csv"]
    assert not (tmp_path / "escape.csv").exists()
    one = studio.download_run("run-1", str(tmp_path / "one"), table="Customer")
    assert open(one[0]).read().startswith("customer_id")


class TestMcpStudioTools:
    @pytest.fixture(autouse=True)
    def wired(self, monkeypatch):
        pytest.importorskip("mcp")
        from syda import mcp_server
        calls = []
        monkeypatch.setattr(mcp_server, "_studio", lambda: StudioClient("https://studio.example.com", TOKEN, transport=fake_studio(calls)))
        self.mcp = mcp_server

    def test_lists_and_runs(self):
        assert self.mcp.studio_list_scenarios()["scenarios"][0]["id"] == "sc-1"
        result = self.mcp.studio_run_scenario("sc-1", record_count=3, wait_seconds=5)
        assert result["ok"] and result["run"]["status"] == "complete"

    def test_errors_carry_studios_reason(self):
        result = self.mcp.studio_run_scenario("missing", wait_seconds=0)
        assert result == {"ok": False, "error": "Scenario not found", "status": 404, "suggestion": result["suggestion"]}

    def test_export_defaults_to_test_and_real_write_follows_token_access(self):
        assert self.mcp.studio_export_run("run-1", "conn-1")["export"]["dryRun"] is True
        refused = self.mcp.studio_export_run("run-1", "conn-1", dry_run=False)
        assert refused["ok"] is False and refused["status"] == 403
        assert self.mcp.studio_export_run("run-1", "conn-1", mode="truncate")["ok"] is False

    def test_drafts_and_saves_a_scenario(self):
        drafted = self.mcp.studio_draft_scenario("orders, 15% cancelled", connection_id="conn-1")
        assert drafted["ok"] and drafted["message"] == "Drafted: orders, 15% cancelled" and "scenario" not in drafted
        assert drafted["definitions"][0]["connection"] == "conn-1"
        saved = self.mcp.studio_draft_scenario("orders", save=True)
        assert saved["scenario"]["id"] == "sc-2"
        changed = self.mcp.studio_draft_scenario("more orders", scenario_id="sc-1", save=True)
        assert changed["scenario"] == {"id": "sc-1", "title": "Orders"}
        refused = self.mcp.studio_save_scenario({"title": "Broken"})
        assert refused["ok"] is False and refused["status"] == 422 and "doesn't fit the column" in refused["error"]

    def test_rows_and_connection_tables(self):
        rows = self.mcp.studio_get_rows("run-1", table="Customer", limit=500)
        assert rows["ok"] and rows["tables"]["Customer"]["limit"] == "100"
        assert self.mcp.studio_connection_tables("conn-1")["schemas"] == {"orders": {}}

    def test_not_configured_says_what_to_set(self, monkeypatch):
        monkeypatch.setattr(self.mcp, "_studio", lambda: StudioClient("", ""))
        result = self.mcp.studio_list_scenarios()
        assert result["ok"] is False and "SYDA_STUDIO_URL" in result["suggestion"]
