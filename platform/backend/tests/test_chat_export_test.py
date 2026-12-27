"""The chat assistant's test write: rolled back, with the database's reason and rules on failure."""
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi import HTTPException

from app.api import agent as agent_api
from app.api import connections


def chat(source):
    return SimpleNamespace(id="chat-1", schema_source=source)


@pytest.fixture
def wired(monkeypatch):
    session = MagicMock()
    session.__enter__.return_value = session
    session.get.return_value = chat({})
    monkeypatch.setattr(agent_api, "SessionLocal", lambda: session)
    monkeypatch.setattr(agent_api, "_latest_job", lambda *a: SimpleNamespace(id="run-1"))
    monkeypatch.setattr(connections, "saved_target", lambda *a: SimpleNamespace(dialect="PostgreSQL"))
    monkeypatch.setattr(connections, "run_tables", lambda job: {"products": pd.DataFrame({"id": [1]})})
    return monkeypatch


def test_needs_a_saved_connection():
    assert agent_api._export_tester(chat(None), "u") is None
    assert agent_api._export_tester(chat({"name": "Pasted DDL", "schemas": {}}), "u") is None
    assert agent_api._export_tester(chat({"name": "x", "schemas": {}, "profileId": "not-a-uuid"}), "u") is None


def test_passing_test_write_changes_nothing(wired):
    calls = []
    def write_run(target, data, mode, dry_run):
        calls.append((mode, dry_run))
        return {"tablesExported": ["products"], "totalRows": 1, "notTested": []}
    wired.setattr(connections, "write_run", write_run)
    name, test = agent_api._export_tester(chat({"name": "Shop", "schemas": {}, "profileId": str(uuid.uuid4())}), "u")
    result = test("replace")
    assert name == "Shop" and calls == [("replace", True)]
    assert result["ok"] and result["rows"] == 1 and "nothing" in result["changed"]


def test_failure_returns_reason_and_the_named_tables_rules(wired):
    def write_run(*a, **kw):
        raise HTTPException(400, 'Could not export dataset. The database said: new row for relation "products" violates check constraint "products_category_check".')
    wired.setattr(connections, "write_run", write_run)
    wired.setattr(connections, "connection_engine", lambda target: MagicMock())
    loader = MagicMock()
    loader.return_value.load_schemas.return_value = {"products": {"category": {"type": "string", "enum": ["Electronics"]}}}
    wired.setattr(connections, "DatabaseSchemaLoader", loader)
    inspector = MagicMock()
    inspector.get_check_constraints.return_value = [{"name": "products_sku_check", "sqltext": "sku ~ '^SKU-[0-9]{4}$'"}]
    wired.setattr("sqlalchemy.inspect", lambda engine: inspector)
    _, test = agent_api._export_tester(chat({"name": "Shop", "schemas": {}, "profileId": str(uuid.uuid4())}), "u")
    result = test("append")
    assert result["ok"] is False and "products_category_check" in result["reason"]
    assert result["databaseRules"]["products"]["category"]["enum"] == ["Electronics"]
    loader.return_value.load_schemas.assert_called_once_with(["products"])
    assert result["databaseRules"]["products"]["__check_rules__"] == [{"name": "products_sku_check", "rule": "sku ~ '^SKU-[0-9]{4}$'"}]
