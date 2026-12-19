"""Alembic migrations: fresh databases, pre-migration databases, and model drift."""

import uuid

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app import database
from app.models.entities import ChatConversation, JobRecord, ScenarioRecord
from app.models.user import User


@pytest.fixture
def engine(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'studio.db'}", connect_args={"check_same_thread": False})
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))
    yield engine
    engine.dispose()


def _head() -> str:
    with database.engine.connect() as connection:
        return ScriptDirectory.from_config(database._alembic_config(connection)).get_current_head()


def _revision(engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def test_fresh_database_is_created_by_migrations_and_matches_the_models(engine):
    database.init_db()
    assert _revision(engine) == _head()
    with engine.connect() as connection:
        drift = compare_metadata(MigrationContext.configure(connection), database.Base.metadata)
    # A model change without a migration shows up here.
    assert drift == []


def test_migrating_twice_is_a_no_op(engine):
    database.init_db()
    database.init_db()
    assert _revision(engine) == _head()


# The schema an installation had before the startup ALTERs added queue,
# ownership and draft columns: the oldest shape the legacy bridge supports.
OLD_SCHEMA = [
    """CREATE TABLE "user" (id CHAR(36) PRIMARY KEY, email VARCHAR(320) NOT NULL UNIQUE,
       hashed_password VARCHAR(1024) NOT NULL, is_active BOOLEAN NOT NULL, is_superuser BOOLEAN NOT NULL,
       is_verified BOOLEAN NOT NULL, display_name VARCHAR(120) NOT NULL)""",
    """CREATE TABLE scenarios (id VARCHAR(36) PRIMARY KEY, title VARCHAR(255) NOT NULL, description TEXT NOT NULL,
       record_count INTEGER, secondary_metric JSON, workflow JSON NOT NULL, rules JSON NOT NULL,
       created_at DATETIME, updated_at DATETIME)""",
    """CREATE TABLE generation_jobs (id VARCHAR(36) PRIMARY KEY, status VARCHAR(32), progress INTEGER,
       current_stage VARCHAR(255), scenario JSON NOT NULL, stats JSON, download_url VARCHAR(255),
       created_at DATETIME, updated_at DATETIME)""",
    """CREATE TABLE chat_conversations (id VARCHAR(36) PRIMARY KEY, user_id CHAR(32) NOT NULL REFERENCES "user"(id),
       title VARCHAR(160) NOT NULL, messages JSON NOT NULL, runs JSON NOT NULL, created_at DATETIME, updated_at DATETIME)""",
    "CREATE TABLE workspace_preferences (key VARCHAR(64) PRIMARY KEY, value VARCHAR(255) NOT NULL)",
]


def test_pre_migration_database_is_bridged_stamped_and_upgraded_without_data_loss(engine):
    owner = uuid.uuid4()
    with engine.begin() as connection:
        for statement in OLD_SCHEMA:
            connection.execute(text(statement))
        connection.execute(text(
            """INSERT INTO "user" VALUES (:id, 'owner@example.com', 'hash', 1, 0, 1, 'Owner')"""
        ), {"id": owner.hex})
        connection.execute(text(
            """INSERT INTO scenarios (id, title, description, record_count, workflow, rules)
               VALUES ('s-1', 'Claims', 'Old scenario', 10, '["A", "B"]', '["rule"]')"""
        ))
        connection.execute(text(
            """INSERT INTO generation_jobs (id, status, progress, current_stage, scenario)
               VALUES ('j-1', 'complete', 100, 'Done', '{"title": "Claims"}')"""
        ))
        connection.execute(text(
            """INSERT INTO chat_conversations (id, user_id, title, messages, runs)
               VALUES ('c-1', :id, 'Old chat', '[{"role": "user", "content": "hi"}]', '[]')"""
        ), {"id": owner.hex})
        connection.execute(text("INSERT INTO workspace_preferences VALUES ('provider', 'offline')"))

    database.init_db()

    assert _revision(engine) == _head()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"connection_profiles", "user_preferences", "user_provider_credentials", "alembic_version"} <= tables
    job_columns = {column["name"] for column in inspector.get_columns("generation_jobs")}
    assert {"user_id", "scenario_id", "provider_snapshot", "attempt_token", "attempt_count", "heartbeat_at", "retry_at"} <= job_columns
    assert {"configuration", "user_id"} <= {column["name"] for column in inspector.get_columns("scenarios")}
    assert {"scenario_draft", "draft_version"} <= {column["name"] for column in inspector.get_columns("chat_conversations")}

    with database.SessionLocal() as session:
        scenario = session.get(ScenarioRecord, "s-1")
        job = session.get(JobRecord, "j-1")
        chat = session.get(ChatConversation, "c-1")
        # The single account adopts the old shared workspace, as before.
        assert scenario.title == "Claims" and scenario.user_id == owner
        assert job.status == "complete" and job.user_id == owner and job.attempt_count == 0
        assert chat.messages == [{"role": "user", "content": "hi"}] and chat.draft_version == 0
        assert session.query(User).count() == 1

    # A second start finds the stamp and doesn't touch the bridge again.
    database.init_db()
    assert _revision(engine) == _head()


def test_unrelated_tables_do_not_trigger_the_legacy_bridge(engine):
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE something_else (id INTEGER PRIMARY KEY)"))
    database.init_db()
    assert _revision(engine) == _head()
    assert "something_else" in inspect(engine).get_table_names()


def test_saved_scenarios_learn_which_chat_they_came_from(engine):
    from alembic import command

    database.init_db()
    owner = uuid.uuid4()
    with database.SessionLocal() as session:
        session.add(User(id=owner, email="owner@example.com", hashed_password="hash", is_active=True,
                         is_superuser=False, is_verified=True, display_name="Owner"))
        session.flush()
        for name in ("s-main", "s-draft", "s-alone"):
            session.add(ScenarioRecord(id=name, user_id=owner, title=name, description="", workflow=[], rules=[]))
        session.add(ChatConversation(id="c-1", user_id=owner, title="Chat", messages=[], runs=[], scenario_id="s-main",
                                     scenario_drafts=[{"draftId": "a", "scenarioId": "s-draft"}, {"draftId": "b", "scenarioId": None}]))
        session.add(ChatConversation(id="c-2", user_id=owner, title="Empty", messages=[], runs=[]))
        session.commit()
    with engine.begin() as connection:
        config = database._alembic_config(connection)
        command.downgrade(config, "0010")
        command.upgrade(config, "head")
    with database.SessionLocal() as session:
        chats = {record.id: record.conversation_id for record in session.query(ScenarioRecord)}
    assert chats == {"s-main": "c-1", "s-draft": "c-1", "s-alone": None}
