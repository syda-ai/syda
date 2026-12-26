import os
import logging
from pathlib import Path
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

logger = logging.getLogger(__name__)

# Local development is self-contained. Docker and hosted deployments provide an
# explicit PostgreSQL DATABASE_URL.
DEFAULT_DB_URL = "sqlite:///./syda_platform.db"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL)

# SQLAlchemy 1.4+ compatibility: replace postgres:// with postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)


def let_sqlite_read_while_writing(sync_engine) -> None:
    """Turn on SQLite's write-ahead log, so requests don't block each other.

    In SQLite's default mode a reader and a writer lock each other out, and a
    chat message sent while a page loads could fail with "database is locked".
    """
    @event.listens_for(sync_engine, "connect")
    def set_wal(connection, _record):
        cursor = connection.cursor()
        try:
            # Wait for another process that is switching the file right now.
            cursor.execute("PRAGMA busy_timeout = 10000")
            cursor.execute("PRAGMA journal_mode = WAL")
        except Exception as error:  # e.g. a read-only file; the default mode still works
            logger.warning("SQLite write-ahead log not available: %s", error)
        finally:
            cursor.close()


if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
    let_sqlite_read_while_writing(engine)
else:
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
class Base(DeclarativeBase):
    pass

if DATABASE_URL.startswith("postgresql://"):
    ASYNC_DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
elif DATABASE_URL.startswith("sqlite:"):
    ASYNC_DATABASE_URL = DATABASE_URL.replace("sqlite:", "sqlite+aiosqlite:", 1)
else:
    ASYNC_DATABASE_URL = DATABASE_URL

async_engine = create_async_engine(ASYNC_DATABASE_URL, pool_pre_ping=True)
if DATABASE_URL.startswith("sqlite"):
    let_sqlite_read_while_writing(async_engine.sync_engine)
AsyncSessionLocal = async_sessionmaker(async_engine, expire_on_commit=False)


async def get_async_db():
    async with AsyncSessionLocal() as session:
        yield session


def get_db():
    """Dependency that yields a request-scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
BASELINE_REVISION = "0001"
# Tables that existed before migrations. A database holding any of them but no
# alembic_version table was created by the old startup code.
LEGACY_TABLES = (
    "user", "scenarios", "generation_jobs", "workspace_preferences", "user_preferences",
    "user_provider_credentials", "chat_conversations", "connection_profiles",
)
# Serializes migrations when the API and workers start together on PostgreSQL.
_MIGRATION_LOCK_ID = 0x5D7A_0001


def _alembic_config(connection):
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.attributes["connection"] = connection
    return config


def _bridge_legacy_schema(connection) -> None:
    """Bring a pre-migration database to the baseline revision's shape.

    This is the old startup schema code, kept only for databases that were
    never stamped. Every later change belongs in a migration.
    """
    baseline_tables = [table for table in Base.metadata.sorted_tables if table.name in LEGACY_TABLES]
    Base.metadata.create_all(bind=connection, tables=baseline_tables)

    def columns(table_name: str) -> set[str]:
        return {column["name"] for column in inspect(connection).get_columns(table_name)}

    timestamp = "TIMESTAMP WITH TIME ZONE" if connection.dialect.name == "postgresql" else "DATETIME"
    # Existing local installations created the scenarios table before it stored
    # the complete schema and workflow paths.
    if "configuration" not in columns("scenarios"):
        connection.execute(text("ALTER TABLE scenarios ADD COLUMN configuration JSON"))
    added = {
        "generation_jobs": {
            "scenario_id": "VARCHAR(36)",
            "provider_snapshot": "JSON", "attempt_token": "VARCHAR(36)",
            "output_attempt": "VARCHAR(36)", "attempt_count": "INTEGER NOT NULL DEFAULT 0",
            "heartbeat_at": timestamp, "next_dispatch_at": timestamp, "retry_at": timestamp,
        },
        "chat_conversations": {
            "scenario_draft": "JSON", "draft_version": "INTEGER NOT NULL DEFAULT 0",
        },
    }
    for table_name, definitions in added.items():
        present = columns(table_name)
        for name, definition in definitions.items():
            if name not in present:
                connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {name} {definition}"))
    owner_type = "UUID" if connection.dialect.name == "postgresql" else "CHAR(32)"
    for table_name in ("scenarios", "generation_jobs"):
        if "user_id" not in columns(table_name):
            connection.execute(text(
                f'ALTER TABLE {table_name} ADD COLUMN user_id {owner_type} '
                'REFERENCES "user"(id) ON DELETE CASCADE'
            ))
        connection.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{table_name}_user_id ON {table_name}(user_id)"))


def migrate() -> None:
    """Create or upgrade the schema with Alembic, bridging pre-migration databases once."""
    from alembic import command

    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            # Released when this transaction ends; PostgreSQL DDL is transactional,
            # so a failed upgrade leaves the database as it was.
            connection.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _MIGRATION_LOCK_ID})
        config = _alembic_config(connection)
        tables = set(inspect(connection).get_table_names())
        if "alembic_version" not in tables and tables & set(LEGACY_TABLES):
            logger.info("Bringing a pre-migration database to the baseline schema.")
            _bridge_legacy_schema(connection)
            command.stamp(config, BASELINE_REVISION)
        command.upgrade(config, "head")
        # Extensions keep their own version table, so removing one leaves Studio's intact.
        from . import extensions
        for name, directory in extensions.registry().migrations:
            extension_config = _alembic_config(connection)
            # One folder per extension; "os" keeps a path with spaces in one piece.
            extension_config.set_main_option("path_separator", "os")
            extension_config.set_main_option("version_locations", str(directory))
            extension_config.attributes["version_table"] = f"alembic_version_{name}"
            command.upgrade(extension_config, "head")


def init_db():
    """Migrate the schema, then hand legacy shared data to its owner."""
    try:
        # Ensure every table is registered on Base.metadata, including FastAPI Users.
        from .models.user import User
        from .models.entities import JobRecord, ScenarioRecord

        migrate()
        # The old app had a single shared workspace. If it has exactly one account,
        # preserve its existing scenarios, runs, settings, and API keys under that user.
        from .provider_settings import adopt_legacy_shared_data
        with SessionLocal() as session:
            users = session.query(User).order_by(User.__table__.c.id).limit(2).all()
            if len(users) == 1:
                adopt_legacy_shared_data(session, users[0].id)
            elif len(users) > 1:
                unowned = (
                    session.query(ScenarioRecord).filter(ScenarioRecord.user_id.is_(None)).count()
                    + session.query(JobRecord).filter(JobRecord.user_id.is_(None)).count()
                )
                if unowned:
                    logger.warning(
                        "Found %s legacy shared records with multiple accounts; left unassigned to avoid exposing them to the wrong user.",
                        unowned,
                    )
        # Worker heartbeats, not API restarts, determine whether a job was interrupted.
        logger.info("Database schema initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing database schema: {e}")
        raise
