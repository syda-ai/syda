"""On SQLite, a request that reads and one that writes must not block each other."""
import asyncio

from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.database import let_sqlite_read_while_writing


def test_write_commits_while_another_connection_is_reading(tmp_path):
    url = f"sqlite:///{tmp_path / 'studio.db'}"
    engine = create_engine(url, connect_args={"check_same_thread": False, "timeout": 0.2})
    let_sqlite_read_while_writing(engine)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE chats (id INTEGER)"))
        connection.execute(text("INSERT INTO chats VALUES (1), (2), (3)"))

    with engine.connect() as reader, engine.connect() as writer:
        # An unfinished read holds SQLite's shared lock.
        rows = reader.connection.cursor().execute("SELECT id FROM chats")
        assert rows.fetchone() == (1,)
        writer.execute(text("PRAGMA busy_timeout = 200"))
        writer.execute(text("INSERT INTO chats VALUES (4)"))
        writer.commit()
        assert len(rows.fetchall()) == 2
        rows.close()
    with engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM chats")).scalar() == 4
    engine.dispose()


def test_async_connections_use_the_write_ahead_log_too(tmp_path):
    async def mode():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'studio.db'}")
        let_sqlite_read_while_writing(engine.sync_engine)
        async with engine.connect() as connection:
            value = (await connection.execute(text("PRAGMA journal_mode"))).scalar()
        await engine.dispose()
        return value

    assert asyncio.run(mode()) == "wal"


def test_in_memory_databases_still_work():
    engine = create_engine("sqlite://")
    let_sqlite_read_while_writing(engine)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT 1")).scalar() == 1
