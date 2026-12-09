import pytest
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import sessionmaker

from app import database, job_queue, job_runner, limits
from app.api import generation
from app.main import app


@pytest.fixture
def real_auth_app(monkeypatch, tmp_path):
    """The app with real cookie auth on a throwaway SQLite database.

    Unlike tests that override require_authenticated, requests here must log
    in, and registration goes through FastAPI Users and the async engine.
    """
    path = tmp_path / "studio.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    async_sessions = async_sessionmaker(async_engine, expire_on_commit=False)

    async def test_async_db():
        async with async_sessions() as session:
            yield session

    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(autocommit=False, autoflush=False, bind=engine))
    for module in (generation, job_runner, job_queue):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path / "jobs")
    for name in (
        "SYDA_REGISTRATION_MODE", "SYDA_MAX_ACTIVE_JOBS_PER_USER", "SYDA_MAX_JOBS_PER_DAY",
        "SYDA_SIGN_IN_METHODS", "SYDA_SIGN_IN_CODES_PER_HOUR", "SYDA_EMAIL_BACKEND", "SYDA_SMTP_HOST", "SYDA_EMAIL_FROM",
    ):
        monkeypatch.delenv(name, raising=False)
    app.dependency_overrides.clear()
    app.dependency_overrides[database.get_async_db] = test_async_db
    limits.chat_window.reset()
    yield app
    app.dependency_overrides.clear()
    limits.chat_window.reset()
    engine.dispose()
