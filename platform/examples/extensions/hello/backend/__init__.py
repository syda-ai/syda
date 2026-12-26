"""Example Studio extension: a page that counts your sign-ups and finished runs.

Shows every extension point: an API route, an event handler, a feature flag and
a database table with its own migrations. Install it with
``platform/scripts/install-extension.sh platform/examples/extensions/hello``.
"""
from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy import func, insert, select

from app import database
from app.api.auth import require_authenticated
from app.models.user import User

from .tables import hello_events

router = APIRouter(prefix="/hello", tags=["hello"])


@router.get("")
def summary(user: User = Depends(require_authenticated)):
    with database.engine.connect() as connection:
        rows = connection.execute(
            select(hello_events.c.event, func.count())
            .where(hello_events.c.user_id == str(user.id))
            .group_by(hello_events.c.event)
        ).all()
    counts = {event: count for event, count in rows}
    return {"message": f"Hello, {user.email}", "finishedRuns": counts.get("job.finished", 0)}


def _record(event: str, user_id) -> None:
    with database.engine.begin() as connection:
        connection.execute(insert(hello_events).values(event=event, user_id=str(user_id)))


def register(studio):
    studio.add_router(router)
    studio.add_feature("hello")
    studio.add_migrations(Path(__file__).parent / "migrations")
    studio.on("user.registered", lambda user: _record("user.registered", user.id))
    studio.on("job.finished", lambda job_id, user_id, status: _record("job.finished", user_id))
