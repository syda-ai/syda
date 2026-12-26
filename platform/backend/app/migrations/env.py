"""Alembic environment for Studio's database.

The API runs migrations on startup (see app.database.init_db) and passes its
own connection in ``config.attributes["connection"]``. Running ``alembic``
from platform/backend uses DATABASE_URL, like the app.
"""
from alembic import context

from app import database
from app.models import entities, user  # noqa: F401  (register every table)

target_metadata = database.Base.metadata


def _run(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite can't ALTER most things in place; batch mode copies the table.
        render_as_batch=connection.dialect.name == "sqlite",
        compare_type=True,
        # Extensions run their own revisions with their own version table.
        version_table=context.config.attributes.get("version_table", "alembic_version"),
    )
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(url=database.DATABASE_URL, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    shared = context.config.attributes.get("connection")
    if shared is not None:
        _run(shared)
    else:
        with database.engine.begin() as connection:
            _run(connection)
