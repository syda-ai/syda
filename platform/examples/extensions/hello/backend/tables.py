from sqlalchemy import Column, DateTime, Integer, MetaData, String, Table, func

metadata = MetaData()

hello_events = Table(
    "hello_events",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("event", String(40), nullable=False),
    Column("user_id", String(36), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)
