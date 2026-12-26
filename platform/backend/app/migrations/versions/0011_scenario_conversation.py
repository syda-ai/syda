"""Which chat a saved scenario was designed in.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-16

"""
import json
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0011'
down_revision: Union[str, Sequence[str], None] = '0010'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    connection = op.get_bind()
    columns = {column["name"] for column in sa.inspect(connection).get_columns("scenarios")}
    if "conversation_id" in columns:
        return
    op.add_column("scenarios", sa.Column("conversation_id", sa.String(length=36), nullable=True))
    op.create_index("ix_scenarios_conversation_id", "scenarios", ["conversation_id"])
    # Scenarios saved before this know their chat only from the chat's side.
    chats = connection.execute(sa.text("SELECT id, user_id, scenario_id, scenario_drafts FROM chat_conversations")).all()
    for chat_id, user_id, scenario_id, drafts in chats:
        drafts = json.loads(drafts) if isinstance(drafts, str) else drafts
        linked = {scenario_id, *(entry.get("scenarioId") for entry in drafts or [] if isinstance(entry, dict))} - {None}
        for linked_id in linked:
            connection.execute(
                sa.text("UPDATE scenarios SET conversation_id = :chat WHERE id = :id AND user_id = :user"),
                {"chat": chat_id, "id": linked_id, "user": user_id},
            )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_scenarios_conversation_id", table_name="scenarios")
    op.drop_column("scenarios", "conversation_id")
