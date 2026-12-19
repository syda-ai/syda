"""Link a chat to the scenario it designs.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-13

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0005'
down_revision: Union[str, Sequence[str], None] = '0004'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("chat_conversations")}
    if "scenario_id" not in columns:
        op.add_column("chat_conversations", sa.Column("scenario_id", sa.String(length=36), nullable=True))
        op.create_index("ix_chat_conversations_scenario_id", "chat_conversations", ["scenario_id"])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chat_conversations_scenario_id", table_name="chat_conversations")
    op.drop_column("chat_conversations", "scenario_id")
