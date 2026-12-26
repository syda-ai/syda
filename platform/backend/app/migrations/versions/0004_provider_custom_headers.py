"""Encrypted custom HTTP headers for a provider connection (AI gateways).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-10

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: Union[str, Sequence[str], None] = '0003'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("user_provider_credentials")}
    if "encrypted_headers" not in columns:
        op.add_column("user_provider_credentials", sa.Column("encrypted_headers", sa.Text(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("user_provider_credentials", "encrypted_headers")
