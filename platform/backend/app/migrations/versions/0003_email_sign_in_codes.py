"""One-time email sign-in codes (SYDA_SIGN_IN_METHODS=email_code).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-09

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '0003'
down_revision: Union[str, Sequence[str], None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # A database built straight from the models (create_all) and then bridged
    # may already have this table.
    if sa.inspect(op.get_bind()).has_table("email_sign_in_codes"):
        return
    op.create_table('email_sign_in_codes',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('email', sa.String(length=320), nullable=False),
    sa.Column('code_hash', sa.String(length=64), nullable=False),
    sa.Column('attempts', sa.Integer(), server_default='0', nullable=False),
    sa.Column('used', sa.Boolean(), server_default=sa.false(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_email_sign_in_codes_email'), 'email_sign_in_codes', ['email'], unique=False)
    op.create_index(op.f('ix_email_sign_in_codes_created_at'), 'email_sign_in_codes', ['created_at'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_email_sign_in_codes_created_at'), table_name='email_sign_in_codes')
    op.drop_index(op.f('ix_email_sign_in_codes_email'), table_name='email_sign_in_codes')
    op.drop_table('email_sign_in_codes')
