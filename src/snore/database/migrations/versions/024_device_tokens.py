"""Create ``device_tokens``: one long-lived credential per signed-in app install.

The native app authenticates with ``Authorization: Bearer <token>``; its web
view gets a session cookie bound to the same row.  Only the token's SHA-256
is stored.  Deleting a profile clears the token's profile links instead of
deleting the token.  ``session_version`` must match ``users.session_version`` for the
token to resolve, so a password change elsewhere still signs the device out.

Revision ID: 024_device_tokens
Revises: 023_analysis_results_covering_index
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "024_device_tokens"
down_revision: str | Sequence[str] | None = "023_analysis_results_covering_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "device_tokens"
_INDEX = "ix_device_tokens_user_id"


def upgrade() -> None:
    if _TABLE in sa_inspect(op.get_bind()).get_table_names():
        return
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Integer(), nullable=False, autoincrement=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("active_profile_id", sa.Integer(), nullable=True),
        sa.Column("sync_profile_id", sa.Integer(), nullable=True),
        sa.Column("session_version", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_device_tokens"),
        sa.UniqueConstraint("token_hash", name="uq_device_tokens_token_hash"),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_device_tokens_user_id_users",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["active_profile_id"],
            ["profiles.id"],
            name="fk_device_tokens_active_profile_id_profiles",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["sync_profile_id"],
            ["profiles.id"],
            name="fk_device_tokens_sync_profile_id_profiles",
            ondelete="SET NULL",
        ),
    )
    op.create_index(_INDEX, _TABLE, ["user_id"])


def downgrade() -> None:
    if _TABLE not in sa_inspect(op.get_bind()).get_table_names():
        return
    op.drop_index(_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)
