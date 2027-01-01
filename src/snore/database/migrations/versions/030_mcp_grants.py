"""Add ``mcp_grants`` and ``users.google_reauth_at``.

``mcp_grants`` binds each AI app's OAuth grant to the account's
``session_version`` so signing out, a password change, a TOTP reset or
disabling the account ends it.  ``google_reauth_at`` records a fresh Google
sign-in, which a Google-only account needs before it can set a password.
``001_baseline`` creates both from current metadata on a fresh install, so
each is skipped when it already exists.

Revision ID: 030_mcp_grants
Revises: 029_night_journal
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "030_mcp_grants"
down_revision: str | Sequence[str] | None = "029_night_journal"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    insp = sa_inspect(op.get_bind())
    if not insp.has_table("mcp_grants"):
        op.create_table(
            "mcp_grants",
            sa.Column("grant_id", sa.String(255), primary_key=True),
            sa.Column(
                "user_id",
                sa.Integer(),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("session_version", sa.Integer(), nullable=False),
            sa.Column("created_at", sa.DateTime(), nullable=False),
        )
    if "google_reauth_at" not in {c["name"] for c in insp.get_columns("users")}:
        op.add_column("users", sa.Column("google_reauth_at", sa.DateTime()))


def downgrade() -> None:
    op.drop_column("users", "google_reauth_at")
    op.drop_table("mcp_grants")
