"""Mobile Google sign-in: mark app-initiated OAuth attempts and add one-time grants.

``oauth_attempts`` gains ``client`` ("mobile" for the app's system sign-in
sheet) and ``app_challenge`` (the app's PKCE S256 challenge).  The new
``mobile_auth_grants`` table holds short-lived single-use secrets (hash only):
login codes exchanged for a device token, and connect tickets that let the
sign-in sheet start a Google connect flow for a device's user.

Revision ID: 026_mobile_auth
Revises: 024_device_tokens
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "026_mobile_auth"
down_revision: str | Sequence[str] | None = "024_device_tokens"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_ATTEMPTS = "oauth_attempts"
_NEW_COLS = ("client", "app_challenge")
_GRANTS = "mobile_auth_grants"


def upgrade() -> None:
    insp = sa_inspect(op.get_bind())
    existing = {c["name"] for c in insp.get_columns(_ATTEMPTS)}
    if "client" not in existing:
        op.add_column(_ATTEMPTS, sa.Column("client", sa.String(10), nullable=True))
    if "app_challenge" not in existing:
        op.add_column(
            _ATTEMPTS, sa.Column("app_challenge", sa.String(64), nullable=True)
        )
    if _GRANTS in insp.get_table_names():
        return
    op.create_table(
        _GRANTS,
        sa.Column("id", sa.Integer(), nullable=False, autoincrement=True),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("secret_hash", sa.String(64), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("profile_id", sa.Integer(), nullable=True),
        sa.Column("app_challenge", sa.String(64), nullable=True),
        sa.Column("device_token_id", sa.Integer(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_mobile_auth_grants"),
        sa.UniqueConstraint("secret_hash", name="uq_mobile_auth_grants_secret_hash"),
        sa.CheckConstraint(
            "kind IN ('login_code','connect_ticket')",
            name="ck_mobile_auth_grants_chk_mobile_grant_kind",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_mobile_auth_grants_user_id_users",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["profile_id"],
            ["profiles.id"],
            name="fk_mobile_auth_grants_profile_id_profiles",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["device_token_id"],
            ["device_tokens.id"],
            name="fk_mobile_auth_grants_device_token_id_device_tokens",
            ondelete="CASCADE",
        ),
    )


def downgrade() -> None:
    insp = sa_inspect(op.get_bind())
    if _GRANTS in insp.get_table_names():
        op.drop_table(_GRANTS)
    existing = {c["name"] for c in insp.get_columns(_ATTEMPTS)}
    to_drop = [c for c in _NEW_COLS if c in existing]
    if to_drop:
        with op.batch_alter_table(_ATTEMPTS) as batch_op:
            for col in to_drop:
                batch_op.drop_column(col)
