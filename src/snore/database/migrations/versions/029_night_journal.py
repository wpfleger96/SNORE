"""Add ``night_journal`` and ``night_bookmarks``; make ``profiles.height_cm`` a float.

The user's own data for each night (notes, feeling, weight, bookmarks), keyed
by profile and noon-split night date.  ``001_baseline`` creates both tables
from current metadata on a fresh install, so creation is skipped when a table
already exists.

``height_cm`` changes from INTEGER to FLOAT so 175.5 cm survives.  SQLite keeps
a non-integral value in an INTEGER-affinity column as REAL, so the declared
type matters only on other dialects; SQLite is left alone rather than
rebuilding ``profiles``, which every profile-owned table references.

Revision ID: 029_night_journal
Revises: 028_ie_ratio
"""

from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "029_night_journal"
down_revision: str | Sequence[str] | None = "028_ie_ratio"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JOURNAL = "night_journal"
_BOOKMARKS = "night_bookmarks"


def _profile_fk() -> sa.Column[int]:
    return sa.Column(
        "profile_id",
        sa.Integer(),
        sa.ForeignKey("profiles.id", ondelete="CASCADE"),
        nullable=False,
    )


def _timestamps() -> list[sa.Column[datetime]]:
    return [
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
    ]


def upgrade() -> None:
    bind = op.get_bind()
    insp = sa_inspect(bind)
    if not insp.has_table(_JOURNAL):
        op.create_table(
            _JOURNAL,
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            _profile_fk(),
            sa.Column("night_date", sa.Date(), nullable=False),
            sa.Column("notes", sa.Text(), nullable=True),
            sa.Column("feeling", sa.SmallInteger(), nullable=True),
            sa.Column("weight_kg", sa.Float(), nullable=True),
            *_timestamps(),
            sa.UniqueConstraint(
                "profile_id", "night_date", name="uq_night_journal_night"
            ),
            sa.CheckConstraint(
                "feeling IS NULL OR (feeling >= 0 AND feeling <= 100)",
                name="chk_night_journal_feeling",
            ),
            sa.CheckConstraint(
                "weight_kg IS NULL OR (weight_kg > 0 AND weight_kg < 700)",
                name="chk_night_journal_weight",
            ),
        )
    if not insp.has_table(_BOOKMARKS):
        op.create_table(
            _BOOKMARKS,
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            _profile_fk(),
            sa.Column("night_date", sa.Date(), nullable=False),
            sa.Column("start_time", sa.DateTime(), nullable=False),
            sa.Column("end_time", sa.DateTime(), nullable=False),
            sa.Column("note", sa.String(500), nullable=True),
            *_timestamps(),
            sa.CheckConstraint(
                "end_time >= start_time", name="chk_night_bookmark_range"
            ),
        )
        op.create_index(
            "ix_night_bookmarks_profile_night",
            _BOOKMARKS,
            ["profile_id", "night_date"],
        )
    if bind.dialect.name != "sqlite":
        op.alter_column("profiles", "height_cm", type_=sa.Float())


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "sqlite":
        op.alter_column("profiles", "height_cm", type_=sa.Integer())
    op.drop_table(_BOOKMARKS)
    op.drop_table(_JOURNAL)
