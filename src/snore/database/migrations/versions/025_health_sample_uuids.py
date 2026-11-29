"""Add ``health_sample_uuids``, mapping HealthKit UUIDs to sample rows.

HealthKit deletions arrive by UUID, and distinct HealthKit samples with
identical content deduplicate into one ``health_samples`` row (as can a
HealthKit sample and an ``export.zip`` row).  Each UUID gets its own mapping
row, so a sample row is deleted only once every UUID mapped to it is gone.

Revision ID: 025_health_sample_uuids
Revises: 023_analysis_results_covering_index
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "025_health_sample_uuids"
down_revision: str | Sequence[str] | None = "023_analysis_results_covering_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "health_sample_uuids"
_INDEX = "ix_health_sample_uuids_health_sample_id"


def upgrade() -> None:
    if sa_inspect(op.get_bind()).has_table(_TABLE):
        return
    op.create_table(
        _TABLE,
        sa.Column(
            "profile_id",
            sa.Integer(),
            sa.ForeignKey("profiles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("external_uuid", sa.String(36), primary_key=True),
        sa.Column(
            "health_sample_id",
            sa.Integer(),
            sa.ForeignKey("health_samples.id", ondelete="CASCADE"),
            nullable=False,
        ),
    )
    op.create_index(_INDEX, _TABLE, ["health_sample_id"])


def downgrade() -> None:
    op.drop_table(_TABLE)
