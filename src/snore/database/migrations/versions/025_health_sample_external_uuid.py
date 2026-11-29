"""Add ``health_samples.external_uuid`` for HealthKit sync.

HealthKit samples carry a UUID, and deletions arrive by UUID.  A row from the
``export.zip`` import has none until a HealthKit sample with the same dedup key
adopts it (``HealthSampleImporter.adopt_uuids``).  The partial unique index
keeps a UUID to one row per profile and leaves zip rows unconstrained.

Revision ID: 025_health_sample_external_uuid
Revises: 023_analysis_results_covering_index
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op
from sqlalchemy import inspect as sa_inspect

revision: str = "025_health_sample_external_uuid"
down_revision: str | Sequence[str] | None = "023_analysis_results_covering_index"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "health_samples"
_COLUMN = "external_uuid"
_INDEX = "uq_health_samples_profile_external_uuid"


def upgrade() -> None:
    inspector = sa_inspect(op.get_bind())
    if _COLUMN not in {c["name"] for c in inspector.get_columns(_TABLE)}:
        op.add_column(_TABLE, sa.Column(_COLUMN, sa.String(36), nullable=True))
    if _INDEX not in {ix["name"] for ix in inspector.get_indexes(_TABLE)}:
        op.create_index(
            _INDEX,
            _TABLE,
            ["profile_id", _COLUMN],
            unique=True,
            sqlite_where=sa.text(f"{_COLUMN} IS NOT NULL"),
        )


def downgrade() -> None:
    op.drop_index(_INDEX, table_name=_TABLE)
    # SQLite 3.35+ drops a column in place; no table rebuild of the expression index.
    op.drop_column(_TABLE, _COLUMN)
