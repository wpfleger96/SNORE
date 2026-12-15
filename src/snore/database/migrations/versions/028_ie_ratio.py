"""Store I:E as OSCAR's Ti/Te ratio (0.5) instead of the device's percent (50).

ResMed records I:E in percent, and the parser used to store it as recorded.  It
now divides by 100 at import, as OSCAR does (``resmed_loader.cpp``); this
revision applies the same scale to existing rows: the STR daily
``statistics.ie_ratio_*`` columns, and each ``ie_ratio`` waveform's samples,
``min_value``/``max_value``/``mean_value`` and ``unit`` (``%`` becomes ``''``).
Blobs are float32 ``(timestamp, value)`` pairs; only the value column changes.

Alembic runs a revision once, so nothing is divided twice, and new imports
decode the raw source through the revised parser.  All rewrites share the
migration's transaction: a malformed blob aborts the whole upgrade.  The
segmented-breath ``i_e_ratio`` is already Ti/Te and is not touched.

Downgrade multiplies by 100 and restores the ``%`` unit.

Revision ID: 028_ie_ratio
Revises: 027_health_sample_uuids
"""

from collections.abc import Sequence

import numpy as np
import sqlalchemy as sa

from alembic import op

revision: str = "028_ie_ratio"
down_revision: str | Sequence[str] | None = "027_health_sample_uuids"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Spelled out so this revision never moves with a later model change.
_STAT_COLUMNS = ("ie_ratio_median", "ie_ratio_95th", "ie_ratio_max")
_WAVEFORM_TYPE = "ie_ratio"
_BATCH_ROWS = 64


def _rescale(factor: float, unit: str) -> None:
    bind = op.get_bind()
    sets = ", ".join(f"{c} = {c} * :f" for c in _STAT_COLUMNS)
    bind.execute(sa.text(f"UPDATE statistics SET {sets}"), {"f": factor})

    ids = (
        bind.execute(
            sa.text("SELECT id FROM waveforms WHERE waveform_type = :t"),
            {"t": _WAVEFORM_TYPE},
        )
        .scalars()
        .all()
    )
    for start in range(0, len(ids), _BATCH_ROWS):
        batch = ids[start : start + _BATCH_ROWS]
        rows = bind.execute(
            sa.text("SELECT id, data_blob FROM waveforms WHERE id IN :ids").bindparams(
                sa.bindparam("ids", expanding=True)
            ),
            {"ids": batch},
        ).all()
        updates = []
        for row_id, blob in rows:
            pairs = np.frombuffer(blob, dtype=np.float32).reshape(-1, 2).copy()
            pairs[:, 1] *= np.float32(factor)
            updates.append({"id": row_id, "blob": pairs.tobytes()})
        if updates:
            bind.execute(
                sa.text("UPDATE waveforms SET data_blob = :blob WHERE id = :id"),
                updates,
            )

    bind.execute(
        sa.text(
            "UPDATE waveforms SET min_value = min_value * :f, "
            "max_value = max_value * :f, mean_value = mean_value * :f, unit = :u "
            "WHERE waveform_type = :t"
        ),
        {"f": factor, "u": unit, "t": _WAVEFORM_TYPE},
    )


def upgrade() -> None:
    _rescale(0.01, "")


def downgrade() -> None:
    _rescale(100.0, "%")
