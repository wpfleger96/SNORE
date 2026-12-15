"""Migration 028 stores device I:E as a Ti/Te ratio instead of percent."""

import sqlite3

from pathlib import Path

import numpy as np
import pytest

from alembic import command as alembic_command
from alembic.config import Config

from snore.database.session import (
    _build_alembic_config,
    cleanup_database,
    init_database,
)

_PRE_028 = "027_health_sample_uuids"
_TIMESTAMPS = [0.0, 2.0, 4.0]
_IE_PERCENT = [40.0, 50.0, 60.0]
_TI_SECONDS = [1.0, 1.25, 1.5]


def _blob(values: list[float]) -> bytes:
    return np.column_stack([_TIMESTAMPS, values]).astype(np.float32).tobytes()


async def _db_at_027(tmp_path: Path) -> tuple[str, Config]:
    db_path = str(tmp_path / "pre028.db")
    cfg = _build_alembic_config(f"sqlite:///{db_path}")
    await init_database(db_path)
    await cleanup_database()
    alembic_command.downgrade(cfg, _PRE_028)
    return db_path, cfg


def _seed(db_path: str, ie_blob: bytes) -> None:
    con = sqlite3.connect(db_path)
    try:
        con.executemany(
            "INSERT INTO statistics (session_id, obstructive_apneas, central_apneas, "
            "mixed_apneas, hypopneas, reras, unclassified_apneas, flow_limitations, "
            "ie_ratio_median, ie_ratio_95th, ie_ratio_max) "
            "VALUES (?, 0, 0, 0, 0, 0, 0, 0, ?, ?, ?)",
            [(1, 50.0, 60.0, 70.0), (2, None, None, None)],
        )
        con.executemany(
            "INSERT INTO waveforms (id, session_id, waveform_type, sample_rate, unit, "
            "min_value, max_value, mean_value, data_blob, sample_count) "
            "VALUES (?, 1, ?, 0.5, ?, ?, ?, ?, ?, 3)",
            [
                (1, "ie_ratio", "%", 40.0, 60.0, 50.0, ie_blob),
                (2, "ti", "seconds", 1.0, 1.5, 1.25, _blob(_TI_SECONDS)),
            ],
        )
        con.commit()
    finally:
        con.close()


def _state(db_path: str) -> tuple[list[tuple], list[tuple]]:
    con = sqlite3.connect(db_path)
    try:
        stats = con.execute(
            "SELECT session_id, ie_ratio_median, ie_ratio_95th, ie_ratio_max "
            "FROM statistics ORDER BY session_id"
        ).fetchall()
        waveforms = con.execute(
            "SELECT id, unit, min_value, max_value, mean_value, sample_count, "
            "data_blob FROM waveforms ORDER BY id"
        ).fetchall()
        return stats, waveforms
    finally:
        con.close()


def _pairs(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).reshape(-1, 2)


async def test_upgrade_converts_ie_percent_to_ratio_once(tmp_path: Path) -> None:
    db_path, cfg = await _db_at_027(tmp_path)
    _seed(db_path, _blob(_IE_PERCENT))

    alembic_command.upgrade(cfg, "head")
    alembic_command.upgrade(cfg, "head")

    stats, waveforms = _state(db_path)
    assert stats == [
        (1, pytest.approx(0.5), pytest.approx(0.6), pytest.approx(0.7)),
        (2, None, None, None),
    ]
    ie, ti = waveforms
    assert ie[:6] == (
        1,
        "",
        pytest.approx(0.4),
        pytest.approx(0.6),
        pytest.approx(0.5),
        3,
    )
    np.testing.assert_allclose(_pairs(ie[6])[:, 0], _TIMESTAMPS)
    np.testing.assert_allclose(_pairs(ie[6])[:, 1], [0.4, 0.5, 0.6], rtol=1e-6)
    assert ti[:6] == (2, "seconds", 1.0, 1.5, 1.25, 3)
    assert ti[6] == _blob(_TI_SECONDS)


async def test_downgrade_restores_percent(tmp_path: Path) -> None:
    db_path, cfg = await _db_at_027(tmp_path)
    _seed(db_path, _blob(_IE_PERCENT))
    alembic_command.upgrade(cfg, "head")

    alembic_command.downgrade(cfg, _PRE_028)

    stats, waveforms = _state(db_path)
    assert stats[0] == (
        1,
        pytest.approx(50.0),
        pytest.approx(60.0),
        pytest.approx(70.0),
    )
    assert waveforms[0][1:3] == ("%", pytest.approx(40.0))
    np.testing.assert_allclose(_pairs(waveforms[0][6])[:, 1], _IE_PERCENT, rtol=1e-6)


async def test_malformed_blob_aborts_without_partial_conversion(
    tmp_path: Path,
) -> None:
    db_path, cfg = await _db_at_027(tmp_path)
    _seed(db_path, _blob(_IE_PERCENT)[:-4])

    with pytest.raises(ValueError):
        alembic_command.upgrade(cfg, "head")

    stats, waveforms = _state(db_path)
    assert stats[0][1] == 50.0
    assert waveforms[0][1:3] == ("%", 40.0)
