"""Migration 025 adds health_samples.external_uuid with a partial unique index."""

import sqlite3

from pathlib import Path

import pytest

from alembic import command as alembic_command
from alembic.config import Config

from snore.database.session import (
    _build_alembic_config,
    cleanup_database,
    init_database,
)

_PREVIOUS = "023_analysis_results_covering_index"
_INDEX = "uq_health_samples_profile_external_uuid"


def _columns(db_path: str) -> set[str]:
    con = sqlite3.connect(db_path)
    try:
        return {row[1] for row in con.execute("PRAGMA table_info(health_samples)")}
    finally:
        con.close()


def _insert(con: sqlite3.Connection, start: str, external_uuid: str | None) -> None:
    con.execute(
        "INSERT INTO health_samples (profile_id, record_type, source_name, start_time,"
        " end_time, value_text, night_date, ingest_channel, external_uuid, imported_at)"
        " VALUES (1, 'HKCategoryTypeIdentifierSleepAnalysis', 'Watch', ?, ?,"
        " 'AsleepCore', '2026-11-27', 'healthkit', ?, '2026-11-28 00:00:00')",
        (start, start, external_uuid),
    )


async def _db_at_head(tmp_path: Path) -> tuple[str, Config]:
    db_path = str(tmp_path / "snore.db")
    cfg = _build_alembic_config(f"sqlite:///{db_path}")
    await init_database(db_path)
    await cleanup_database()
    return db_path, cfg


async def test_upgrade_from_023_adds_external_uuid_column(tmp_path):
    db_path, cfg = await _db_at_head(tmp_path)
    alembic_command.downgrade(cfg, _PREVIOUS)
    assert "external_uuid" not in _columns(db_path)

    alembic_command.upgrade(cfg, "head")

    assert "external_uuid" in _columns(db_path)


async def test_index_rejects_duplicate_uuid_but_allows_many_nulls(tmp_path):
    db_path, _ = await _db_at_head(tmp_path)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = OFF")
    _insert(con, "2026-11-27 23:00:00", None)
    _insert(con, "2026-11-27 23:01:00", None)
    _insert(con, "2026-11-27 23:02:00", "A")

    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        _insert(con, "2026-11-27 23:03:00", "A")
    con.close()


async def test_downgrade_drops_column_and_index(tmp_path):
    db_path, cfg = await _db_at_head(tmp_path)

    alembic_command.downgrade(cfg, _PREVIOUS)

    assert "external_uuid" not in _columns(db_path)
    con = sqlite3.connect(db_path)
    names = {row[1] for row in con.execute("PRAGMA index_list(health_samples)")}
    con.close()
    assert _INDEX not in names
