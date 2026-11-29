"""Migration 025 adds the health_sample_uuids mapping table."""

import sqlite3

from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config

from snore.database.session import (
    _build_alembic_config,
    cleanup_database,
    init_database,
)

_PREVIOUS = "023_analysis_results_covering_index"


def _tables(db_path: str) -> set[str]:
    con = sqlite3.connect(db_path)
    try:
        return {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        con.close()


async def _db_at_head(tmp_path: Path) -> tuple[str, Config]:
    db_path = str(tmp_path / "snore.db")
    cfg = _build_alembic_config(f"sqlite:///{db_path}")
    await init_database(db_path)
    await cleanup_database()
    return db_path, cfg


async def test_upgrade_from_023_creates_mapping_table(tmp_path):
    db_path, cfg = await _db_at_head(tmp_path)
    alembic_command.downgrade(cfg, _PREVIOUS)
    assert "health_sample_uuids" not in _tables(db_path)

    alembic_command.upgrade(cfg, "head")

    assert "health_sample_uuids" in _tables(db_path)


async def test_downgrade_drops_mapping_table(tmp_path):
    db_path, cfg = await _db_at_head(tmp_path)

    alembic_command.downgrade(cfg, _PREVIOUS)

    assert "health_sample_uuids" not in _tables(db_path)
    assert "health_samples" in _tables(db_path)
