"""Migration 029 adds the night journal tables and keeps profile heights."""

import sqlite3

from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config

from snore.database.session import (
    _build_alembic_config,
    cleanup_database,
    init_database,
)

_PREVIOUS = "028_ie_ratio"
_NEW_TABLES = {"night_journal", "night_bookmarks"}


def _tables(db_path: str) -> set[str]:
    con = sqlite3.connect(db_path)
    try:
        return {
            r[0]
            for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        con.close()


def _execute(db_path: str, sql: str) -> list[tuple]:
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(sql).fetchall()
        con.commit()
        return rows
    finally:
        con.close()


def _height_type(db_path: str) -> str:
    rows = _execute(db_path, "PRAGMA table_info(profiles)")
    return next(r[2] for r in rows if r[1] == "height_cm")


def _make_height_integer(db_path: str) -> None:
    """Give profiles the pre-029 INTEGER height column, as legacy installs have."""
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA writable_schema=ON")
        con.execute(
            "UPDATE sqlite_master SET sql = replace(sql, 'height_cm FLOAT', "
            "'height_cm INTEGER') WHERE type='table' AND name='profiles'"
        )
        con.commit()
    finally:
        con.close()
    assert _height_type(db_path) == "INTEGER"


async def _db_at_head(tmp_path: Path) -> tuple[str, Config]:
    db_path = str(tmp_path / "snore.db")
    cfg = _build_alembic_config(f"sqlite:///{db_path}")
    await init_database(db_path)
    await cleanup_database()
    return db_path, cfg


async def test_fresh_install_has_journal_tables(tmp_path):
    db_path, _ = await _db_at_head(tmp_path)

    assert _NEW_TABLES <= _tables(db_path)


async def test_populated_upgrade_keeps_profiles_and_stores_fractional_height(
    tmp_path,
):
    db_path, cfg = await _db_at_head(tmp_path)
    alembic_command.downgrade(cfg, _PREVIOUS)
    assert not _NEW_TABLES & _tables(db_path)
    _make_height_integer(db_path)
    _execute(
        db_path,
        "INSERT INTO users (id, canonical_email, role, session_version, preferences, "
        "google_link_disabled, created_at, updated_at) VALUES (1, 'a@example.com', "
        "'member', 0, '{}', 0, '2025-01-01 00:00:00', '2025-01-01 00:00:00')",
    )
    _execute(
        db_path,
        "INSERT INTO profiles (id, user_id, name, height_cm, settings, created_at, "
        "updated_at) VALUES (7, 1, 'P', 180, '{}', '2025-01-01 00:00:00', "
        "'2025-01-01 00:00:00')",
    )

    _execute(
        db_path,
        "INSERT INTO devices (id, profile_id, manufacturer, model, serial_number, "
        "first_seen) "
        "VALUES (3, 7, 'ResMed', 'AirSense', 'SN1', '2025-01-01 00:00:00')",
    )

    alembic_command.upgrade(cfg, "head")

    assert _NEW_TABLES <= _tables(db_path)
    assert _height_type(db_path) == "INTEGER"
    assert _execute(db_path, "SELECT id, height_cm FROM profiles") == [(7, 180)]
    assert _execute(db_path, "SELECT id, profile_id FROM devices") == [(3, 7)]
    _execute(db_path, "UPDATE profiles SET height_cm = 175.5 WHERE id = 7")
    assert _execute(db_path, "SELECT height_cm, typeof(height_cm) FROM profiles") == [
        (175.5, "real")
    ]
    assert _execute(db_path, "PRAGMA foreign_key_check") == []


async def test_downgrade_drops_journal_tables(tmp_path):
    db_path, cfg = await _db_at_head(tmp_path)

    alembic_command.downgrade(cfg, _PREVIOUS)

    assert not _NEW_TABLES & _tables(db_path)
    assert "profiles" in _tables(db_path)
