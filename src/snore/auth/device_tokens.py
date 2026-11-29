"""Device tokens: one long-lived credential per signed-in app install.

The raw token is 32 random bytes, shown once at creation; only its SHA-256 is
stored.  A token resolves only while it is unrevoked and its
``session_version`` equals the user's, so a password change on another device
still signs this one out.
"""

from __future__ import annotations

import hashlib
import secrets

from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from snore.database import models

# last_used_at is a coarse activity hint; bound the write rate.
_TOUCH_INTERVAL = timedelta(minutes=1)


def hash_device_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def new_device_token() -> tuple[str, str]:
    """Return ``(raw_token, token_hash)``."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_device_token(raw)


async def find_by_raw_token(db: AsyncSession, raw: str) -> models.DeviceToken | None:
    return (
        await db.execute(
            select(models.DeviceToken).where(
                models.DeviceToken.token_hash == hash_device_token(raw)
            )
        )
    ).scalar_one_or_none()


def is_live(device: models.DeviceToken, user: models.User) -> bool:
    """True when ``device`` may still authenticate ``user``."""
    return (
        device.user_id == user.id
        and device.revoked_at is None
        and user.disabled_at is None
        and device.session_version == user.session_version
    )


def needs_touch(device: models.DeviceToken, now: datetime) -> bool:
    return device.last_used_at is None or now - device.last_used_at >= _TOUCH_INTERVAL


async def touch(db: AsyncSession, device_id: int, now: datetime) -> None:
    await db.execute(
        update(models.DeviceToken)
        .where(models.DeviceToken.id == device_id)
        .values(last_used_at=now)
    )


async def revoke(db: AsyncSession, device_id: int) -> None:
    await db.execute(
        update(models.DeviceToken)
        .where(
            models.DeviceToken.id == device_id,
            models.DeviceToken.revoked_at.is_(None),
        )
        .values(revoked_at=datetime.now(UTC))
    )
