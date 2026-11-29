"""Device tokens: one long-lived credential per signed-in app install.

The raw token is 32 random bytes, shown once at creation; only its SHA-256 is
stored.  A token resolves only while it is unrevoked and its
``session_version`` equals the user's, so a password change on another device
still signs this one out.
"""

from __future__ import annotations

import base64
import hashlib
import secrets

from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from snore.database import models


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


async def revoke(db: AsyncSession, device_id: int) -> None:
    await db.execute(
        update(models.DeviceToken)
        .where(
            models.DeviceToken.id == device_id,
            models.DeviceToken.revoked_at.is_(None),
        )
        .values(revoked_at=datetime.now(UTC))
    )


# ---------------------------------------------------------------------------
# Mobile one-time grants (login codes and connect tickets)
# ---------------------------------------------------------------------------

LOGIN_CODE_TTL = timedelta(minutes=2)
CONNECT_TICKET_TTL = timedelta(seconds=60)


def s256_challenge(verifier: str) -> str:
    """RFC 7636 S256: base64url(SHA-256(verifier)) without padding."""
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


async def issue_grant(
    db: AsyncSession,
    *,
    kind: str,
    user_id: int,
    ttl: timedelta,
    profile_id: int | None = None,
    app_challenge: str | None = None,
    device_token_id: int | None = None,
) -> str:
    """Store a single-use grant and return its raw secret (shown once)."""
    raw, secret_hash = new_device_token()
    db.add(
        models.MobileAuthGrant(
            kind=kind,
            secret_hash=secret_hash,
            user_id=user_id,
            profile_id=profile_id,
            app_challenge=app_challenge,
            device_token_id=device_token_id,
            expires_at=datetime.now(UTC) + ttl,
        )
    )
    await db.flush()
    return raw


async def consume_grant(
    db: AsyncSession, *, kind: str, raw: str
) -> models.MobileAuthGrant | None:
    """Atomically mark an unexpired, unused grant consumed and return it."""
    now = datetime.now(UTC)
    secret_hash = hash_device_token(raw)
    result = await db.execute(
        update(models.MobileAuthGrant)
        .where(
            models.MobileAuthGrant.secret_hash == secret_hash,
            models.MobileAuthGrant.kind == kind,
            models.MobileAuthGrant.consumed_at.is_(None),
            models.MobileAuthGrant.expires_at > now,
        )
        .values(consumed_at=now)
    )
    if int(result.rowcount) != 1:  # type: ignore[attr-defined]
        return None
    return (
        await db.execute(
            select(models.MobileAuthGrant).where(
                models.MobileAuthGrant.secret_hash == secret_hash
            )
        )
    ).scalar_one()
