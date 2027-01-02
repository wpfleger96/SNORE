"""Shared pieces of the auth router package: response headers, request-model
field caps, session-cookie issuance and reissue, and oauth_attempts housekeeping."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import NamedTuple

from fastapi import Response
from fastapi.responses import RedirectResponse
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.config import AppConfig
from snore.auth.actor import ActorContext
from snore.auth.session_cookie import set_session_cookie
from snore.database import models


class SessionTicket(NamedTuple):
    """Everything needed to issue a session cookie for a resolved login."""

    user_id: int
    profile_id: int
    session_version: int
    # Set when reissuing for a device caller: the cookie stays bound to it.
    device_token_id: int | None = None
    # A bearer caller has no cookie jar, so it gets no cookie.
    via_bearer: bool = False


def apply_session_cookie(
    response: Response, cfg: AppConfig, ticket: SessionTicket
) -> None:
    """Set the signed session cookie — the single ``is_multiuser`` gate.

    Local mode has no session cookie: the auth middleware auto-resolves the
    local actor and ignores cookies entirely.
    """
    if not cfg.is_multiuser or ticket.via_bearer:
        return
    set_session_cookie(
        response,
        secret=cfg.session_secret,
        user_id=ticket.user_id,
        active_profile_id=ticket.profile_id,
        session_version=ticket.session_version,
        secure=cfg.secure_cookie,
        device_token_id=ticket.device_token_id,
    )


async def reissue_session(
    response: Response,
    cfg: AppConfig,
    db: AsyncSession,
    actor: ActorContext,
    *,
    profile_id: int,
    session_version: int,
) -> None:
    """Re-issue the caller's session after a profile switch or version bump.

    A device caller (bearer or device-bound cookie) keeps its binding: the
    device token row takes the new profile and session version, so that
    device stays signed in natively, in its web view and for background sync,
    while every other device and browser is signed out by the bump.
    """
    if actor.device_token_id is not None:
        await db.execute(
            update(models.DeviceToken)
            .where(models.DeviceToken.id == actor.device_token_id)
            .values(active_profile_id=profile_id, session_version=session_version)
        )
    apply_session_cookie(
        response,
        cfg,
        SessionTicket(
            actor.user_id,
            profile_id,
            session_version,
            actor.device_token_id,
            actor.via_bearer,
        ),
    )


# The phone app's callback for Google sign-in: a private-use scheme named after
# the app's reverse-domain bundle ID, as RFC 8252 §7.1 recommends.  ``://`` is
# kept because the app's sign-in sheet matches the scheme alone.
APP_CALLBACK = "io.pfleger.snore://auth/callback"

# Carries the pending second-factor token from Google's callback to the TOTP
# step, so it never appears in a URL.
TOTP_PENDING_COOKIE = "snore_totp_pending"
TOTP_PENDING_COOKIE_PATH = "/api/v1/auth/login/totp"


def issue_session_redirect(
    cfg: AppConfig, ticket: SessionTicket, url: str = "/dashboard"
) -> RedirectResponse:
    """302 redirect carrying a freshly issued session cookie."""
    response = RedirectResponse(url=url, status_code=302)
    apply_session_cookie(response, cfg, ticket)
    return response


# Conservative character bounds on model fields so Pydantic rejects oversized
# inputs before the byte validator runs.  The auth body ceiling in
# CsrfMiddleware (_AUTH_BODY_LIMIT) is the first resource boundary; these
# model limits are the second.
EMAIL_MAX_LEN = 254  # RFC 5321 maximum email length
PASSWORD_MAX_CHARS = 4096  # Conservative char cap; byte validator refines to 1024 bytes
TOKEN_MAX_LEN = 256  # Invite tokens are 43-char URL-safe base64; cap with margin


async def purge_expired_oauth_attempts(db: AsyncSession, now: datetime) -> int:
    """Delete stale oauth_attempts rows and return the count removed.

    Retains rows for 1 day after expiry/consumption to preserve replay-detection
    capability.  Caps each call at 1000 rows to bound lock hold time.

    Called from both the startup sweep in app.py and the opportunistic on-path
    cleanup below — single predicate definition.
    """
    retention = now - timedelta(days=1)
    # Collect IDs to delete (SELECT … LIMIT 1000) then delete by ID —
    # portable across dialects, avoids DELETE … LIMIT quirks.
    stale_ids = (
        (
            await db.execute(
                select(models.OauthAttempt.id)
                .where(
                    (models.OauthAttempt.expires_at < retention)
                    | (
                        models.OauthAttempt.consumed_at.is_not(None)
                        & (models.OauthAttempt.consumed_at < retention)
                    )
                )
                .order_by(models.OauthAttempt.id)
                .limit(1000)
            )
        )
        .scalars()
        .all()
    )

    # One-time mobile grants (codes, tickets) live minutes; same retention.
    await db.execute(
        delete(models.MobileAuthGrant).where(
            models.MobileAuthGrant.expires_at < retention
        )
    )

    if not stale_ids:
        return 0

    await db.execute(
        delete(models.OauthAttempt).where(models.OauthAttempt.id.in_(stale_ids))
    )
    return len(stale_ids)


async def opportunistic_purge_oauth_attempts(db: AsyncSession) -> None:
    """Delete expired/consumed oauth_attempts rows opportunistically.

    Called from the password-login, invite-redeem, and Google flow-initiation
    paths to bound table growth between restarts.  Failures are silently
    swallowed — this is best-effort cleanup, not a hard requirement.
    """
    try:
        await purge_expired_oauth_attempts(db, datetime.now(UTC))
    except Exception:
        pass  # Best-effort; never block the calling path.
