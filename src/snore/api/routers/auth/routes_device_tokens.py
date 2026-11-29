"""Device tokens for the mobile app.

Routes (all prefixed /api/v1/auth/device-tokens)
------------------------------------------------
POST   /api/v1/auth/device-tokens                       — Mint a token (cookie session)
GET    /api/v1/auth/device-tokens                       — List the user's live tokens
DELETE /api/v1/auth/device-tokens/{id}                  — Revoke a token
PUT    /api/v1/auth/device-tokens/current/sync-profile  — Set Health sync destination (bearer)
POST   /api/v1/auth/device-tokens/web-session           — Device-bound cookie for the web view (bearer)
POST   /api/v1/auth/device-tokens/exchange              — Mobile Google sign-in code → token
POST   /api/v1/auth/device-tokens/connect-ticket        — One-time ticket to connect Google (bearer)

The app signs in with the ordinary password (+TOTP) routes, mints a token
here with that cookie, and from then on authenticates with
``Authorization: Bearer``.  Its web view runs on a cookie bound to the same
token, so revoking the token signs out the native app, the web view and
background sync together.  Multiuser only; every route is 403 in local mode.
"""

from __future__ import annotations

import hmac

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.config import get_config
from snore.api.constants import NO_STORE
from snore.api.deps import BoundedPathId, ImmediateDbDep, get_db
from snore.api.guards import RequireAuth, RequireWritable
from snore.api.routers.auth._common import (
    TOKEN_MAX_LEN,
    SessionTicket,
    apply_session_cookie,
)
from snore.api.schemas import MessageResponse
from snore.auth import device_tokens
from snore.auth.actor import ActorContext
from snore.auth.session_cookie import clear_session_cookie
from snore.auth.totp import enrollment_required
from snore.database import models


def _require_multiuser() -> None:
    if not get_config().is_multiuser:
        raise HTTPException(status_code=403, detail="Not available in local mode")


router = APIRouter(dependencies=[Depends(_require_multiuser)])


class CreateDeviceTokenRequest(BaseModel):
    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]
    sync_profile_id: int | None = None


class CreateDeviceTokenResponse(BaseModel):
    id: int
    token: str


class DeviceTokenInfo(BaseModel):
    id: int
    name: str
    created_at: datetime
    last_used_at: datetime | None
    current: bool


class SyncProfileRequest(BaseModel):
    profile_id: int | None


class ExchangeRequest(BaseModel):
    code: Annotated[str, StringConstraints(max_length=TOKEN_MAX_LEN)]
    # RFC 7636: 43-128 characters.
    code_verifier: Annotated[str, StringConstraints(min_length=43, max_length=128)]
    name: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
    ]


class ExchangeResponse(BaseModel):
    """Either a device token, or (enrollment pending) a login cookie is set instead."""

    id: int | None = None
    token: str | None = None
    totp_enrollment_required: bool = False


class ConnectTicketResponse(BaseModel):
    ticket: str


async def _owned_live_profile(
    db: AsyncSession, actor: ActorContext, profile_id: int
) -> bool:
    return (
        await db.execute(
            select(models.Profile.id).where(
                models.Profile.id == profile_id,
                models.Profile.user_id == actor.user_id,
                models.Profile.deleting_at.is_(None),
            )
        )
    ).scalar_one_or_none() is not None


async def _mint(
    db: AsyncSession,
    user: models.User,
    profile_id: int,
    name: str,
    sync_profile_id: int | None,
) -> tuple[int, str]:
    """Insert a device token; return ``(id, raw_token)``."""
    raw, token_hash = device_tokens.new_device_token()
    device = models.DeviceToken(
        user_id=user.id,
        token_hash=token_hash,
        name=name,
        active_profile_id=profile_id,
        sync_profile_id=sync_profile_id,
        session_version=user.session_version,
    )
    db.add(device)
    await db.flush()
    return device.id, raw


def _require_bearer(actor: ActorContext) -> int:
    if not actor.via_bearer or actor.device_token_id is None:
        raise HTTPException(status_code=403, detail="Device token required")
    return actor.device_token_id


@router.post("", response_model=CreateDeviceTokenResponse, status_code=201)
async def create_device_token(
    body: CreateDeviceTokenRequest,
    actor: RequireWritable,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Mint a device token from a normal sign-in; the raw token is returned once."""
    if actor.device_token_id is not None:
        raise HTTPException(status_code=403, detail="Sign in again to add a device")
    if body.sync_profile_id is not None and not await _owned_live_profile(
        db, actor, body.sync_profile_id
    ):
        raise HTTPException(status_code=403, detail="Profile not available")

    user = await db.get(models.User, actor.user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    device_id, raw = await _mint(
        db, user, actor.profile_id, body.name, body.sync_profile_id
    )
    response = JSONResponse(
        content=CreateDeviceTokenResponse(id=device_id, token=raw).model_dump(),
        status_code=201,
        headers=NO_STORE,
    )
    # The app switches to the bearer token; drop the login cookie it used here.
    clear_session_cookie(response, secure=get_config().secure_cookie)
    return response


@router.get("", response_model=list[DeviceTokenInfo])
async def list_device_tokens(
    actor: RequireAuth,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> JSONResponse:
    """List the user's live device tokens, newest first.

    A token left behind by anything that bumps ``session_version`` elsewhere
    (a password change, disabling 2FA, unlinking Google) can no longer sign
    in, so it is not listed.
    """
    rows = (
        (
            await db.execute(
                select(models.DeviceToken)
                .join(models.User, models.User.id == models.DeviceToken.user_id)
                .where(
                    models.DeviceToken.user_id == actor.user_id,
                    models.DeviceToken.revoked_at.is_(None),
                    models.DeviceToken.session_version == models.User.session_version,
                )
                .order_by(
                    models.DeviceToken.created_at.desc(), models.DeviceToken.id.desc()
                )
            )
        )
        .scalars()
        .all()
    )
    return JSONResponse(
        content=[
            DeviceTokenInfo(
                id=d.id,
                name=d.name,
                created_at=d.created_at,
                last_used_at=d.last_used_at,
                current=d.id == actor.device_token_id,
            ).model_dump(mode="json")
            for d in rows
        ],
        headers=NO_STORE,
    )


@router.delete("/{token_id}", response_model=MessageResponse)
async def revoke_device_token(
    token_id: BoundedPathId,
    actor: RequireAuth,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Revoke one of the user's device tokens (native app, web view and sync)."""
    device = await db.get(models.DeviceToken, token_id)
    if (
        device is None
        or device.user_id != actor.user_id
        or device.revoked_at is not None
    ):
        raise HTTPException(status_code=404, detail="Device not found")
    await device_tokens.revoke(db, token_id)
    return JSONResponse(content={"message": "Device revoked"}, headers=NO_STORE)


@router.put("/current/sync-profile", response_model=MessageResponse)
async def set_sync_profile(
    body: SyncProfileRequest,
    actor: RequireWritable,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Set (or clear) the profile this device's Health sync writes to."""
    device_id = _require_bearer(actor)
    if body.profile_id is not None and not await _owned_live_profile(
        db, actor, body.profile_id
    ):
        raise HTTPException(status_code=403, detail="Profile not available")
    device = await db.get(models.DeviceToken, device_id)
    if device is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    device.sync_profile_id = body.profile_id
    return JSONResponse(content={"message": "Sync profile updated"}, headers=NO_STORE)


@router.post("/web-session", response_model=MessageResponse)
async def create_web_session(
    actor: RequireAuth,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Issue a session cookie bound to the calling device, for its web view.

    The app calls this on every launch and return to the foreground, so it is
    also where the device's ``last_used_at`` is recorded.
    """
    device_id = _require_bearer(actor)
    user = await db.get(models.User, actor.user_id)
    device = await db.get(models.DeviceToken, device_id)
    if user is None or device is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    device.last_used_at = datetime.now(UTC)
    response = JSONResponse(content={"message": "Web session issued"}, headers=NO_STORE)
    apply_session_cookie(
        response,
        get_config(),
        SessionTicket(actor.user_id, actor.profile_id, user.session_version, device_id),
    )
    return response


@router.post("/exchange", response_model=ExchangeResponse)
async def exchange_login_code(
    body: ExchangeRequest,
    # Function scope commits before the response is sent, so the app never
    # holds a token whose row failed to commit.
    db: Annotated[AsyncSession, Depends(get_db, scope="function")],
) -> JSONResponse:
    """Exchange a mobile Google sign-in code and its PKCE verifier for a device token.

    The code is single-use and expires after two minutes; the verifier proves
    the caller is the app that started the flow, so another app registered for
    ``io.pfleger.snore://`` cannot use an intercepted code.  Health sync starts off
    (``sync_profile_id`` null).  If the account must still enroll in TOTP, a
    normal login cookie is set instead so the app can run enrollment first.
    CSRF-exempt when it carries no ``Origin`` (the native app): the one-time
    code is the credential.
    """
    cfg = get_config()
    grant = await device_tokens.consume_grant(db, kind="login_code", raw=body.code)
    if (
        grant is None
        or grant.app_challenge is None
        or grant.profile_id is None
        or not hmac.compare_digest(
            device_tokens.s256_challenge(body.code_verifier), grant.app_challenge
        )
    ):
        raise HTTPException(status_code=401, detail="Authentication failed")
    user = await db.get(models.User, grant.user_id)
    if user is None or user.disabled_at is not None:
        raise HTTPException(status_code=401, detail="Authentication failed")

    if enrollment_required(user, require_totp=cfg.require_totp):
        response = JSONResponse(
            content=ExchangeResponse(totp_enrollment_required=True).model_dump(),
            headers=NO_STORE,
        )
        apply_session_cookie(
            response,
            cfg,
            SessionTicket(user.id, grant.profile_id, user.session_version),
        )
        return response

    device_id, raw = await _mint(db, user, grant.profile_id, body.name, None)
    response = JSONResponse(
        content=ExchangeResponse(id=device_id, token=raw).model_dump(),
        headers=NO_STORE,
    )
    # A leftover cookie would outrank the new bearer token.
    clear_session_cookie(response, secure=cfg.secure_cookie)
    return response


@router.post("/connect-ticket", response_model=ConnectTicketResponse)
async def create_connect_ticket(
    actor: RequireWritable,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> JSONResponse:
    """Issue a 60-second single-use ticket for ``GET /auth/google/connect``.

    The app opens the connect flow in its system sign-in sheet, which has no
    SNORE session; the ticket identifies this device's user there without
    putting the device token in a URL.
    """
    device_id = _require_bearer(actor)
    ticket = await device_tokens.issue_grant(
        db,
        kind="connect_ticket",
        user_id=actor.user_id,
        device_token_id=device_id,
        ttl=device_tokens.CONNECT_TICKET_TTL,
    )
    return JSONResponse(
        content=ConnectTicketResponse(ticket=ticket).model_dump(), headers=NO_STORE
    )
