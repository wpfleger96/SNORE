"""Session routes: password login, logout, demo login, status, profile switch.

Routes
------
POST /api/v1/auth/login
POST /api/v1/auth/logout
POST /api/v1/auth/demo-login
GET  /api/v1/auth/status
POST /api/v1/auth/active-profile

Security controls
-----------------
- Generic error for wrong-email vs wrong-password (timing equalization via
  dummy Argon2id verification on unknown emails).
- Lockout: per (canonical_email, trusted_client_ip) exponential back-off.
  Lockout check applies on login; failure records on wrong password or
  locked user; success clears the record.
- Disabled users are rejected on all paths.
"""

from __future__ import annotations

import logging

from datetime import UTC, datetime
from typing import Annotated
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.client_ip import get_client_ip
from snore.api.config import get_config
from snore.api.constants import NO_STORE
from snore.api.deps import DbDep, ImmediateDbDep, WriteScopeDep
from snore.api.guards import RequireAuth
from snore.api.routers.auth._common import (
    APP_CALLBACK,
    EMAIL_MAX_LEN,
    PASSWORD_MAX_CHARS,
    TOTP_PENDING_COOKIE,
    TOTP_PENDING_COOKIE_PATH,
    SessionTicket,
    apply_session_cookie,
    opportunistic_purge_oauth_attempts,
    reissue_session,
)
from snore.api.schemas import MessageResponse, TotpLoginResponse
from snore.auth import device_tokens
from snore.auth.actor import ActorContext, Role
from snore.auth.emails import normalize_email
from snore.auth.factory import ActorContextFactory
from snore.auth.lockout import get_lockout_store
from snore.auth.passwords import (
    dummy_verify_async,
    validate_password_bytes,
    verify_password_async,
)
from snore.auth.session_cookie import clear_session_cookie
from snore.auth.totp import (
    consume_pending_token,
    decode_totp_pending_token,
    encode_totp_pending_token,
    is_token_consumed,
    verify_totp_or_recovery,
)
from snore.database import models

router = APIRouter()


class LoginRequest(BaseModel):
    email: Annotated[str, StringConstraints(max_length=EMAIL_MAX_LEN)]
    password: Annotated[str, StringConstraints(max_length=PASSWORD_MAX_CHARS)]


class LoginResponse(BaseModel):
    message: str | None = None
    totp_required: bool = False
    pending_token: str | None = None


class TotpChallengeRequest(BaseModel):
    # Omitted after a Google sign-in, whose token arrives in a cookie instead.
    pending_token: Annotated[str, StringConstraints(max_length=512)] | None = None
    code: Annotated[str, StringConstraints(max_length=32)]


class ActiveProfileRequest(BaseModel):
    profile_id: int


class ProfileInfo(BaseModel):
    id: int
    name: str


class UserInfo(BaseModel):
    id: int
    email: str
    display_name: str | None
    role: str
    totp_enabled: bool = False


class AuthStatusResponse(BaseModel):
    authenticated: bool
    auth_mode: str  # "local" | "multiuser"
    user: UserInfo | None = None
    profiles: list[ProfileInfo] = []
    active_profile_id: int | None = None
    demo_available: bool = False
    totp_enrollment_required: bool = False


logger = logging.getLogger(__name__)


def _auth_failed(outcome: str, ip: str) -> HTTPException:
    """Log a refused sign-in and return the generic 401 to raise.

    ``outcome`` is a fixed code for alerting; the line never carries the
    email address or any submitted credential.
    """
    logger.warning("auth_failure outcome=%s client_ip=%s", outcome, ip)
    return HTTPException(status_code=401, detail="Authentication failed")


@router.post("/login", response_model=LoginResponse)
async def login(
    request: Request,
    body: LoginRequest,
    db: DbDep,
    write_scope: WriteScopeDep,
) -> JSONResponse:
    """Authenticate with email + password; set session cookie on success.

    Every check runs on an ordinary read session, so a failed password never
    takes the SQLite write lock.  A correct password does, in a short write
    scope that re-checks the account and commits before the response; a
    re-check that refuses the sign-in has still waited for the lock.  A TOTP
    password step takes the lock only to store a rehashed password.
    """
    cfg = get_config()
    lockout = get_lockout_store()
    canonical = normalize_email(body.email)
    ip = get_client_ip(request)

    # Validate password byte length before the user lookup or any KDF.
    try:
        validate_password_bytes(body.password)
    except ValueError:
        await dummy_verify_async()
        raise _auth_failed("password_too_long", ip) from None

    # Check lockout before the user lookup.
    if lockout.is_locked(canonical, ip):
        # Return a generic 401 — don't reveal that it's specifically a lockout.
        raise _auth_failed("locked", ip)

    # Look up user.
    user_row = (
        (
            await db.execute(
                select(models.User).where(models.User.canonical_email == canonical)
            )
        )
        .scalars()
        .first()
    )

    if user_row is None or user_row.password_hash is None:
        # Unknown email or password-less account → dummy verify + generic error.
        await dummy_verify_async()
        lockout.record_failure(canonical, ip)
        raise _auth_failed("unknown_account", ip)

    if user_row.disabled_at is not None:
        await dummy_verify_async()
        lockout.record_failure(canonical, ip)
        raise _auth_failed("disabled_account", ip)

    ok, new_hash = await verify_password_async(user_row.password_hash, body.password)
    if not ok:
        lockout.record_failure(canonical, ip)
        raise _auth_failed("bad_password", ip)

    lockout.record_success(canonical, ip)

    # TOTP 2FA branch: if the user has active TOTP enrollment, return a
    # time-limited pending token for the second factor instead of issuing a
    # full session cookie.  The full session cookie is withheld until both
    # factors complete — issuing it after password success and validating TOTP
    # lazily would let users bypass 2FA (e.g., by clearing cookies or using
    # the cookie directly before the TOTP check runs).  last_login_at is
    # updated only when full auth completes (POST /login/totp).
    if user_row.totp_secret is not None and user_row.totp_enabled_at is not None:
        if new_hash is not None:
            async with write_scope() as wdb:
                user = await _recheck_user(wdb, user_row, ip)
                user.password_hash = new_hash
        return JSONResponse(
            content={
                "totp_required": True,
                "pending_token": encode_totp_pending_token(
                    cfg.session_secret, user_row.id, user_row.session_version
                ),
            },
            headers=NO_STORE,
        )

    async with write_scope() as wdb:
        user = await _recheck_user(wdb, user_row, ip)
        if new_hash is not None:
            # Transparent upgrade of an outdated hash.
            user.password_hash = new_hash
        user.last_login_at = datetime.now(UTC)
        # Opportunistic cleanup of expired/consumed oauth_attempts rows.
        await opportunistic_purge_oauth_attempts(wdb)
        # Resolve profile (use current default).
        actor = await ActorContextFactory(wdb).make(
            user_id=user.id,
            active_profile_id=user.default_profile_id,
            mode=cfg.auth_mode,
        )
    response = JSONResponse(
        content={"message": "Logged in"},
        headers=NO_STORE,
    )
    apply_session_cookie(
        response,
        cfg,
        SessionTicket(actor.user_id, actor.profile_id, user_row.session_version),
    )
    return response


async def _recheck_user(db: AsyncSession, checked: models.User, ip: str) -> models.User:
    """Re-read ``checked`` under the write lock; refuse if it changed since the check.

    ``checked`` is the row the password was verified against on the read
    session.  A password change, ``session_version`` bump (which TOTP enable
    and disable also make), disable or deletion committed in between gets 401.
    """
    user = await db.get(models.User, checked.id)
    if (
        user is None
        or user.password_hash != checked.password_hash
        or user.session_version != checked.session_version
        or user.disabled_at is not None
    ):
        raise _auth_failed("account_changed", ip)
    return user


@router.post("/login/totp", response_model=TotpLoginResponse)
async def login_totp(
    request: Request,
    body: TotpChallengeRequest,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Complete a TOTP second-factor challenge issued by POST /login or Google.

    The pending token comes from the body (password sign-in) or from the
    cookie Google's callback sets, and must be under 5 minutes old.  When it
    carries the phone app's challenge, the response holds ``app_redirect``
    with a sign-in code instead of setting a session cookie.  Accepts a
    6-digit TOTP code or a 10-char lowercase hex recovery code.  All failures return the same generic
    401 to prevent oracle attacks.
    """
    cfg = get_config()
    lockout = get_lockout_store()
    ip = get_client_ip(request)

    pending_token = body.pending_token or request.cookies.get(TOTP_PENDING_COOKIE, "")
    decoded = decode_totp_pending_token(cfg.session_secret, pending_token)
    if decoded is None:
        raise _auth_failed("bad_pending_token", ip)
    user_id, session_version, app_challenge = decoded

    # Reject already-consumed tokens — prevents replay within the 5-minute window.
    if is_token_consumed(pending_token):
        raise _auth_failed("reused_pending_token", ip)

    user = await db.get(models.User, user_id)
    if (
        user is None
        or user.disabled_at is not None
        or user.totp_secret is None
        or user.totp_enabled_at is None
    ):
        raise _auth_failed("unknown_account", ip)

    # A sign-out everywhere or password change since issue cancels the token.
    if session_version != user.session_version:
        raise _auth_failed("stale_pending_token", ip)

    if lockout.is_locked(user.canonical_email, ip):
        raise _auth_failed("locked", ip)

    code = body.code.strip()
    ok, matched_step = await verify_totp_or_recovery(db, user, code)

    if not ok:
        lockout.record_failure(user.canonical_email, ip)
        raise _auth_failed("bad_totp", ip)

    if matched_step is not None:
        user.totp_last_used_step = matched_step

    lockout.record_success(user.canonical_email, ip)
    consume_pending_token(pending_token)  # single-use: prevent replay within window
    user.last_login_at = datetime.now(UTC)

    factory = ActorContextFactory(db)
    actor = await factory.make(
        user_id=user.id,
        active_profile_id=user.default_profile_id,
        mode=cfg.auth_mode,
    )

    if app_challenge is not None:
        # A phone-app Google sign-in: no session cookie; the app exchanges
        # this code, with the verifier only it holds, for a device token.
        login_code = await device_tokens.issue_grant(
            db,
            kind="login_code",
            user_id=actor.user_id,
            profile_id=actor.profile_id,
            app_challenge=app_challenge,
            ttl=device_tokens.LOGIN_CODE_TTL,
        )
        response = JSONResponse(
            content={
                "message": "Logged in",
                "app_redirect": f"{APP_CALLBACK}?{urlencode({'code': login_code})}",
            },
            headers=NO_STORE,
        )
    else:
        response = JSONResponse(content={"message": "Logged in"}, headers=NO_STORE)
        apply_session_cookie(
            response,
            cfg,
            SessionTicket(actor.user_id, actor.profile_id, user.session_version),
        )
    response.delete_cookie(TOTP_PENDING_COOKIE, path=TOTP_PENDING_COOKIE_PATH)
    return response


@router.post("/logout", response_model=MessageResponse)
async def logout(
    request: Request,
    db: DbDep,
) -> JSONResponse:
    """Sign the account out everywhere and clear the session cookie.

    Bumping ``session_version`` ends every browser session, app device token
    and AI app connection on the account.  The shared demo account is exempt,
    so one visitor signing out doesn't sign out the others.
    """
    cfg = get_config()
    actor: ActorContext | None = getattr(request.state, "actor", None)
    if actor is not None and actor.device_token_id is not None:
        await device_tokens.revoke(db, actor.device_token_id)
    if cfg.is_multiuser and actor is not None and actor.role is not Role.DEMO:
        await db.execute(
            update(models.User)
            .where(models.User.id == actor.user_id)
            .values(session_version=models.User.session_version + 1)
        )
    response = JSONResponse(content={"message": "Logged out"}, headers=NO_STORE)
    if cfg.is_multiuser:
        clear_session_cookie(response, secure=cfg.secure_cookie)
    return response


@router.post("/demo-login", response_model=MessageResponse)
async def demo_login(
    request: Request,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Sign in as the demo account (read-only, no password required).

    Looks up the single active demo user and issues a session cookie.
    Returns 404 (generic) when no demo account is configured so callers
    cannot distinguish "demo user disabled" from "demo user absent".

    Only meaningful in multiuser mode — returns 404 in local mode (which has
    no session cookie and no per-role access control).
    """
    cfg = get_config()

    # Demo login is a multiuser concept; local mode has no session cookie.
    if not cfg.is_multiuser:
        raise HTTPException(status_code=404, detail="Demo not available")

    demo_user = (
        (
            await db.execute(
                select(models.User).where(
                    models.User.role == "demo",
                    models.User.disabled_at.is_(None),
                )
            )
        )
        .scalars()
        .first()
    )

    if demo_user is None:
        raise HTTPException(status_code=404, detail="Demo not available")

    factory = ActorContextFactory(db)
    actor = await factory.make(
        user_id=demo_user.id,
        active_profile_id=demo_user.default_profile_id,
        mode=cfg.auth_mode,
    )
    demo_user.last_login_at = datetime.now(UTC)

    response = JSONResponse(
        content={"message": "Logged in as demo"},
        headers=NO_STORE,
    )
    apply_session_cookie(
        response,
        cfg,
        SessionTicket(actor.user_id, actor.profile_id, demo_user.session_version),
    )
    return response


@router.get("/status", response_model=AuthStatusResponse)
async def auth_status(
    request: Request,
    db: DbDep,
) -> JSONResponse:
    """Return authentication state and profile list for the current session."""
    from snore.services.demo_service import DemoService  # noqa: PLC0415

    cfg = get_config()

    demo_available = False
    if cfg.is_multiuser:
        # Cache True permanently in process: a True result never reverts within a
        # process (a stale True after a DB-file swap only degrades to a harmless 404
        # on demo-login). We never cache False so a demo user created later by the
        # scrub-demo CLI is picked up without restart.
        if getattr(request.app.state, "demo_available", False):
            demo_available = True
        else:
            demo_available = await DemoService(db).demo_user_exists()
            if demo_available:
                request.app.state.demo_available = True

    actor: ActorContext | None = getattr(request.state, "actor", None)

    if actor is None:
        return JSONResponse(
            content=AuthStatusResponse(
                authenticated=False,
                auth_mode=cfg.auth_mode.value,
                demo_available=demo_available,
            ).model_dump(),
            headers=NO_STORE,
        )

    user = await db.get(models.User, actor.user_id)
    if user is None:
        return JSONResponse(
            content=AuthStatusResponse(
                authenticated=False,
                auth_mode=cfg.auth_mode.value,
                demo_available=demo_available,
            ).model_dump(),
            headers=NO_STORE,
        )

    profiles_rows = (
        (
            await db.execute(
                select(models.Profile)
                .where(
                    models.Profile.user_id == actor.user_id,
                    models.Profile.deleting_at.is_(None),
                )
                .order_by(models.Profile.id)
            )
        )
        .scalars()
        .all()
    )

    return JSONResponse(
        content=AuthStatusResponse(
            authenticated=True,
            auth_mode=cfg.auth_mode.value,
            user=UserInfo(
                id=user.id,
                email=user.canonical_email,
                display_name=user.display_name,
                role=user.role,
                totp_enabled=user.totp_enabled_at is not None,
            ),
            profiles=[ProfileInfo(id=p.id, name=p.name) for p in profiles_rows],
            active_profile_id=actor.profile_id,
            demo_available=demo_available,
            totp_enrollment_required=actor.enrollment_required,
        ).model_dump(),
        headers=NO_STORE,
    )


@router.post("/active-profile", response_model=MessageResponse)
async def set_active_profile(
    request: Request,
    body: ActiveProfileRequest,
    actor: RequireAuth,
    db: DbDep,
) -> JSONResponse:
    """Switch the active profile; re-validates ownership."""
    cfg = get_config()

    # Validate the requested profile belongs to this user and is not tombstoned.
    profile = (
        (
            await db.execute(
                select(models.Profile).where(
                    models.Profile.id == body.profile_id,
                    models.Profile.user_id == actor.user_id,
                    models.Profile.deleting_at.is_(None),
                )
            )
        )
        .scalars()
        .first()
    )
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found")

    user = await db.get(models.User, actor.user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required")

    response = JSONResponse(
        content={"message": "Active profile updated"},
        headers=NO_STORE,
    )
    await reissue_session(
        response,
        cfg,
        db,
        actor,
        profile_id=body.profile_id,
        session_version=user.session_version,
    )
    return response
