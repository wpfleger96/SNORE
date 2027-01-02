"""Google OAuth routes: login, connect, and invite-signup initiation, single callback.

Routes
------
GET  /api/v1/auth/google/login
GET  /api/v1/auth/google/connect   (session or mobile ticket; links Google to that user)
POST /api/v1/auth/invites/google   (invite token in request body)
GET  /api/v1/auth/google/callback  (single callback for all flow kinds)

Both flows authorize with the same redirect URI; the ``oauth_attempts`` row
created at initiation carries ``kind`` ("login" | "signup"), and the callback
dispatches on it after validating the attempt.  Account resolution itself
lives in ``_google_resolution``.

Security controls
-----------------
- All flow state (state, nonce, PKCE verifier) is server-side in the
  ``oauth_attempts`` table; the browser carries only the opaque
  ``snore_pre_auth`` binding cookie.
- The callback uses two transaction windows so no DB connection is held during
  Google network I/O; window 2 consumes the attempt via a conditional UPDATE
  (replay protection) and rolls back on any failure via ``TxFailure``.
- A browser login failure returns the identical generic 400 — no state oracle.
  A browser connect failure redirects to ``/account`` with an inline error,
  except an expired or used attempt, which also gets the generic 400.

Mobile app (``client=mobile``)
------------------------------
The app runs these flows in the system sign-in sheet, which keeps its own
cookies, so browser binding works unchanged.  Instead of a session cookie the
callback redirects to ``io.pfleger.snore://auth/callback``: a login yields a one-time
``code`` bound to the app's PKCE ``app_challenge`` (exchanged at
``POST /auth/device-tokens/exchange``); a connect yields only its outcome.

Failures redirect with ``error`` (login) or ``connect_error`` (connect) set
to one ``FailureReason``: ``cancelled`` (the user declined at Google),
``expired`` (the attempt expired or was used before the callback), ``invalid_ticket``
(connect only: the ticket was bad, used, or its device is no longer live), or
``failed`` (anything else).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from sqlalchemy import update as sa_update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.client_ip import get_client_ip
from snore.api.config import AppConfig, get_config
from snore.api.constants import NO_STORE
from snore.api.deps import ImmediateDbDep, get_actor, get_raw_session
from snore.api.guards import require_writable
from snore.api.routers.auth._common import (
    APP_CALLBACK,
    TOKEN_MAX_LEN,
    TOTP_PENDING_COOKIE,
    TOTP_PENDING_COOKIE_PATH,
    issue_session_redirect,
    opportunistic_purge_oauth_attempts,
)
from snore.api.routers.auth._google_resolution import (
    TxFailure,
    resolve_connect,
    resolve_login,
    resolve_signup,
)
from snore.auth import device_tokens
from snore.auth.actor import Role
from snore.auth.emails import normalize_email
from snore.auth.google_oauth import OAuthError, fetch_google_id_token_claims
from snore.auth.invite import invite_valid_clauses
from snore.auth.invite_tokens import hash_invite_token
from snore.auth.lockout import get_invite_lockout_store
from snore.auth.totp import TOTP_PENDING_MAX_AGE, encode_totp_pending_token
from snore.database import models

logger = logging.getLogger(__name__)

router = APIRouter()

# Cookie that binds an OAuth flow to the initiating browser session.
_PRE_AUTH_COOKIE = "snore_pre_auth"
# Google's OAuth 2.0 authorization endpoint.
_GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
# The single OAuth redirect URI path, shared by login and signup flows.
# ``{SNORE_PUBLIC_BASE_URL}{_CALLBACK_PATH}`` must be registered as an
# authorized redirect URI in the Google Cloud Console.
_CALLBACK_PATH = "/api/v1/auth/google/callback"

_FlowKind = Literal["login", "signup"]
FailureReason = Literal["cancelled", "failed", "expired", "invalid_ticket"]

_MOBILE = "mobile"
# base64url SHA-256 without padding is exactly 43 characters.
_APP_CHALLENGE_PATTERN = r"^[A-Za-z0-9_-]{43}$"


class GoogleInviteInitRequest(BaseModel):
    token: Annotated[str, StringConstraints(max_length=TOKEN_MAX_LEN)]


def _pkce_pair() -> tuple[str, str]:
    """Return ``(verifier, S256_challenge)`` for PKCE (RFC 7636 §4.2)."""
    verifier = secrets.token_urlsafe(32)
    return verifier, device_tokens.s256_challenge(verifier)


def _oauth_failure_response() -> JSONResponse:
    """Generic 400 returned on any OAuth flow failure.  Never reveals reason."""
    return JSONResponse(
        content={"detail": "Authentication failed"},
        status_code=400,
        headers=NO_STORE,
    )


def _connect_failure_redirect() -> RedirectResponse:
    """Connect flows fail back to /account so the SPA can show the error inline."""
    return RedirectResponse(url="/account?google_connect_error=1", status_code=302)


def _app_redirect(**params: str) -> RedirectResponse:
    return RedirectResponse(url=f"{APP_CALLBACK}?{urlencode(params)}", status_code=302)


def _totp_step_redirect(
    cfg: AppConfig, user: models.User, app_challenge: str | None
) -> RedirectResponse:
    """Send a Google sign-in on to SNORE's TOTP step before any session exists.

    The pending token rides in an HttpOnly cookie scoped to the TOTP endpoint;
    the phone app's challenge travels inside it so the sign-in code is issued
    only after a correct second factor.
    """
    response = RedirectResponse(url="/?totp=google", status_code=302)
    response.set_cookie(
        TOTP_PENDING_COOKIE,
        encode_totp_pending_token(
            cfg.session_secret, user.id, user.session_version, app_challenge
        ),
        max_age=TOTP_PENDING_MAX_AGE,
        path=TOTP_PENDING_COOKIE_PATH,
        httponly=True,
        secure=cfg.secure_cookie,
        samesite="lax",
    )
    return response


def _flow_failure(
    client: str | None, *, connect: bool, reason: FailureReason = "failed"
) -> Response:
    """The failure response for a flow, or a connect ticket, from a known client.

    The app gets ``reason`` in its callback; a browser gets the generic 400,
    or for a connect the inline-error redirect.
    """
    if client == _MOBILE:
        return _app_redirect(**{"connect_error" if connect else "error": reason})
    if connect:
        return _connect_failure_redirect()
    return _oauth_failure_response()


def _google_gate(cfg: AppConfig) -> JSONResponse | None:
    """503 unless Google flows are available: multiuser mode + credentials.

    Local mode has no session cookies or per-user accounts, so a Google login
    would be meaningless; the message stays identical to the unconfigured case
    to avoid a configuration oracle.
    """
    if cfg.is_multiuser and cfg.is_google_configured:
        return None
    return JSONResponse(
        content={"detail": "Google login not configured"},
        status_code=503,
        headers=NO_STORE,
    )


def _callback_redirect_uri(cfg: AppConfig) -> str:
    """The exact redirect URI sent at authorization time and token exchange."""
    return cfg.public_base_url.rstrip("/") + _CALLBACK_PATH


@dataclass(frozen=True)
class _GoogleFlowStart:
    auth_url: str
    pre_auth_value: str
    new_cookie: bool  # False ⇒ an existing snore_pre_auth cookie was reused


async def _begin_google_flow(
    db: AsyncSession,
    cfg: AppConfig,
    request: Request,
    *,
    kind: _FlowKind,
    invite_id: int | None = None,
    expected_canonical_email: str | None = None,
    login_hint: str | None = None,
    connect_user_id: int | None = None,
    client: str | None = None,
    app_challenge: str | None = None,
) -> _GoogleFlowStart:
    """Create an ``oauth_attempts`` row and build the Google authorization URL.

    Owns everything the two initiation routes share: state/nonce generation,
    PKCE S256, browser binding, and opportunistic purge.  An existing pre-auth
    cookie is reused without rotation so concurrent tabs share one hash and
    parallel flows both stay valid; the caller passes the returned flow to
    ``_set_pre_auth_cookie`` unconditionally, which only writes when a new
    value was minted.
    """
    state = secrets.token_hex(32)
    nonce = secrets.token_hex(16)
    verifier, challenge = _pkce_pair()
    now = datetime.now(UTC)

    params = {
        "client_id": cfg.google_client_id,
        "redirect_uri": _callback_redirect_uri(cfg),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if login_hint is not None:
        params["login_hint"] = login_hint

    existing = request.cookies.get(_PRE_AUTH_COOKIE)
    pre_auth_value = existing if existing else secrets.token_hex(32)

    db.add(
        models.OauthAttempt(
            state=state,
            kind=kind,
            invite_id=invite_id,
            expected_canonical_email=expected_canonical_email,
            nonce=nonce,
            pkce_verifier=verifier,
            browser_session_hash=hashlib.sha256(pre_auth_value.encode()).hexdigest(),
            expires_at=now + timedelta(seconds=cfg.oauth_attempt_ttl_seconds),
            connect_user_id=connect_user_id,
            client=client,
            app_challenge=app_challenge,
        )
    )
    await db.flush()
    await opportunistic_purge_oauth_attempts(db)

    return _GoogleFlowStart(
        auth_url=_GOOGLE_AUTH_URL + "?" + urlencode(params),
        pre_auth_value=pre_auth_value,
        new_cookie=existing is None,
    )


def _set_pre_auth_cookie(
    response: Response, cfg: AppConfig, flow: _GoogleFlowStart
) -> None:
    """Set the browser-binding cookie for a freshly minted flow value.

    No-op when the flow reused an existing cookie — reuse without rotation is
    what keeps concurrent tabs' flows valid, and keeping the check here means
    call sites cannot forget it.
    """
    if not flow.new_cookie:
        return
    response.set_cookie(
        _PRE_AUTH_COOKIE,
        flow.pre_auth_value,
        max_age=cfg.pre_auth_cookie_ttl_seconds,
        path="/",
        secure=cfg.secure_cookie,
        httponly=True,
        samesite="lax",
    )


async def _require_google() -> None:
    """Dependency form of ``_google_gate``, for a route that must check before its session opens."""
    if _google_gate(get_config()) is not None:
        raise HTTPException(
            status_code=503, detail="Google login not configured", headers=NO_STORE
        )


@router.get("/google/login", dependencies=[Depends(_require_google)])
async def google_login(
    request: Request,
    db: ImmediateDbDep,
    client: Literal["mobile"] | None = Query(default=None),
    app_challenge: str | None = Query(default=None, pattern=_APP_CHALLENGE_PATTERN),
) -> Response:
    """Initiate a Google OAuth login flow (login-only; never provisions accounts).

    Issues a ``snore_pre_auth`` browser-binding cookie when absent and inserts
    an ``oauth_attempts`` row, then redirects the browser to Google.  A mobile
    flow (``client=mobile``) must carry the app's S256 ``app_challenge``.
    The feature check runs as a dependency first, so a 503 never takes the
    lock.
    """
    cfg = get_config()
    if (client == _MOBILE) != (app_challenge is not None):
        return _oauth_failure_response()

    flow = await _begin_google_flow(
        db, cfg, request, kind="login", client=client, app_challenge=app_challenge
    )
    response: RedirectResponse = RedirectResponse(url=flow.auth_url, status_code=302)
    _set_pre_auth_cookie(response, cfg, flow)
    return response


@router.get("/google/connect")
async def google_connect(
    request: Request,
    db: ImmediateDbDep,
    ticket: str | None = Query(default=None, max_length=TOKEN_MAX_LEN),
) -> Response:
    """Link a Google identity to the authenticated user's account.

    Initiates an OAuth flow that, on callback, links the Google account to
    the session user.  The Google account's email must match the user's
    ``canonical_email`` (verified at callback time).

    The mobile app's sign-in sheet has no SNORE session, so it authenticates
    with a single-use ``ticket`` from ``POST /auth/device-tokens/connect-ticket``
    instead; the ticket's user is authoritative even if the sheet also holds a
    session cookie for someone else.  The device must still be live and
    writable, and the outcome redirects to the app.

    Demo role is blocked (403, or a ticket rejection).  This is the only way
    to link Google to an existing account, admins included.

    Why GET is CSRF-safe: a forged GET can only *start* a flow bound to the
    victim's ``user_id``; completing it requires Google claims whose verified
    email equals the victim's ``canonical_email``, which an attacker's Google
    account cannot produce.  The ``snore_pre_auth`` cookie additionally binds
    the flow to the initiating browser, matching the existing pattern used by
    ``GET /google/login``.
    """
    cfg = get_config()
    # A browser request authenticates before the feature gate, so a signed-out
    # caller gets 401 rather than 503.
    actor = None if ticket is not None else require_writable(await get_actor(request))
    if (gate := _google_gate(cfg)) is not None:
        return gate

    client: str | None = None
    if actor is None:
        client = _MOBILE
        user = await _redeem_connect_ticket(db, ticket or "")
        if user is None:
            return _flow_failure(client, connect=True, reason="invalid_ticket")
    else:
        user = await db.get(models.User, actor.user_id)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required")

    flow = await _begin_google_flow(
        db,
        cfg,
        request,
        kind="login",
        connect_user_id=user.id,
        login_hint=user.canonical_email,
        client=client,
    )
    response: RedirectResponse = RedirectResponse(url=flow.auth_url, status_code=302)
    _set_pre_auth_cookie(response, cfg, flow)
    return response


async def _redeem_connect_ticket(db: AsyncSession, ticket: str) -> models.User | None:
    """Consume a connect ticket; return its user if the device is still live and writable."""
    grant = await device_tokens.consume_grant(db, kind="connect_ticket", raw=ticket)
    if grant is None or grant.device_token_id is None:
        return None
    user = await db.get(models.User, grant.user_id)
    device = await db.get(models.DeviceToken, grant.device_token_id)
    if user is None or device is None or not device_tokens.is_live(device, user):
        return None
    if user.role == Role.DEMO:
        return None
    return user


async def _find_attempt(
    db: AsyncSession, state: str
) -> tuple[models.OauthAttempt | None, bool]:
    """Look up the attempt by ``state`` alone; return it and whether it is still live.

    Deliberately no ``kind`` filter: ``state`` is UNIQUE, and ``kind`` is
    server-written at initiation.  A spent or expired attempt is still
    returned so its flow can fail the right way (for the app: ``expired``).
    """
    attempt = (
        await db.execute(
            select(models.OauthAttempt).where(models.OauthAttempt.state == state)
        )
    ).scalar_one_or_none()
    live = (
        attempt is not None
        and attempt.consumed_at is None
        and attempt.expires_at > datetime.now(UTC)
    )
    return attempt, live


def _attempt_failure(
    attempt: models.OauthAttempt | None,
    *,
    live: bool,
    reason: FailureReason = "failed",
) -> Response:
    """The failure response for a callback, given what ``_find_attempt`` found.

    A spent or expired attempt tells the app ``expired`` so its sheet closes;
    a browser still gets the generic 400, as for an unknown ``state``.
    """
    if attempt is None or (not live and attempt.client != _MOBILE):
        return _oauth_failure_response()
    return _flow_failure(
        attempt.client,
        connect=attempt.connect_user_id is not None,
        reason=reason if live else "expired",
    )


@router.get("/google/callback")
async def google_callback(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_raw_session)],
    state: str | None = Query(default=None),
    code: str | None = Query(default=None),
    error: str | None = Query(default=None),
) -> Response:
    """Handle the Google OAuth callback for both login and signup flows.

    Looks up the attempt by ``state`` alone (the column is UNIQUE) and
    dispatches account resolution on the attempt's ``kind``.

    Uses two transaction windows so no DB connection is held during Google I/O:
    Window 1 reads and validates the attempt (and, for signups, the invite);
    Window 2 consumes the attempt and resolves the account.
    """
    cfg = get_config()
    if (gate := _google_gate(cfg)) is not None:
        return gate

    if error or not state or not code:
        # When the user cancels on Google's consent screen, Google redirects
        # back with ``error=access_denied`` and the original ``state`` but no
        # ``code``.  ``state`` is a 64-hex secret known only to the browser
        # that initiated the flow, so looking it up here leaks nothing the
        # caller doesn't already possess.  A connect flow deserves a redirect
        # rather than a raw JSON 400 so the SPA can show an inline message.
        if state:
            async with db.begin():
                attempt, live = await _find_attempt(db, state)
            # Only the user declining is a cancel; any other Google error is
            # a real failure the app must show.
            reason: FailureReason = (
                "cancelled" if error == "access_denied" else "failed"
            )
            return _attempt_failure(attempt, live=live, reason=reason)
        return _oauth_failure_response()

    # Window 1: short read — identify and validate attempt.
    async with db.begin():
        attempt, live = await _find_attempt(db, state)
        if attempt is None or not live:
            logger.warning("Google callback: no valid attempt for state")
            return _attempt_failure(attempt, live=False)

        # Capture what we need before the transaction closes.
        kind = attempt.kind
        attempt_state = attempt.state
        attempt_pkce_verifier = attempt.pkce_verifier or ""
        attempt_nonce = attempt.nonce or ""
        attempt_browser_hash = attempt.browser_session_hash or ""
        attempt_expected_email = attempt.expected_canonical_email or ""
        attempt_connect_user_id: int | None = attempt.connect_user_id
        attempt_client = attempt.client
        attempt_app_challenge = attempt.app_challenge
        is_connect = attempt_connect_user_id is not None

        # For signups: the attempt must reference a still-valid invite; read
        # it here to capture (invite_id, role) for window-2 resolution.
        signup_ctx: tuple[int, str] | None = None
        if kind == "signup":
            if attempt.invite_id is None:
                logger.warning("Google callback: signup attempt missing invite_id")
                return _oauth_failure_response()
            invite_row = (
                (
                    await db.execute(
                        select(models.Invite).where(
                            models.Invite.id == attempt.invite_id,
                            *invite_valid_clauses(datetime.now(UTC)),
                        )
                    )
                )
                .scalars()
                .first()
            )
            if invite_row is None:
                logger.warning("Google callback: invite not valid for signup attempt")
                return _oauth_failure_response()
            signup_ctx = (attempt.invite_id, invite_row.role)
    # Transaction committed and released here.

    # Local ops (no DB): validate browser binding (constant-time comparison).
    pre_auth_value = request.cookies.get(_PRE_AUTH_COOKIE, "")
    cookie_hash = hashlib.sha256(pre_auth_value.encode()).hexdigest()
    if not hmac.compare_digest(cookie_hash, attempt_browser_hash):
        logger.warning("Google callback: browser binding cookie mismatch")
        return _flow_failure(attempt_client, connect=is_connect)

    # Network I/O (no transaction held): exchange authorization code.
    try:
        claims = await fetch_google_id_token_claims(
            code=code,
            code_verifier=attempt_pkce_verifier,
            redirect_uri=_callback_redirect_uri(cfg),
            client_id=cfg.google_client_id,
            client_secret=cfg.google_client_secret,
            expected_nonce=attempt_nonce,
        )
    except OAuthError as e:
        logger.warning("OAuth error in google_callback: %s", e)
        return _flow_failure(attempt_client, connect=is_connect)

    # Local: a signup must be completed by the invited Google account.
    if kind == "signup":
        google_email_canonical = normalize_email(str(claims.get("email", "")))
        if google_email_canonical != attempt_expected_email:
            logger.warning("Google callback: signup email does not match expected")
            return _oauth_failure_response()

    # Window 2: fresh transaction — consume + resolve.
    # Failures raise TxFailure inside the context so SQLAlchemy rolls back
    # rather than committing partial state on a normal return.
    try:
        async with db.begin():
            now = datetime.now(UTC)
            # Conditional consume — guards against replay and post-I/O expiry.
            consume_result = await db.execute(
                sa_update(models.OauthAttempt)
                .where(
                    models.OauthAttempt.state == attempt_state,
                    models.OauthAttempt.consumed_at.is_(None),
                    models.OauthAttempt.expires_at > now,
                )
                .values(consumed_at=now)
            )
            if int(consume_result.rowcount) == 0:  # type: ignore[attr-defined]
                logger.warning(
                    "Google callback: attempt consume failed (replay or expired)"
                )
                raise TxFailure()

            if attempt_connect_user_id is not None:
                await resolve_connect(db, cfg, claims, user_id=attempt_connect_user_id)
                if attempt_client == _MOBILE:
                    return _app_redirect(connected="1")
                return RedirectResponse(
                    url="/account?google_connected=1", status_code=302
                )
            elif kind == "signup":
                if signup_ctx is None:  # window-1 invariant; guard, don't assert
                    logger.warning("Google callback: signup_ctx invariant violated")
                    raise TxFailure()
                invite_id, invite_role = signup_ctx
                ticket = await resolve_signup(
                    db,
                    cfg,
                    claims,
                    invite_id=invite_id,
                    invite_role=invite_role,
                    now=now,
                )
            else:
                ticket = await resolve_login(db, cfg, claims)
            user = await db.get(models.User, ticket.user_id)
            if user is not None and user.totp_enabled_at is not None:
                return _totp_step_redirect(cfg, user, attempt_app_challenge)
            if attempt_client == _MOBILE:
                # No session cookie: the app exchanges this code, with the
                # verifier only it holds, for a device token.
                login_code = await device_tokens.issue_grant(
                    db,
                    kind="login_code",
                    user_id=ticket.user_id,
                    profile_id=ticket.profile_id,
                    app_challenge=attempt_app_challenge,
                    ttl=device_tokens.LOGIN_CODE_TTL,
                )
                return _app_redirect(code=login_code)
            return issue_session_redirect(cfg, ticket)
    except TxFailure:
        return _flow_failure(attempt_client, connect=is_connect)
    except IntegrityError:
        # Two concurrent flows racing to link the same (provider, subject)
        # identity: the loser's commit violates the unique constraint.  Keep
        # the uniform generic failure instead of surfacing a 500.
        logger.warning("Google callback lost an identity-link race")
        return _flow_failure(attempt_client, connect=is_connect)


@router.post("/invites/google")
async def google_invite_initiate(
    request: Request,
    body: GoogleInviteInitRequest,
    db: ImmediateDbDep,
) -> JSONResponse:
    """Initiate a Google OAuth signup flow for an invite token.

    Token is in the request body — never in the URL — so it never appears
    in Uvicorn access logs.  Returns JSON with an ``authorization_url`` that
    the client should redirect to.

    Rate-limited per (token_hash, client IP) to slow down token probing.
    """
    cfg = get_config()
    if (gate := _google_gate(cfg)) is not None:
        return gate

    token = body.token.strip()
    if not token:
        return JSONResponse(
            content={"detail": "Invalid invite"},
            status_code=400,
            headers=NO_STORE,
        )

    ip = get_client_ip(request)
    lockout = get_invite_lockout_store()
    token_hash = hash_invite_token(token)

    if lockout.is_locked(token_hash, ip):
        raise HTTPException(status_code=429, detail="Too many requests")

    now = datetime.now(UTC)
    invite = (
        (
            await db.execute(
                select(models.Invite).where(
                    models.Invite.token_hash == token_hash,
                    *invite_valid_clauses(now),
                )
            )
        )
        .scalars()
        .first()
    )

    if invite is None:
        lockout.record_failure(token_hash, ip)
        return JSONResponse(
            content={"detail": "Invalid invite"},
            status_code=400,
            headers=NO_STORE,
        )

    flow = await _begin_google_flow(
        db,
        cfg,
        request,
        kind="signup",
        invite_id=invite.id,
        expected_canonical_email=normalize_email(invite.email),
        login_hint=invite.email,
    )
    response = JSONResponse(
        content={"authorization_url": flow.auth_url},
        headers=NO_STORE,
    )
    _set_pre_auth_cookie(response, cfg, flow)
    return response
