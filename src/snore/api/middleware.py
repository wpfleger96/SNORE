"""HTTP middleware: authentication, CSRF, rate limiting, and body ceilings.

``AuthMiddleware``
    Resolves ``request.state.actor`` on every request.  Local mode auto-
    provisions; multiuser mode validates the signed session cookie, or a
    device token sent as ``Authorization: Bearer`` when no cookie is present.

``AuthPathMiddleware``
    In multiuser mode, all unsafe-method (POST/PUT/PATCH/DELETE) requests must
    carry an ``Origin`` or ``Referer`` header whose parsed origin exactly
    matches ``AppConfig.public_origin`` or a pre-parsed ``dev_origins`` entry.
    Comparison is on canonical ``(scheme, host, effective_port)`` tuples —
    ``startswith`` matching is explicitly NOT used.  A ``"null"`` origin is
    always rejected.  When ``public_origin`` is ``None`` in multiuser mode the
    check fails closed (403) rather than open.  Requests authenticated by a
    valid device bearer token (and no session cookie) are exempt: browsers
    never send that header on their own.  So is the mobile code exchange when
    it carries no ``Origin`` (the native app), since its one-time code is the
    credential.

    Also:
    - Applies body ceilings from ``_BODY_LIMITS`` (16 KiB for ``/api/v1/auth/``,
      8 MiB for ``/api/v1/health/samples``) via a pre-read buffer in
      ``dispatch``.  The full body is consumed before ``call_next``; if the
      ceiling is exceeded, 413 is returned directly so ``Content-Length``
      presence, accuracy, or absence is irrelevant.
    - Adds ``Cache-Control: no-store`` to all ``/api/v1/auth/`` responses,
      covering 2xx, 4xx, and framework error responses.

``RateLimitMiddleware``
    Per-IP sliding-window rate limiter (30 req/60 s) on ``/api/v1/auth/``
    in multiuser mode, except the app's bearer-authenticated web-session
    refresh.  Uses the canonical trusted-client-IP helper.

``TotpEnforcementMiddleware``
    When ``SNORE_REQUIRE_TOTP`` is on and the resolved actor has
    ``enrollment_required=True``, all ``/api/`` requests are blocked with 403
    except the TOTP enrollment path prefix and a small set of exact auth paths
    (logout, status, me).  Non-API paths (SPA, static assets) always pass
    through so the frontend can render the enrollment UI without an auth gate.
    Runs after ``AuthMiddleware`` so ``request.state.actor`` is already set.
"""

from __future__ import annotations

import logging

from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

    from snore.api.config import AppConfig

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from snore.api.mcp_embed import is_mcp_path as _is_mcp_path
from snore.auth.actor import ActorContext

logger = logging.getLogger(__name__)

_AUTH_PATH_PREFIX = "/api/v1/auth"
# Called on every full page load; read-only, with no credential to guess.
_AUTH_STATUS_PATH = f"{_AUTH_PATH_PREFIX}/status"
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})

HEALTH_SAMPLES_PATH = "/api/v1/health/samples"

_AUTH_BODY_LIMIT = 16 * 1024  # conservative cap for every auth endpoint
# The largest batch the schema accepts: 2,000 samples with every string at its
# length limit in 4-byte UTF-8, plus 2,000 deleted UUIDs, is about 6.6 MiB.
# That assumes strings are sent as raw UTF-8, as Swift's JSONEncoder does;
# \uXXXX-escaped strings are larger and could exceed the cap.
_HEALTH_SAMPLES_BODY_LIMIT = 8 * 1024 * 1024

# Body ceilings by path prefix, enforced while the body streams in.
_BODY_LIMITS: tuple[tuple[str, int], ...] = (
    (_AUTH_PATH_PREFIX, _AUTH_BODY_LIMIT),
    (HEALTH_SAMPLES_PATH, _HEALTH_SAMPLES_BODY_LIMIT),
)


def _body_limit_for(path: str) -> int | None:
    return next(
        (limit for prefix, limit in _BODY_LIMITS if path.startswith(prefix)), None
    )


async def _buffer_body(request: Request, limit: int) -> Response | None:
    """Read the whole body before the handler, enforcing ``limit`` as it streams.

    Returns a terminal response (413 over the limit, 499 on disconnect) or
    ``None`` after installing a receive that replays the buffered body.  The
    ceiling therefore holds whether ``Content-Length`` is present, absent, false
    or replaced by chunked encoding, and nothing is parsed or written first.

    Three explicit terminal states:
      total > limit             → immediate 413 (no further receive calls)
      http.disconnect           → immediate 499 abort (never calls the handler)
      http.request more_body=F  → replay once, then delegate to original receive
    """
    from starlette.responses import JSONResponse  # noqa: PLC0415

    original_receive = request.receive  # save before any mutation
    body_chunks: list[bytes] = []
    total = 0

    while True:
        msg = await original_receive()
        if msg.get("type") != "http.request":
            # Disconnect (or an unknown ASGI message): the request is incomplete,
            # and side-effecting handlers (e.g. /invites/redeem) must not run.
            return Response(status_code=499, headers={"Cache-Control": "no-store"})
        chunk = msg.get("body", b"")
        total += len(chunk)
        if total > limit:
            # Do NOT drain; any further receive call can block indefinitely and
            # bypass the rate limiter.
            return JSONResponse(
                {"detail": f"Request body exceeds the {_format_size(limit)} limit"},
                status_code=413,
                headers={"Cache-Control": "no-store"},
            )
        body_chunks.append(chunk)
        if not msg.get("more_body", False):
            break

    # Replay the buffered body once, then delegate subsequent receives to the
    # original callable so any streaming downstream work functions.
    full_body = b"".join(body_chunks)
    replayed = False

    async def _replay_receive() -> MutableMapping[str, Any]:
        nonlocal replayed
        if not replayed:
            replayed = True
            return {"type": "http.request", "body": full_body, "more_body": False}
        return await original_receive()

    request._receive = _replay_receive  # noqa: SLF001
    return None


def _format_size(limit: int) -> str:
    return (
        f"{limit // (1024 * 1024)} MiB"
        if limit >= 1024 * 1024
        else f"{limit // 1024} KiB"
    )


# The app refreshes its web view's cookie here on every launch and foreground.
# Requests that authenticated with a valid bearer token skip the per-IP auth
# limiter, which would only throttle legitimate app use behind a shared IP.
_WEB_SESSION_PATH = "/api/v1/auth/device-tokens/web-session"
# Mobile Google sign-in code exchange: the native app sends no Origin, and the
# one-time code (bound to the app's PKCE verifier) is the credential.
_EXCHANGE_PATH = "/api/v1/auth/device-tokens/exchange"

# ---------------------------------------------------------------------------
# AuthMiddleware
# ---------------------------------------------------------------------------


class AuthMiddleware(BaseHTTPMiddleware):
    """Resolve and attach ``request.state.actor`` on every request.

    In multiuser mode, unauthenticated requests produce ``request.state.actor = None``.
    Route dependencies enforce auth requirements independently.

    Note: BaseHTTPMiddleware wraps each request in a new Task; for the embedded
    MCP server's long-lived SSE sessions this adds per-connection overhead.  The
    cost is accepted — fastmcp handles its own auth on /mcp paths and does not
    need request.state.actor, so MCP requests are short-circuited below.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        from snore.api.config import get_config  # noqa: PLC0415
        from snore.auth.actor import AuthMode  # noqa: PLC0415

        cfg = get_config()

        # MCP paths authenticate via bearer token through fastmcp — no cookie actor needed.
        if cfg.is_mcp_enabled and _is_mcp_path(request.url.path):
            return await call_next(request)

        if cfg.auth_mode is AuthMode.LOCAL:
            try:
                actor = await _resolve_local_actor()
            except Exception as exc:
                logger.warning("Local mode actor resolution failed: %s", exc)
                actor = None
            request.state.actor = actor
        else:
            request.state.actor = None
            actor = await _resolve_multiuser_actor(request)
            if actor is not None:
                request.state.actor = actor

        return await call_next(request)


async def _resolve_local_actor() -> ActorContext | None:
    from snore.auth.actor import AuthMode  # noqa: PLC0415
    from snore.auth.factory import ActorContextFactory  # noqa: PLC0415
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        factory = ActorContextFactory(db)
        return await factory.make_local(mode=AuthMode.LOCAL)


async def _resolve_multiuser_actor(request: Request) -> ActorContext | None:
    """Resolve the actor from the session cookie, or else a device bearer token.

    1. A cookie without ``d``: validated as an ordinary browser session.
    2. A cookie with ``d`` (the app's web view): validated as in 1, then device
       token ``d`` must also be live; the token's profile wins over the cookie's.
    3. No cookie, ``Authorization: Bearer``: the device token must be live.
    """
    import dataclasses  # noqa: PLC0415

    from snore.api.config import get_config  # noqa: PLC0415
    from snore.auth import device_tokens  # noqa: PLC0415
    from snore.auth.actor import AuthMode  # noqa: PLC0415
    from snore.auth.factory import ActorContextFactory  # noqa: PLC0415
    from snore.auth.session_cookie import (  # noqa: PLC0415
        decode_session,
        get_bearer_token,
        get_session_token,
    )
    from snore.auth.totp import enrollment_required  # noqa: PLC0415
    from snore.database import models  # noqa: PLC0415
    from snore.database.session import session_scope  # noqa: PLC0415

    cfg = get_config()
    cookie = get_session_token(request)
    bearer = "" if cookie else get_bearer_token(request)
    if not cookie and not bearer:
        return None

    try:
        async with session_scope() as db:
            device: models.DeviceToken | None = None
            if cookie:
                claims = decode_session(cfg.session_secret, cookie)
                if claims is None:
                    return None
                user_id = claims.user_id
                version = claims.session_version
                profile_id: int | None = claims.active_profile_id
                if claims.device_token_id is not None:
                    device = await db.get(models.DeviceToken, claims.device_token_id)
                    if device is None:
                        return None
            else:
                device = await device_tokens.find_by_raw_token(db, bearer)
                if device is None:
                    return None
                user_id = device.user_id
                version = device.session_version

            user = await db.get(models.User, user_id)
            if user is None or user.disabled_at is not None:
                return None
            if user.session_version != version:
                return None
            if device is not None:
                if not device_tokens.is_live(device, user):
                    return None
                profile_id = device.active_profile_id

            factory = ActorContextFactory(db)
            actor = await factory.make(
                user_id=user_id,
                active_profile_id=profile_id,
                mode=AuthMode.MULTIUSER,
            )
            if device is not None:
                actor = dataclasses.replace(
                    actor,
                    device_token_id=device.id,
                    sync_profile_id=device.sync_profile_id,
                    via_bearer=not cookie,
                )
            if enrollment_required(user, require_totp=cfg.require_totp):
                actor = dataclasses.replace(actor, enrollment_required=True)
    except Exception as exc:
        logger.warning("Multiuser actor resolution failed: %s", exc)
        return None
    return actor


def _is_bearer_actor(request: Request) -> bool:
    """True when ``AuthMiddleware`` authenticated this request by a valid bearer token.

    Only a token that resolved counts: an arbitrary ``Authorization`` header
    must not lift the CSRF check or the auth rate limit.  ``via_bearer`` is
    never set when a session cookie is present.  Relies on ``AuthMiddleware``
    running outside this module's middlewares (see the order in ``app.py``);
    otherwise no actor is set yet and every bearer request is treated as a
    cookie request.
    """
    actor: ActorContext | None = getattr(request.state, "actor", None)
    return actor is not None and actor.via_bearer


# ---------------------------------------------------------------------------
# AuthPathMiddleware
# ---------------------------------------------------------------------------


class AuthPathMiddleware(BaseHTTPMiddleware):
    """CSRF origin check + auth-path no-store + body ceilings.

    In multiuser mode, rejects any unsafe-method request whose parsed origin
    does not exactly match ``AppConfig.public_origin`` or a ``dev_origins``
    entry.  Fails closed when ``public_origin`` is ``None``.

    Body ceilings (``_BODY_LIMITS``): ``_buffer_body`` consumes the ASGI
    receive stream before ``call_next`` and returns 413 as soon as the path's
    limit is exceeded, before Starlette's body parser ever executes.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        from snore.api.config import get_config  # noqa: PLC0415
        from snore.auth.actor import AuthMode  # noqa: PLC0415

        cfg = get_config()

        # MCP paths are CSRF-immune and have no auth-body ceiling — fastmcp
        # handles them directly.  Bearer-token auth + OAuth flows are cross-origin
        # by design.  Short-circuit before the body-ceiling and CSRF checks.
        if cfg.is_mcp_enabled and _is_mcp_path(request.url.path):
            return await call_next(request)

        is_auth_path = request.url.path.startswith(_AUTH_PATH_PREFIX)

        body_limit = _body_limit_for(request.url.path)
        if body_limit is not None:
            rejection = await _buffer_body(request, body_limit)
            if rejection is not None:
                return rejection

        # Requests authenticated by a valid bearer token skip the origin check:
        # browsers never attach an Authorization header by themselves, so they
        # cannot be forged cross-site.  A cookie request is checked, except an
        # ``/exchange`` call with no ``Origin`` (the native app; a browser
        # always sends one on a cross-site POST): its one-time code is the
        # credential.
        # A cookieless bearer that didn't resolve (revoked, logged out, made
        # up) gets 401, so the app learns it is signed out.
        if (
            cfg.auth_mode is AuthMode.MULTIUSER
            and request.method in _UNSAFE_METHODS
            and not _is_bearer_actor(request)
            and not (
                request.url.path == _EXCHANGE_PATH and "origin" not in request.headers
            )
        ):
            from starlette.responses import JSONResponse  # noqa: PLC0415

            from snore.auth.session_cookie import (  # noqa: PLC0415
                get_bearer_token,
                get_session_token,
            )

            if get_bearer_token(request) and not get_session_token(request):
                return JSONResponse(
                    {"detail": "Authentication required"},
                    status_code=401,
                    headers={"Cache-Control": "no-store"},
                )
            error = self._check_origin(request, cfg)
            if error is not None:
                return JSONResponse(
                    {"detail": error},
                    status_code=403,
                    headers={"Cache-Control": "no-store"},
                )

        inner_response: Response = await call_next(request)

        if is_auth_path:
            inner_response.headers["Cache-Control"] = "no-store"

        return inner_response

    @staticmethod
    def _check_origin(request: Request, cfg: AppConfig) -> str | None:
        """Return an error string if the origin fails the check, or None if OK."""
        from snore.api.config import parse_origin  # noqa: PLC0415

        public_origin = cfg.public_origin

        if public_origin is None:
            # multiuser with no public origin: fail closed.
            logger.warning(
                "CSRF check: public_origin is None in multiuser mode — failing closed"
            )
            return "Origin not allowed"

        raw = (request.headers.get("origin") or "").strip()

        if raw.lower() == "null":
            logger.warning("CSRF check: rejected null origin")
            return "Origin not allowed"

        if not raw:
            raw = (request.headers.get("referer") or "").strip()

        if not raw:
            logger.warning("CSRF check: no Origin or Referer present")
            return "Origin not allowed"

        incoming = parse_origin(raw)
        if incoming is None:
            logger.warning("CSRF check: could not parse origin %r", raw)
            return "Origin not allowed"

        if incoming == public_origin:
            return None

        if incoming in cfg.dev_origins:
            return None

        logger.warning("CSRF check: %r (%s) not in allowed origins", raw, incoming)
        return "Origin not allowed"


# ---------------------------------------------------------------------------
# RateLimitMiddleware
# ---------------------------------------------------------------------------


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-IP sliding-window rate limiter for public auth endpoints.

    Applies to all requests under ``/api/v1/auth/`` in multiuser mode, except
    ``/auth/status``.
    Uses the canonical ``get_client_ip()`` helper so the IP key matches
    what the credential lockout store keys on.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        from snore.api.config import get_config  # noqa: PLC0415
        from snore.auth.actor import AuthMode  # noqa: PLC0415
        from snore.auth.lockout import get_rate_limit_store  # noqa: PLC0415

        cfg = get_config()

        # MCP paths are not rate-limited via this middleware — fastmcp manages them.
        if cfg.is_mcp_enabled and _is_mcp_path(request.url.path):
            return await call_next(request)

        if (
            cfg.auth_mode is AuthMode.MULTIUSER
            and request.url.path.startswith(_AUTH_PATH_PREFIX)
            and request.url.path != _AUTH_STATUS_PATH
            and not (
                request.url.path == _WEB_SESSION_PATH and _is_bearer_actor(request)
            )
        ):
            from snore.api.client_ip import get_client_ip  # noqa: PLC0415

            ip = get_client_ip(request)
            store = get_rate_limit_store()
            if not store.check_and_record(ip):
                from starlette.responses import JSONResponse  # noqa: PLC0415

                return JSONResponse(
                    {"detail": "Too many requests"},
                    status_code=429,
                    headers={"Retry-After": "60", "Cache-Control": "no-store"},
                )

        return await call_next(request)


# ---------------------------------------------------------------------------
# TotpEnforcementMiddleware
# ---------------------------------------------------------------------------

_TOTP_ENROLLMENT_PATH_PREFIX = "/api/v1/auth/me/totp"
_TOTP_ENFORCEMENT_EXEMPT_PATHS = frozenset(
    {
        "/api/v1/auth/logout",
        "/api/v1/auth/status",
        "/api/v1/auth/me",
    }
)


class TotpEnforcementMiddleware(BaseHTTPMiddleware):
    """Gate API access for users who must complete TOTP enrollment.

    When ``SNORE_REQUIRE_TOTP`` is on and the resolved actor has
    ``enrollment_required=True``, all ``/api/`` requests are blocked with 403
    except:
    - any path starting with ``/api/v1/auth/me/totp`` (enrollment flow)
    - exact paths ``/api/v1/auth/logout``, ``/api/v1/auth/status``,
      ``/api/v1/auth/me``

    Paths outside ``/api/`` (SPA, static assets, index.html) always pass
    through untouched so the frontend can load the enrollment UI.

    Depends on ``request.state.actor`` populated by ``AuthMiddleware``, which
    must be outer (run first) in the Starlette middleware stack.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        actor = getattr(request.state, "actor", None)

        if actor is None or not actor.enrollment_required:
            return await call_next(request)

        path = request.url.path

        # Non-API paths pass through — SPA must load so the enrollment UI renders.
        if not path.startswith("/api/"):
            return await call_next(request)

        # TOTP enrollment routes are always permitted.
        if path == _TOTP_ENROLLMENT_PATH_PREFIX or path.startswith(
            _TOTP_ENROLLMENT_PATH_PREFIX + "/"
        ):
            return await call_next(request)

        # A small set of auth utility paths must remain reachable during enrollment.
        if path in _TOTP_ENFORCEMENT_EXEMPT_PATHS:
            return await call_next(request)

        from starlette.responses import JSONResponse  # noqa: PLC0415

        return JSONResponse(
            {"detail": "TOTP enrollment required", "totp_enrollment_required": True},
            status_code=403,
            headers={"Cache-Control": "no-store"},
        )


_SECURITY_HEADERS = (
    (b"content-security-policy", b"frame-ancestors 'none'"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
)


class SecurityHeadersMiddleware:
    """Forbid framing and limit referrers on every HTTP response.

    Pure ASGI, so streamed responses (downloads, SSE) pass through unbuffered.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: MutableMapping[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                present = {name.lower() for name, _ in headers}
                headers.extend(h for h in _SECURITY_HEADERS if h[0] not in present)
            await send(message)

        await self.app(scope, receive, send_with_headers)
