"""MCP OAuth authentication: token → ActorContext resolution.

This module is the single point where a validated FastMCP AccessToken is
mapped to a SNORE ActorContext.  It sits between fastmcp's auth middleware
(which validates bearer tokens and populates the request scope) and tool
code (which calls current_actor() to retrieve the resolved context).

Public API consumed by server.py:
- make_auth_provider  — construct the GoogleProvider for HTTP transport
- actor_scope         — _ScopeProvider seam: resolves actor per request
- current_actor       — retrieve actor bound by actor_scope()
- resolve_actor       — async token→ActorContext mapping (also tested directly)
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

import httpx2

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_access_token
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from snore.auth.actor import ActorContext, AuthMode
from snore.auth.factory import ActorContextFactory
from snore.database import models
from snore.database.session import session_scope

if TYPE_CHECKING:
    from fastmcp.server.auth.auth import AccessToken, AuthProvider
    from mcp.server.auth.provider import AccessToken as McpAccessToken

GOOGLE_PROVIDER = "google"  # auth_identities.provider column value for Google OAuth

# Per-request ContextVar holding the resolved actor; None when no request is active.
_current_actor: ContextVar[ActorContext | None] = ContextVar(
    "_current_actor", default=None
)


def make_auth_provider(
    *,
    base_url: str,
    google_client_id: str,
    google_client_secret: str,
    allowed_client_redirect_uris: Sequence[str],
    http_client: httpx2.AsyncClient | None = None,
) -> AuthProvider:
    """Construct a GoogleProvider for HTTP transport.

    Args:
        base_url:            Public server URL (SNORE_PUBLIC_BASE_URL).  Must be
                             HTTPS for non-loopback hosts; plain HTTP is allowed
                             for loopback addresses (127.x.x.x, ::1, localhost).
        google_client_id:    OAuth client ID (GOOGLE_CLIENT_ID).
        google_client_secret: OAuth client secret (GOOGLE_CLIENT_SECRET).
        allowed_client_redirect_uris: Redirect URI patterns AI apps may
                             register; any other registration is refused.
        http_client:         httpx2.AsyncClient for connection pooling to Google
                             endpoints.  When None (default), a long-lived client
                             with a 10s timeout (fastmcp's own default, which it
                             does not apply to an injected client) is created
                             inside this function and passed to
                             GoogleProvider.  The client is intentionally
                             process-lifetime: the MCP server process owns it and
                             connections close with the process.  Pass an explicit
                             client in tests to control the transport.

    Returns:
        Configured GoogleProvider instance.

    Raises:
        ValueError: If any argument is empty, blank, or if base_url violates
                    the loopback-HTTP / HTTPS-required policy.

    Performance note:
        fastmcp performs both a tokeninfo and a userinfo call to Google on every
        authenticated request (``OAuthProxy.load_access_token`` delegates to
        ``GoogleTokenVerifier.verify_token``; the userinfo result is not used by
        SNORE).  There is no token_verifier construction seam in fastmcp to skip
        the userinfo call without patching internals.  Google tokeninfo outages
        or rate-limits will therefore affect all authenticated requests.
        Connection pooling via the shared ``http_client`` reuses TLS connections
        to Google's endpoints across requests.

    Authorization accepts only redirect URIs matching
    *allowed_client_redirect_uris* (see ``redirect_uri_matches``); fastmcp
    also applies them as its own, looser, patterns.
    """
    from fastmcp.server.auth.providers.google import GoogleProvider  # noqa: PLC0415
    from mcp.server.auth.provider import (  # noqa: PLC0415
        AuthorizationCode,
        AuthorizationParams,
        AuthorizeError,
        TokenError,
    )
    from mcp.shared.auth import OAuthClientInformationFull, OAuthToken  # noqa: PLC0415

    from snore.api.config import (  # noqa: PLC0415
        ConfigError,
        validate_origin_url,
    )

    _require_nonempty(base_url, "base_url", "SNORE_PUBLIC_BASE_URL")
    _require_nonempty(google_client_id, "google_client_id", "GOOGLE_CLIENT_ID")
    _require_nonempty(
        google_client_secret, "google_client_secret", "GOOGLE_CLIENT_SECRET"
    )

    try:
        validate_origin_url(base_url, require_http_loopback=True)
    except ConfigError as exc:
        raise ValueError(
            f"SNORE_PUBLIC_BASE_URL must be a valid HTTPS (or loopback HTTP) URL: {exc}"
        ) from exc

    _client = (
        http_client if http_client is not None else httpx2.AsyncClient(timeout=10.0)
    )

    class _GrantBindingGoogleProvider(GoogleProvider):
        """GoogleProvider that ties each grant to the account's session version.

        The grant ID is the upstream token ID, which fastmcp keeps through
        refresh-token rotation and replaces only on a new authorization.  A
        token whose grant is unrecorded or outdated loads as None, so the
        client gets a 401 and starts a new sign-in.
        """

        async def authorize(
            self, client: OAuthClientInformationFull, params: AuthorizationParams
        ) -> str:
            if not any(
                redirect_uri_matches(str(params.redirect_uri), pattern)
                for pattern in allowed_client_redirect_uris
            ):
                raise AuthorizeError(
                    error="invalid_request",
                    error_description="This redirect URI is not allowed.",
                )
            return await super().authorize(client, params)

        async def exchange_authorization_code(
            self,
            client: OAuthClientInformationFull,
            authorization_code: AuthorizationCode,
        ) -> OAuthToken:
            tokens = await super().exchange_authorization_code(
                client, authorization_code
            )
            grant = await self._grant_of(tokens.access_token)
            if grant is None or not await record_grant(*grant):
                raise TokenError(
                    "invalid_grant", "Could not link this sign-in to SNORE."
                )
            return tokens

        async def load_access_token(self, token: str) -> McpAccessToken | None:  # type: ignore[override]
            grant = await self._grant_of(token)
            if grant is None or not await grant_is_live(grant[1]):
                return None
            return grant[0]

        async def _grant_of(self, token: str) -> tuple[McpAccessToken, str] | None:
            access = await super().load_access_token(token)
            if access is None:
                return None
            mapping = await self._jti_mapping_store.get(
                key=self.jwt_issuer.verify_token(token)["jti"]
            )
            if mapping is None:
                return None
            return access, mapping.upstream_token_id

    return _GrantBindingGoogleProvider(
        client_id=google_client_id,
        client_secret=google_client_secret,
        base_url=base_url,
        http_client=_client,
        allowed_client_redirect_uris=list(allowed_client_redirect_uris),
    )


def _require_nonempty(value: str, arg_name: str, env_var: str) -> None:
    if not value or not value.strip():
        raise ValueError(
            f"{arg_name!r} must not be empty or blank "
            f"(set the {env_var} environment variable)"
        )


async def resolve_actor(db: AsyncSession, token: AccessToken) -> ActorContext:
    """Map a validated FastMCP AccessToken to an ActorContext.

    Steps:
    1. Extract ``sub`` from token claims (missing/empty → ToolError).
    2. Look up ``auth_identities`` WHERE provider='google' AND subject=sub
       (miss → ToolError with a user-actionable message).
    3. Build ActorContext via ActorContextFactory (ValueError → ToolError).

    ToolError messages are client-visible.  They are sanitised: they never
    expose user IDs, email addresses, Google subject values, or any internal
    DB state.

    Args:
        db:    Open AsyncSession (within an active transaction).
        token: Validated FastMCP AccessToken from the bearer middleware.

    Returns:
        Resolved ActorContext for the authenticated user.

    Raises:
        fastmcp.exceptions.ToolError: On any identity-resolution failure.
    """
    sub = (token.claims or {}).get("sub")
    if not sub or not isinstance(sub, str):
        raise ToolError(
            "Authentication token is missing the required 'sub' claim. "
            "Re-authenticate and try again."
        )

    stmt = select(models.AuthIdentity).where(
        models.AuthIdentity.provider == GOOGLE_PROVIDER,
        models.AuthIdentity.subject == sub,
    )
    identity = (await db.execute(stmt)).scalars().first()
    if identity is None:
        raise ToolError(
            "No SNORE account is linked to this Google identity. "
            "Sign in to the SNORE web app first."
        )

    user = await db.get(models.User, identity.user_id)
    if user is not None and user.disabled_at is not None:
        raise ToolError("This account is disabled. Contact your administrator.")
    if user is not None and user.totp_enabled_at is None:
        raise ToolError(
            "Turn on two-step sign-in (TOTP) in the SNORE web app before "
            "connecting an AI app."
        )

    try:
        actor = await ActorContextFactory(db).make(
            identity.user_id, None, AuthMode.MULTIUSER
        )
    except ValueError as exc:
        raise ToolError(
            "Unable to resolve your SNORE account. Contact your administrator."
        ) from exc

    return actor


async def record_grant(token: McpAccessToken, grant_id: str) -> bool:
    """Bind a new grant to its account's current session version.

    Returns False when the token's Google identity has no SNORE account.
    """
    sub = (token.claims or {}).get("sub")
    async with session_scope(immediate=True) as db:
        user = (
            await db.execute(
                select(models.User)
                .join(models.AuthIdentity)
                .where(
                    models.AuthIdentity.provider == GOOGLE_PROVIDER,
                    models.AuthIdentity.subject == sub,
                )
            )
        ).scalar_one_or_none()
        if user is None:
            return False
        db.add(
            models.McpGrant(
                grant_id=grant_id,
                user_id=user.id,
                session_version=user.session_version,
                created_at=datetime.now(UTC),
            )
        )
    return True


async def grant_is_live(grant_id: str) -> bool:
    """Whether *grant_id* was recorded and its account's sessions have not
    been ended since (sign-out, password change, TOTP reset or disable)."""
    async with session_scope() as db:
        return (
            await db.execute(
                select(models.McpGrant.grant_id)
                .join(models.User)
                .where(
                    models.McpGrant.grant_id == grant_id,
                    models.McpGrant.session_version == models.User.session_version,
                )
            )
        ).first() is not None


def redirect_uri_matches(uri: str, pattern: str) -> bool:
    """Whether *uri* is exactly *pattern*, where a ``*`` port matches any port
    and a ``*`` path segment matches one non-empty segment.  Queries and
    fragments are never allowed."""
    got, want = urlsplit(uri), urlsplit(pattern)
    if (
        got.query
        or got.fragment
        or "?" in uri
        or "#" in uri
        or got.username
        or got.password
    ):
        return False
    if (got.scheme, got.hostname) != (want.scheme, want.hostname):
        return False
    try:
        port = got.port
    except ValueError:
        return False
    if want.netloc.endswith(":*"):
        if port is None:
            return False
    elif got.netloc != want.netloc:
        return False
    got_path, want_path = got.path.split("/"), want.path.split("/")
    return len(got_path) == len(want_path) and all(
        w == g or (w == "*" and unquote(g) not in ("", ".", ".."))
        for g, w in zip(got_path, want_path, strict=True)
    )


def current_actor() -> ActorContext:
    """Return the ActorContext bound by the active actor_scope().

    Raises:
        RuntimeError: If called outside an active actor_scope() — programming error.
    """
    actor = _current_actor.get()
    if actor is None:
        raise RuntimeError(
            "current_actor() called outside an active actor_scope(). "
            "Ensure actor_scope() wraps the tool call."
        )
    return actor


@asynccontextmanager
async def actor_scope() -> AsyncGenerator[AsyncSession]:
    """Scope provider implementing the _ScopeProvider seam.

    1. Retrieve the FastMCP AccessToken from the current request context.
       Raises ToolError("Authentication required…") when unauthenticated.
    2. Open a database transaction via session_scope().
    3. Resolve the token to an ActorContext via resolve_actor().
    4. Bind the actor to _current_actor for the duration of the scope,
       then reset it in the finally block.

    Yields:
        The open AsyncSession (same as session_scope()).

    Raises:
        fastmcp.exceptions.ToolError: If unauthenticated or identity cannot
            be resolved.
    """
    token = get_access_token()
    if token is None:
        raise ToolError(
            "Authentication required. Include a valid bearer token in the request."
        )

    async with session_scope() as db:
        actor = await resolve_actor(db, token)
        token_var = _current_actor.set(actor)
        try:
            yield db
        finally:
            _current_actor.reset(token_var)
