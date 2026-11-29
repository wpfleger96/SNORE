"""Signed session cookie serialisation.

The cookie holds only ``user_id:active_profile_id:session_version``, plus
``:device_token_id`` for a device-bound cookie issued to the app's web view —
no role, email, PII, or OAuth tokens.  Cookies issued before this format
carried a JSON payload; those still decode.  ItsDangerous TimestampSigner is used
for HMAC signing; it is NOT encryption (signed ≠ encrypted).

Cookie attributes:
    HttpOnly:    Always.
    SameSite:    Lax.
    Secure:      Derived from ``AppConfig.secure_cookie`` (True when the
                 public base URL is HTTPS on a non-loopback host).
    Max-Age:     14 days.
    Path:        /.
"""

from __future__ import annotations

import json
import logging

from datetime import timedelta
from typing import NamedTuple

from itsdangerous import BadSignature, SignatureExpired, TimestampSigner
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)

COOKIE_NAME = "snore_session"
COOKIE_MAX_AGE_SECONDS = int(timedelta(days=14).total_seconds())


def _make_signer(secret: str) -> TimestampSigner:
    return TimestampSigner(secret, salt="snore-session-v1")


class SessionClaims(NamedTuple):
    """Decoded session cookie payload."""

    user_id: int
    active_profile_id: int
    session_version: int
    # Device token the cookie is bound to; None for an ordinary browser cookie.
    device_token_id: int | None = None


def encode_session(
    secret: str,
    user_id: int,
    active_profile_id: int,
    session_version: int,
    device_token_id: int | None = None,
) -> str:
    """Produce a signed, opaque session token.

    The payload is ``u:p:v`` or ``u:p:v:d``: only digits and colons, so the
    signed value is a bare RFC 6265 cookie-octet string that strict cookie
    parsers (e.g. Dart's) accept without quoting or escapes.
    """
    fields = [user_id, active_profile_id, session_version]
    if device_token_id is not None:
        fields.append(device_token_id)
    payload = ":".join(str(f) for f in fields)
    return _make_signer(secret).sign(payload).decode()


def decode_session(
    secret: str, token: str, max_age: int = COOKIE_MAX_AGE_SECONDS
) -> SessionClaims | None:
    """Decode and validate a session token.

    Accepts the current ``u:p:v[:d]`` payload and the legacy JSON payload, so
    cookies issued before the format change stay valid until they expire.

    Returns:
        The claims on success; ``None`` if the token is absent, malformed,
        expired, or tampered.
    """
    if not token:
        return None
    try:
        raw = _make_signer(secret).unsign(token.encode(), max_age=max_age).decode()
        if raw.startswith("{"):
            # Legacy JSON form; remove once cookies issued before the
            # ``u:p:v[:d]`` format have expired (COOKIE_MAX_AGE_SECONDS).
            data = json.loads(raw)
            if "d" in data:
                # Only a pre-release build issued device-bound JSON; fail closed
                # so revoking that device still signs its web view out.
                return None
            return SessionClaims(int(data["u"]), int(data["p"]), int(data["v"]))
        fields = [int(f) for f in raw.split(":")]
        if len(fields) not in (3, 4):
            return None
        u, p, v, *d = fields
        return SessionClaims(u, p, v, d[0] if d else None)
    except (SignatureExpired, BadSignature):
        return None
    except (KeyError, ValueError, TypeError):
        return None


def set_session_cookie(
    response: Response,
    secret: str,
    user_id: int,
    active_profile_id: int,
    session_version: int,
    *,
    secure: bool,
    device_token_id: int | None = None,
) -> None:
    """Write the session cookie onto ``response``.

    No ``Domain`` attribute is set so the browser issues a host-only cookie —
    the cookie is scoped to the exact origin and never shared with subdomains.
    """
    token = encode_session(
        secret, user_id, active_profile_id, session_version, device_token_id
    )
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=COOKIE_MAX_AGE_SECONDS,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def clear_session_cookie(
    response: Response,
    *,
    secure: bool,
) -> None:
    """Clear the session cookie on ``response``."""
    response.delete_cookie(
        COOKIE_NAME,
        path="/",
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def get_session_token(request: Request) -> str:
    """Extract the raw session token from the request cookies."""
    return request.cookies.get(COOKIE_NAME, "")


def get_bearer_token(request: Request) -> str:
    """Extract a device token from ``Authorization: Bearer <token>``, or ``""``."""
    scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return credentials.strip()
