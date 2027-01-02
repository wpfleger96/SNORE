"""Integration tests for Google sign-in and Google account linking from the mobile app.

The app runs both flows in the system sign-in sheet, which keeps its own
cookies.  Each test drives the real initiation route, then the callback with
Google's token exchange mocked, then the app-side exchange — all through the
full multiuser middleware stack.
"""

from __future__ import annotations

import http.cookies
import secrets

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import pyotp
import pytest

from sqlalchemy import select, update

from snore.api.app import create_app
from snore.api.config import load_config, set_config
from snore.auth import device_tokens
from snore.database import models
from tests.integration.test_api.conftest import _multiuser_env
from tests.integration.test_api.test_device_tokens import (
    ORIGIN,
    PASSWORD,
    Api,
    _seed_user,
    _update_user,
)

VERIFIER = "app-verifier-" + "x" * 43  # fixed: test ids embed CHALLENGE
CHALLENGE = device_tokens.s256_challenge(VERIFIER)


class Sheet:
    """The app's system sign-in sheet: its own cookie jar, no redirects followed."""

    def __init__(self, api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
        self.api = api
        self.monkeypatch = monkeypatch

    async def start(
        self, path: str, session_cookie: str | None = None
    ) -> tuple[str, str]:
        """GET an initiation route; return ``(state, pre_auth_cookie)``."""
        self.api.client.cookies.clear()
        headers = (
            {"cookie": f"snore_session={session_cookie}"} if session_cookie else {}
        )
        resp = await self.api.client.get(f"/api/v1/auth{path}", headers=headers)
        assert resp.status_code == 302, resp.text
        location = urlparse(resp.headers["location"])
        assert location.netloc == "accounts.google.com", location
        return parse_qs(location.query)["state"][0], resp.cookies["snore_pre_auth"]

    async def callback(
        self,
        state: str,
        pre_auth: str,
        *,
        email: str,
        sub: str = "google-sub-1",
        error: str | None = None,
    ) -> httpx.Response:
        claims = {"sub": sub, "email": email, "email_verified": True}

        async def _claims(**_: Any) -> dict[str, Any]:
            return claims

        self.monkeypatch.setattr(
            "snore.api.routers.auth.routes_google.fetch_google_id_token_claims", _claims
        )
        self.api.client.cookies.clear()
        query = (
            f"state={state}&error={error}"
            if error
            else f"state={state}&code=google-code"
        )
        return await self.api.client.get(
            f"/api/v1/auth/google/callback?{query}",
            headers={"cookie": f"snore_pre_auth={pre_auth}"},
        )


def app_params(resp: httpx.Response) -> dict[str, str]:
    """Assert a redirect to the app's callback with no session cookie; return its query."""
    assert resp.status_code == 302, resp.text
    location = urlparse(resp.headers["location"])
    assert (location.scheme, location.netloc, location.path) == (
        "io.pfleger.snore",
        "auth",
        "/callback",
    )
    assert "snore_session" not in resp.headers.get("set-cookie", "")
    return {k: v[0] for k, v in parse_qs(location.query).items()}


async def _make_api(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch, *, require_totp: bool
) -> AsyncIterator[Api]:
    from snore.database.session import cleanup_database, init_database  # noqa: PLC0415

    _multiuser_env(monkeypatch)
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "test-client-secret")
    if require_totp:
        monkeypatch.setenv("SNORE_REQUIRE_TOTP", "1")
    cfg = load_config(auth_mode_override="multiuser", bind_host_override="127.0.0.1")
    set_config(cfg)
    await init_database(str(temp_db))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()),
        base_url=ORIGIN,
        follow_redirects=False,
    ) as client:
        yield Api(client, cfg.session_secret)
    await cleanup_database()


@pytest.fixture
async def api(temp_db: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Api]:
    async for a in _make_api(temp_db, monkeypatch, require_totp=False):
        yield a


@pytest.fixture
async def totp_api(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Api]:
    async for a in _make_api(temp_db, monkeypatch, require_totp=True):
        yield a


@pytest.fixture
def sheet(api: Api, monkeypatch: pytest.MonkeyPatch) -> Sheet:
    return Sheet(api, monkeypatch)


async def _linked_email(user_id: int, sub: str = "google-sub-1") -> str:
    """Link Google account ``sub`` to the user, as the account page does; return their email."""
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        user = await db.get(models.User, user_id)
        assert user is not None
        db.add(
            models.AuthIdentity(
                user_id=user_id,
                provider="google",
                subject=sub,
                email=user.canonical_email,
            )
        )
        return user.canonical_email


async def _google_identity_user(sub: str) -> int | None:
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        return (
            await db.execute(
                select(models.AuthIdentity.user_id).where(
                    models.AuthIdentity.subject == sub
                )
            )
        ).scalar_one_or_none()


async def _mobile_login_code(sheet: Sheet, email: str) -> str:
    state, pre_auth = await sheet.start(
        f"/google/login?client=mobile&app_challenge={CHALLENGE}"
    )
    return app_params(await sheet.callback(state, pre_auth, email=email))["code"]


async def _end_attempts(how: str = "expired") -> None:
    """Make every OAuth attempt no longer live: timed out, or already used."""
    from snore.database.session import session_scope  # noqa: PLC0415

    now = datetime.now(UTC)
    values = (
        {"expires_at": now - timedelta(seconds=1)}
        if how == "expired"
        else {"consumed_at": now}
    )
    async with session_scope() as db:
        await db.execute(update(models.OauthAttempt).values(**values))


async def _exchange(
    api: Api, code: str, verifier: str = VERIFIER, cookie: str | None = None
) -> httpx.Response:
    return await api.call(
        "POST",
        "/device-tokens/exchange",
        cookie=cookie,
        origin=False,
        json={"code": code, "code_verifier": verifier, "name": "Phone"},
    )


class TestMobileLogin:
    async def test_mobile_login_issues_code_then_token(
        self, api: Api, sheet: Sheet
    ) -> None:
        _, user_id, (profile_id,) = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))

        resp = await _exchange(api, code)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["totp_enrollment_required"] is False
        status = (await api.call("GET", "/status", bearer=body["token"])).json()
        assert (status["user"]["id"], status["active_profile_id"]) == (
            user_id,
            profile_id,
        )

        from snore.database.session import session_scope  # noqa: PLC0415

        async with session_scope() as db:
            device = await db.get(models.DeviceToken, body["id"])
            assert device is not None and device.sync_profile_id is None

    async def test_web_login_still_sets_session_and_goes_to_dashboard(
        self, api: Api, sheet: Sheet
    ) -> None:
        _, user_id, _ = await _seed_user()
        state, pre_auth = await sheet.start("/google/login")
        resp = await sheet.callback(state, pre_auth, email=await _linked_email(user_id))
        assert resp.headers["location"] == "/dashboard"
        assert "snore_session" in resp.cookies

    @pytest.mark.parametrize(
        "query",
        [
            "client=mobile",
            f"app_challenge={CHALLENGE}",
            "client=mobile&app_challenge=short",
        ],
    )
    async def test_mobile_login_requires_valid_challenge(
        self, api: Api, query: str
    ) -> None:
        resp = await api.client.get(f"/api/v1/auth/google/login?{query}")
        assert resp.status_code in (400, 422)

    async def test_mobile_login_failure_and_cancel_return_to_app(
        self, api: Api, sheet: Sheet
    ) -> None:
        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        unknown = await sheet.callback(state, pre_auth, email="nobody@example.com")
        assert app_params(unknown) == {"error": "failed"}

        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        assert app_params(
            await sheet.callback(state, pre_auth, email="x", error="access_denied")
        ) == {"error": "cancelled"}

    async def test_other_google_errors_are_failures_not_cancels(
        self, api: Api, sheet: Sheet
    ) -> None:
        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        resp = await sheet.callback(state, pre_auth, email="x", error="server_error")
        assert app_params(resp) == {"error": "failed"}

    @pytest.mark.parametrize("how", ["expired", "used"])
    async def test_expired_mobile_attempt_returns_to_app(
        self, api: Api, sheet: Sheet, how: str
    ) -> None:
        _, user_id, _ = await _seed_user()
        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        await _end_attempts(how)
        resp = await sheet.callback(state, pre_auth, email=await _linked_email(user_id))
        assert app_params(resp) == {"error": "expired"}

    @pytest.mark.parametrize("how", ["expired", "used"])
    async def test_cancel_after_expiry_returns_expired_to_app(
        self, api: Api, sheet: Sheet, how: str
    ) -> None:
        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        await _end_attempts(how)
        resp = await sheet.callback(state, pre_auth, email="x", error="access_denied")
        assert app_params(resp) == {"error": "expired"}

    async def test_exchange_clears_a_leftover_session_cookie(
        self, api: Api, sheet: Sheet
    ) -> None:
        email, user_id, _ = await _seed_user()
        browser = await api.login(email)
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        resp = await _exchange(api, code, cookie=browser)
        assert resp.status_code == 200, resp.text
        cleared = http.cookies.SimpleCookie(resp.headers["set-cookie"])
        assert cleared["snore_session"]["max-age"] == "0"

    async def test_mobile_binding_mismatch_returns_failure_to_app(
        self, api: Api, sheet: Sheet
    ) -> None:
        _, user_id, _ = await _seed_user()
        state, _ = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )
        resp = await sheet.callback(
            state, "a-different-browser", email=await _linked_email(user_id)
        )
        assert app_params(resp) == {"error": "failed"}

    async def test_mobile_oauth_error_returns_failure_to_app(
        self, api: Api, sheet: Sheet
    ) -> None:
        from snore.auth.google_oauth import OAuthError  # noqa: PLC0415

        _, user_id, _ = await _seed_user()
        state, pre_auth = await sheet.start(
            f"/google/login?client=mobile&app_challenge={CHALLENGE}"
        )

        async def _fail(**_: Any) -> dict[str, Any]:
            raise OAuthError("token exchange failed")

        sheet.monkeypatch.setattr(
            "snore.api.routers.auth.routes_google.fetch_google_id_token_claims", _fail
        )
        api.client.cookies.clear()
        resp = await api.client.get(
            f"/api/v1/auth/google/callback?state={state}&code=google-code",
            headers={"cookie": f"snore_pre_auth={pre_auth}"},
        )
        assert app_params(resp) == {"error": "failed"}

    async def test_exchange_rejects_wrong_verifier(
        self, api: Api, sheet: Sheet
    ) -> None:
        _, user_id, _ = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        assert (
            await _exchange(api, code, verifier=secrets.token_urlsafe(48))
        ).status_code == 401
        # A rejected attempt rolls back, so an intercepted code guessed at
        # without the verifier doesn't lock the real app out.
        assert (await _exchange(api, code)).status_code == 200

    async def test_exchange_rejects_reused_code(self, api: Api, sheet: Sheet) -> None:
        _, user_id, _ = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        assert (await _exchange(api, code)).status_code == 200
        assert (await _exchange(api, code)).status_code == 401

    async def test_exchange_rejects_expired_code(self, api: Api, sheet: Sheet) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        _, user_id, _ = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        async with session_scope() as db:
            await db.execute(
                update(models.MobileAuthGrant).values(
                    expires_at=datetime.now(UTC) - timedelta(seconds=1)
                )
            )
        assert (await _exchange(api, code)).status_code == 401

    async def test_exchange_rejects_a_connect_ticket_even_with_matching_challenge(
        self, api: Api
    ) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        _, user_id, (profile_id,) = await _seed_user()
        async with session_scope() as db:
            # Everything matches a login code except its kind.
            ticket = await device_tokens.issue_grant(
                db,
                kind="connect_ticket",
                user_id=user_id,
                profile_id=profile_id,
                app_challenge=CHALLENGE,
                ttl=device_tokens.LOGIN_CODE_TTL,
            )
        assert (await _exchange(api, ticket)).status_code == 401

    async def test_exchange_rejects_disabled_user(self, api: Api, sheet: Sheet) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        _, user_id, _ = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        async with session_scope() as db:
            await db.execute(
                update(models.User)
                .where(models.User.id == user_id)
                .values(disabled_at=datetime.now(UTC))
            )
        assert (await _exchange(api, code)).status_code == 401

    async def test_exchange_with_a_foreign_origin_is_csrf_checked(
        self, api: Api, sheet: Sheet
    ) -> None:
        _, user_id, _ = await _seed_user()
        code = await _mobile_login_code(sheet, await _linked_email(user_id))
        api.client.cookies.clear()
        resp = await api.client.post(
            "/api/v1/auth/device-tokens/exchange",
            headers={"origin": "https://evil.example"},
            json={"code": code, "code_verifier": VERIFIER, "name": "Phone"},
        )
        assert resp.status_code == 403
        assert (await _exchange(api, code)).status_code == 200

    async def test_exchange_for_unenrolled_password_account_returns_enrollment(
        self, totp_api: Api
    ) -> None:
        api = totp_api
        _, user_id, _ = await _seed_user()
        sheet = Sheet(api, pytest.MonkeyPatch())
        try:
            code = await _mobile_login_code(sheet, await _linked_email(user_id))
        finally:
            sheet.monkeypatch.undo()

        resp = await _exchange(api, code)
        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "id": None,
            "token": None,
            "totp_enrollment_required": True,
        }
        cookie = api.set_cookie(resp)
        assert cookie is not None
        assert (await api.call("GET", "/status", cookie=cookie)).json()[
            "totp_enrollment_required"
        ] is True


async def _totp_user() -> tuple[int, str]:
    """A Google-linked user with TOTP turned on; return ``(user_id, secret)``."""
    _, user_id, _ = await _seed_user()
    secret = pyotp.random_base32()
    await _update_user(user_id, totp_secret=secret, totp_enabled_at=datetime.now(UTC))
    return user_id, secret


async def _google_to_totp_step(sheet: Sheet, user_id: int, query: str = "") -> str:
    """Link Google, sign in with it, and return the TOTP step's pending cookie."""
    return await _totp_step(sheet, await _linked_email(user_id), query)


async def _totp_step(sheet: Sheet, email: str, query: str = "") -> str:
    """Sign in with an already-linked Google account; assert it stops at the TOTP step."""
    state, pre_auth = await sheet.start(f"/google/login{query}")
    resp = await sheet.callback(state, pre_auth, email=email)
    assert resp.status_code == 302, resp.text
    assert resp.headers["location"] == "/?totp=google"
    assert "snore_session" not in resp.cookies
    return resp.cookies["snore_totp_pending"]


async def _submit_totp(api: Api, pending: str, code: str) -> httpx.Response:
    api.client.cookies.clear()
    return await api.client.post(
        "/api/v1/auth/login/totp",
        headers={"origin": ORIGIN, "cookie": f"snore_totp_pending={pending}"},
        json={"code": code},
    )


class TestGoogleSignInWithTotp:
    async def test_web_google_sign_in_needs_totp_code_before_session(
        self, api: Api, sheet: Sheet
    ) -> None:
        user_id, secret = await _totp_user()
        pending = await _google_to_totp_step(sheet, user_id)

        resp = await _submit_totp(api, pending, pyotp.TOTP(secret).now())
        assert resp.status_code == 200, resp.text
        assert "app_redirect" not in resp.json()
        cookie = api.set_cookie(resp)
        assert cookie is not None
        status = (await api.call("GET", "/status", cookie=cookie)).json()
        assert status["user"]["id"] == user_id
        assert 'snore_totp_pending=""' in resp.headers["set-cookie"]

    async def test_google_sign_in_wrong_totp_code_gets_no_session(
        self, api: Api, sheet: Sheet
    ) -> None:
        user_id, _ = await _totp_user()
        pending = await _google_to_totp_step(sheet, user_id)

        resp = await _submit_totp(api, pending, "000000")
        assert resp.status_code == 401
        assert "snore_session" not in resp.cookies

    async def test_google_totp_step_without_pending_cookie_is_rejected(
        self, api: Api
    ) -> None:
        resp = await api.call("POST", "/login/totp", json={"code": "123456"})
        assert resp.status_code == 401

    async def test_mobile_google_sign_in_returns_code_only_after_totp(
        self, api: Api, sheet: Sheet
    ) -> None:
        user_id, secret = await _totp_user()
        pending = await _google_to_totp_step(
            sheet, user_id, f"?client=mobile&app_challenge={CHALLENGE}"
        )

        resp = await _submit_totp(api, pending, pyotp.TOTP(secret).now())
        assert resp.status_code == 200, resp.text
        assert "snore_session" not in resp.cookies
        location = urlparse(resp.json()["app_redirect"])
        assert f"{location.scheme}://{location.netloc}{location.path}" == (
            "io.pfleger.snore://auth/callback"
        )
        code = parse_qs(location.query)["code"][0]

        token = (await _exchange(api, code)).json()["token"]
        status = (await api.call("GET", "/status", bearer=token)).json()
        assert status["user"]["id"] == user_id


class TestPendingTotpEndsWithSessionVersion:
    """A sign-out everywhere between the two sign-in steps cancels the first."""

    async def test_web_google_pending_sign_in_refused_after_version_bump(
        self, api: Api, sheet: Sheet
    ) -> None:
        user_id, secret = await _totp_user()
        email = await _linked_email(user_id)
        stale = await _totp_step(sheet, email)
        await _update_user(user_id, session_version=1)

        assert (
            await _submit_totp(api, stale, pyotp.TOTP(secret).now())
        ).status_code == 401
        fresh = await _totp_step(sheet, email)
        resp = await _submit_totp(api, fresh, pyotp.TOTP(secret).now())
        assert resp.status_code == 200, resp.text
        assert api.set_cookie(resp) is not None

    async def test_phone_google_pending_sign_in_refused_after_version_bump(
        self, api: Api, sheet: Sheet
    ) -> None:
        user_id, secret = await _totp_user()
        email = await _linked_email(user_id)
        query = f"?client=mobile&app_challenge={CHALLENGE}"
        stale = await _totp_step(sheet, email, query)
        await _update_user(user_id, session_version=1)

        resp = await _submit_totp(api, stale, pyotp.TOTP(secret).now())
        assert resp.status_code == 401
        assert "app_redirect" not in resp.text
        fresh = await _totp_step(sheet, email, query)
        resp = await _submit_totp(api, fresh, pyotp.TOTP(secret).now())
        assert resp.status_code == 200, resp.text
        code = parse_qs(urlparse(resp.json()["app_redirect"]).query)["code"][0]
        assert (await _exchange(api, code)).status_code == 200

    async def test_password_pending_sign_in_refused_after_version_bump(
        self, api: Api
    ) -> None:
        user_id, secret = await _totp_user()
        email = await _linked_email(user_id)

        async def pending() -> str:
            resp = await api.call(
                "POST", "/login", json={"email": email, "password": PASSWORD}
            )
            assert resp.json()["totp_required"] is True, resp.text
            return str(resp.json()["pending_token"])

        stale = await pending()
        await _update_user(user_id, session_version=1)
        code = pyotp.TOTP(secret).now()
        refused = await api.call(
            "POST", "/login/totp", json={"pending_token": stale, "code": code}
        )
        assert refused.status_code == 401
        resp = await api.call(
            "POST", "/login/totp", json={"pending_token": await pending(), "code": code}
        )
        assert resp.status_code == 200, resp.text
        assert api.set_cookie(resp) is not None


class TestMobileConnect:
    async def _ticket(self, api: Api, token: str) -> str:
        resp = await api.call(
            "POST", "/device-tokens/connect-ticket", bearer=token, origin=False
        )
        assert resp.status_code == 200, resp.text
        return resp.json()["ticket"]

    async def test_connect_links_ticket_user_and_returns_to_app(
        self, api: Api, sheet: Sheet
    ) -> None:
        email, user_id, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token)}"
        )

        resp = await sheet.callback(state, pre_auth, email=email, sub="sub-connect")
        assert app_params(resp) == {"connected": "1"}
        assert await _google_identity_user("sub-connect") == user_id

    async def test_connect_email_mismatch_returns_error_to_app(
        self, api: Api, sheet: Sheet
    ) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token)}"
        )

        resp = await sheet.callback(
            state, pre_auth, email="someone-else@example.com", sub="sub-x"
        )
        assert app_params(resp) == {"connect_error": "failed"}
        assert await _google_identity_user("sub-x") is None

    async def test_connect_cancel_at_google_returns_cancelled(
        self, api: Api, sheet: Sheet
    ) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token)}"
        )
        assert app_params(
            await sheet.callback(state, pre_auth, email=email, error="access_denied")
        ) == {"connect_error": "cancelled"}

    async def test_ticket_is_single_use(self, api: Api, sheet: Sheet) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        ticket = await self._ticket(api, token)
        await sheet.start(f"/google/connect?ticket={ticket}")
        resp = await api.client.get(f"/api/v1/auth/google/connect?ticket={ticket}")
        assert app_params(resp) == {"connect_error": "invalid_ticket"}

    async def test_ticket_expires_after_60_seconds(self, api: Api) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        ticket = await self._ticket(api, token)
        async with session_scope() as db:
            grant = (await db.execute(select(models.MobileAuthGrant))).scalar_one()
            assert (
                timedelta(seconds=59)
                < grant.expires_at - grant.created_at
                <= timedelta(seconds=61)
            )
            grant.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        resp = await api.client.get(f"/api/v1/auth/google/connect?ticket={ticket}")
        assert app_params(resp) == {"connect_error": "invalid_ticket"}

    async def test_ticket_from_revoked_device_is_rejected(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email))
        ticket = await self._ticket(api, token)
        await api.call("DELETE", f"/device-tokens/{token_id}", bearer=token)
        resp = await api.client.get(f"/api/v1/auth/google/connect?ticket={ticket}")
        assert app_params(resp) == {"connect_error": "invalid_ticket"}

    async def test_ticket_for_demo_user_is_rejected(self, api: Api) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        _, user_id, (profile_id,) = await _seed_user()
        async with session_scope() as db:
            user = await db.get(models.User, user_id)
            assert user is not None
            user.role = "demo"
            device = models.DeviceToken(
                user_id=user_id,
                token_hash="0" * 64,
                name="demo",
                active_profile_id=profile_id,
                session_version=0,
            )
            db.add(device)
            await db.flush()
            ticket = await device_tokens.issue_grant(
                db,
                kind="connect_ticket",
                user_id=user_id,
                device_token_id=device.id,
                ttl=device_tokens.CONNECT_TICKET_TTL,
            )
        resp = await api.client.get(f"/api/v1/auth/google/connect?ticket={ticket}")
        assert app_params(resp) == {"connect_error": "invalid_ticket"}

    async def test_ticket_requires_bearer(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        resp = await api.call(
            "POST", "/device-tokens/connect-ticket", cookie=await api.login(email)
        )
        assert resp.status_code == 403

    async def test_ticket_user_wins_over_another_session_in_the_sheet(
        self, api: Api, sheet: Sheet
    ) -> None:
        email_a, user_a, _ = await _seed_user()
        email_b, _, _ = await _seed_user()
        _, token_a = await api.mint(await api.login(email_a))
        other_session = await api.login(email_b)

        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token_a)}",
            session_cookie=other_session,
        )
        assert app_params(
            await sheet.callback(state, pre_auth, email=email_b, sub="sub-b")
        ) == {"connect_error": "failed"}

        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token_a)}",
            session_cookie=other_session,
        )
        assert app_params(
            await sheet.callback(state, pre_auth, email=email_a, sub="sub-a")
        ) == {"connected": "1"}
        assert await _google_identity_user("sub-a") == user_a

    async def test_connect_other_google_error_is_failure(
        self, api: Api, sheet: Sheet
    ) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token)}"
        )
        resp = await sheet.callback(
            state, pre_auth, email=email, error="temporarily_unavailable"
        )
        assert app_params(resp) == {"connect_error": "failed"}

    async def test_signed_out_connect_is_401_even_when_google_is_off(
        self, api: Api, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GOOGLE_CLIENT_ID")
        monkeypatch.delenv("GOOGLE_CLIENT_SECRET")
        set_config(
            load_config(auth_mode_override="multiuser", bind_host_override="127.0.0.1")
        )
        api.client.cookies.clear()
        resp = await api.client.get("/api/v1/auth/google/connect")
        assert resp.status_code == 401

    @pytest.mark.parametrize("how", ["expired", "used"])
    @pytest.mark.parametrize("error", [None, "access_denied"])
    async def test_expired_connect_returns_expired_to_app(
        self, api: Api, sheet: Sheet, error: str | None, how: str
    ) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        state, pre_auth = await sheet.start(
            f"/google/connect?ticket={await self._ticket(api, token)}"
        )
        await _end_attempts(how)
        resp = await sheet.callback(state, pre_auth, email=email, error=error)
        assert app_params(resp) == {"connect_error": "expired"}

    async def test_signed_in_connect_with_google_off_is_503(
        self, api: Api, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        email, _, _ = await _seed_user()
        cookie = await api.login(email)
        monkeypatch.delenv("GOOGLE_CLIENT_ID")
        monkeypatch.delenv("GOOGLE_CLIENT_SECRET")
        set_config(
            load_config(auth_mode_override="multiuser", bind_host_override="127.0.0.1")
        )
        api.client.cookies.clear()
        resp = await api.client.get(
            "/api/v1/auth/google/connect",
            headers={"cookie": f"snore_session={cookie}"},
        )
        assert resp.status_code == 503

    async def test_browser_connect_is_unchanged(self, api: Api, sheet: Sheet) -> None:
        email, user_id, _ = await _seed_user()
        state, pre_auth = await sheet.start(
            "/google/connect", session_cookie=await api.login(email)
        )
        resp = await sheet.callback(state, pre_auth, email=email, sub="sub-web")
        assert resp.headers["location"] == "/account?google_connected=1"
        assert await _google_identity_user("sub-web") == user_id
