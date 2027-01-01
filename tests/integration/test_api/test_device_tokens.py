"""Integration tests for device tokens: bearer sign-in and the web view's device-bound cookie.

Every test runs the full multiuser middleware stack (actor resolution, CSRF,
rate limiting, TOTP enforcement) through ``httpx.AsyncClient``.  Cookies are
sent explicitly per request; the client's own cookie jar is cleared first so
no credential leaks between calls.
"""

from __future__ import annotations

import http.cookies
import json
import re
import uuid

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyotp
import pytest

from sqlalchemy import delete, update

from snore.api.app import create_app
from snore.api.config import load_config, set_config
from snore.auth.passwords import hash_password
from snore.auth.session_cookie import decode_session
from snore.database import models
from tests.integration.test_api.conftest import _multiuser_env

ORIGIN = "http://127.0.0.1:8000"
PASSWORD = "device-test-password"


class Api:
    """Thin request helper: explicit cookie / bearer / origin per call."""

    def __init__(self, client: httpx.AsyncClient, secret: str) -> None:
        self.client = client
        self.secret = secret

    async def call(
        self,
        method: str,
        path: str,
        *,
        cookie: str | None = None,
        bearer: str | None = None,
        origin: bool = True,
        json: Any = None,
    ) -> httpx.Response:
        self.client.cookies.clear()
        headers: dict[str, str] = {}
        if cookie is not None:
            headers["cookie"] = f"snore_session={cookie}"
        if bearer is not None:
            headers["authorization"] = f"Bearer {bearer}"
        if origin:
            headers["origin"] = ORIGIN
        return await self.client.request(
            method, f"/api/v1/auth{path}", headers=headers, json=json
        )

    @staticmethod
    def set_cookie(resp: httpx.Response) -> str | None:
        jar = http.cookies.SimpleCookie()
        jar.load(resp.headers.get("set-cookie", ""))
        morsel = jar.get("snore_session")
        return morsel.value if morsel is not None and morsel.value else None

    async def login(self, email: str) -> str:
        resp = await self.call(
            "POST", "/login", json={"email": email, "password": PASSWORD}
        )
        assert resp.status_code == 200, resp.text
        cookie = self.set_cookie(resp)
        assert cookie is not None
        return cookie

    async def mint(self, cookie: str, name: str = "Test iPhone") -> tuple[int, str]:
        resp = await self.call(
            "POST", "/device-tokens", cookie=cookie, json={"name": name}
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        return body["id"], body["token"]

    async def web_session(self, token: str) -> str:
        resp = await self.call("POST", "/device-tokens/web-session", bearer=token)
        assert resp.status_code == 200, resp.text
        cookie = self.set_cookie(resp)
        assert cookie is not None
        return cookie

    async def active_profile(self, **cred: str) -> int:
        resp = await self.call("GET", "/status", **cred)
        assert resp.status_code == 200
        body = resp.json()
        assert body["authenticated"] is True
        return body["active_profile_id"]


async def _seed_user(*, extra_profiles: int = 0) -> tuple[str, int, list[int]]:
    from snore.database.session import session_scope  # noqa: PLC0415

    email = f"dev_{uuid.uuid4().hex[:8]}@example.com"
    async with session_scope() as db:
        user = models.User(
            canonical_email=email,
            role="member",
            session_version=0,
            password_hash=hash_password(PASSWORD),
        )
        db.add(user)
        await db.flush()
        profiles = [
            models.Profile(user_id=user.id, name=f"P{i}")
            for i in range(1 + extra_profiles)
        ]
        db.add_all(profiles)
        await db.flush()
        user.default_profile_id = profiles[0].id
        return email, user.id, [p.id for p in profiles]


async def _update_user(user_id: int, **values: Any) -> None:
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        await db.execute(
            update(models.User).where(models.User.id == user_id).values(**values)
        )


async def _device(token_id: int) -> models.DeviceToken:
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        device = await db.get(models.DeviceToken, token_id)
        assert device is not None
        return device


async def _make_api(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch, *, require_totp: bool
) -> AsyncIterator[Api]:
    from snore.database.session import cleanup_database, init_database  # noqa: PLC0415

    _multiuser_env(monkeypatch)
    if require_totp:
        monkeypatch.setenv("SNORE_REQUIRE_TOTP", "1")
    cfg = load_config(auth_mode_override="multiuser", bind_host_override="127.0.0.1")
    set_config(cfg)
    await init_database(str(temp_db))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url=ORIGIN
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


class TestResolution:
    async def test_bearer_resolves_user_and_profile(self, api: Api) -> None:
        email, user_id, (profile_id,) = await _seed_user()
        token_id, token = await api.mint(await api.login(email))

        resp = await api.call("GET", "/status", bearer=token)
        assert resp.json()["user"]["id"] == user_id
        assert resp.json()["active_profile_id"] == profile_id
        # Ordinary requests never write; only the web-session refresh does.
        assert (await _device(token_id)).last_used_at is None
        await api.web_session(token)
        assert (await _device(token_id)).last_used_at is not None

    async def test_unknown_bearer_is_unauthenticated(self, api: Api) -> None:
        resp = await api.call("GET", "/me", bearer="not-a-real-token")
        assert resp.status_code == 401

    @pytest.mark.parametrize("change", ["revoke", "disable", "session_version"])
    async def test_dead_device_rejects_bearer_and_issued_cookie(
        self, api: Api, change: str
    ) -> None:
        email, user_id, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email))
        web_cookie = await api.web_session(token)
        assert (await api.call("GET", "/me", cookie=web_cookie)).status_code == 200

        if change == "revoke":
            resp = await api.call("DELETE", f"/device-tokens/{token_id}", bearer=token)
            assert resp.status_code == 200
        elif change == "disable":
            await _update_user(user_id, disabled_at=datetime.now(UTC))
        else:
            await _update_user(user_id, session_version=models.User.session_version + 1)

        assert (await api.call("GET", "/me", bearer=token)).status_code == 401
        assert (await api.call("GET", "/me", cookie=web_cookie)).status_code == 401

    async def test_web_session_cookie_is_device_bound(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email))
        claims = decode_session(api.secret, await api.web_session(token))
        assert claims is not None and claims.device_token_id == token_id

    async def test_bound_cookie_for_another_users_device_is_rejected(
        self, api: Api
    ) -> None:
        from snore.auth.session_cookie import encode_session  # noqa: PLC0415

        email_a, _, _ = await _seed_user()
        _, user_b, (profile_b,) = await _seed_user()
        token_id, _ = await api.mint(await api.login(email_a))
        forged = encode_session(api.secret, user_b, profile_b, 0, token_id)
        assert (await api.call("GET", "/me", cookie=forged)).status_code == 401


class TestCookieFormat:
    async def test_set_cookie_value_is_a_strict_rfc6265_cookie_octet_string(
        self, api: Api
    ) -> None:
        # RFC 6265 cookie-octet: no quotes, commas, semicolons, backslashes or
        # whitespace — what Dart's strict Cookie parser requires.
        cookie_octets = re.compile(r"^[\x21\x23-\x2B\x2D-\x3A\x3C-\x5B\x5D-\x7E]+$")
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        resp = await api.call("POST", "/device-tokens/web-session", bearer=token)
        name, _, rest = resp.headers["set-cookie"].partition("=")
        value = rest.split(";", 1)[0]
        assert name == "snore_session"
        assert cookie_octets.match(value), value
        claims = decode_session(api.secret, value)
        assert claims is not None and claims.device_token_id is not None

    async def test_legacy_json_cookie_still_signs_in(self, api: Api) -> None:
        from snore.auth.session_cookie import _make_signer  # noqa: PLC0415

        _, user_id, (profile_id,) = await _seed_user()
        payload = json.dumps({"u": user_id, "p": profile_id, "v": 0})
        legacy = _make_signer(api.secret).sign(payload).decode()
        assert (await api.call("GET", "/me", cookie=legacy)).status_code == 200

    async def test_legacy_json_cookie_with_device_is_rejected(self, api: Api) -> None:
        from snore.auth.session_cookie import _make_signer  # noqa: PLC0415

        _, user_id, (profile_id,) = await _seed_user()
        payload = json.dumps({"u": user_id, "p": profile_id, "v": 0, "d": 1})
        legacy = _make_signer(api.secret).sign(payload).decode()
        assert decode_session(api.secret, legacy) is None
        assert (await api.call("GET", "/me", cookie=legacy)).status_code == 401


class TestProfileAndLogout:
    async def test_profile_switch_is_shared_between_web_view_and_bearer(
        self, api: Api
    ) -> None:
        email, _, (p0, p1) = await _seed_user(extra_profiles=1)
        _, token = await api.mint(await api.login(email))
        web_cookie = await api.web_session(token)

        resp = await api.call(
            "POST", "/active-profile", cookie=web_cookie, json={"profile_id": p1}
        )
        assert resp.status_code == 200
        assert (
            decode_session(api.secret, api.set_cookie(resp) or "").device_token_id
            is not None
        )
        assert await api.active_profile(bearer=token) == p1

        resp = await api.call(
            "POST", "/active-profile", bearer=token, json={"profile_id": p0}
        )
        assert resp.status_code == 200
        assert api.set_cookie(resp) is None
        assert await api.active_profile(cookie=web_cookie) == p0

    async def test_profile_switch_leaves_sync_profile_alone(self, api: Api) -> None:
        email, _, (p0, p1) = await _seed_user(extra_profiles=1)
        token_id, token = await api.mint(await api.login(email))
        await api.call(
            "PUT",
            "/device-tokens/current/sync-profile",
            bearer=token,
            json={"profile_id": p0},
        )
        await api.call("POST", "/active-profile", bearer=token, json={"profile_id": p1})
        assert (await _device(token_id)).sync_profile_id == p0

    async def test_deleting_a_profile_keeps_the_device_signed_in(
        self, api: Api
    ) -> None:
        from snore.database.session import session_scope  # noqa: PLC0415

        email, _, (p0, p1) = await _seed_user(extra_profiles=1)
        token_id, token = await api.mint(await api.login(email))
        await api.call("POST", "/active-profile", bearer=token, json={"profile_id": p1})
        await api.call(
            "PUT",
            "/device-tokens/current/sync-profile",
            bearer=token,
            json={"profile_id": p1},
        )
        async with session_scope() as db:
            await db.execute(delete(models.Profile).where(models.Profile.id == p1))

        device = await _device(token_id)
        assert (device.active_profile_id, device.sync_profile_id) == (None, None)
        assert await api.active_profile(bearer=token) == p0

    async def test_bearer_logout_revokes_device(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email))
        assert (await api.call("POST", "/logout", bearer=token)).status_code == 200
        assert (await _device(token_id)).revoked_at is not None
        assert (await api.call("GET", "/me", bearer=token)).status_code == 401

    async def test_web_view_logout_revokes_device(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email))
        web_cookie = await api.web_session(token)

        assert (await api.call("POST", "/logout", cookie=web_cookie)).status_code == 200
        assert (await _device(token_id)).revoked_at is not None
        assert (await api.call("GET", "/me", bearer=token)).status_code == 401

    async def test_browser_logout_ends_every_session(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        other_browser = await api.login(email)
        _, token = await api.mint(browser)
        assert (await api.call("POST", "/logout", cookie=browser)).status_code == 200
        assert (await api.call("GET", "/me", bearer=token)).status_code == 401
        assert (await api.call("GET", "/me", cookie=other_browser)).status_code == 401

    async def test_demo_logout_leaves_other_demo_visitors_signed_in(
        self, api: Api
    ) -> None:
        email, user_id, _ = await _seed_user()
        await _update_user(user_id, role="demo")
        visitor = await api.login(email)
        other_visitor = await api.login(email)
        assert (await api.call("POST", "/logout", cookie=visitor)).status_code == 200
        assert (await api.call("GET", "/me", cookie=other_visitor)).status_code == 200


class TestCsrfAndRateLimit:
    async def test_bearer_without_origin_passes_csrf(self, api: Api) -> None:
        email, _, (p0,) = await _seed_user()
        _, token = await api.mint(await api.login(email))
        resp = await api.call(
            "PUT",
            "/device-tokens/current/sync-profile",
            bearer=token,
            origin=False,
            json={"profile_id": p0},
        )
        assert resp.status_code == 200

    async def test_cookie_without_origin_still_403(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        for cookie in (await api.login(email), await api.web_session(token)):
            resp = await api.call(
                "POST",
                "/device-tokens",
                cookie=cookie,
                origin=False,
                json={"name": "x"},
            )
            assert resp.status_code == 403
            assert resp.json()["detail"] == "Origin not allowed"

    async def test_bearer_with_cookie_is_treated_as_cookie_request(
        self, api: Api
    ) -> None:
        email, _, _ = await _seed_user()
        cookie = await api.login(email)
        _, token = await api.mint(cookie)
        resp = await api.call(
            "POST", "/logout", cookie=cookie, bearer=token, origin=False
        )
        assert resp.status_code == 403

    async def test_revoked_bearer_write_without_origin_gets_401(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        assert (await api.call("POST", "/logout", bearer=token)).status_code == 200

        resp = await api.call(
            "POST", "/device-tokens/web-session", bearer=token, origin=False
        )
        assert resp.status_code == 401
        api.client.cookies.clear()
        resp = await api.client.post(
            "/api/v1/profiles/",
            headers={"authorization": f"Bearer {token}"},
            json={"name": "x"},
        )
        assert resp.status_code == 401

    async def test_made_up_bearer_gets_401_and_no_rate_limit_exemption(
        self, api: Api
    ) -> None:
        resp = await api.call(
            "POST", "/device-tokens/web-session", bearer="made-up", origin=False
        )
        assert resp.status_code == 401
        assert resp.json()["detail"] == "Authentication required"
        statuses = [
            (
                await api.call(
                    "POST", "/device-tokens/web-session", bearer="made-up", origin=False
                )
            ).status_code
            for _ in range(35)
        ]
        assert set(statuses) == {401, 429}

    async def test_web_session_refresh_is_not_rate_limited(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        for _ in range(40):
            resp = await api.call("POST", "/device-tokens/web-session", bearer=token)
            assert resp.status_code == 200


class TestEndpoints:
    async def test_mint_clears_the_login_cookie(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        resp = await api.call(
            "POST", "/device-tokens", cookie=await api.login(email), json={"name": "x"}
        )
        assert resp.status_code == 201
        set_cookie = resp.headers["set-cookie"]
        assert set_cookie.startswith('snore_session=""') or "Max-Age=0" in set_cookie

    async def test_oversized_device_id_is_422(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        resp = await api.call(
            "DELETE", f"/device-tokens/{2**63}", cookie=await api.login(email)
        )
        assert resp.status_code == 422

    async def test_list_hides_tokens_killed_by_a_password_change(
        self, api: Api
    ) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        _, other_token = await api.mint(browser, "Other phone")
        id_keep, token = await api.mint(browser, "This phone")
        resp = await api.call(
            "POST",
            "/me/password",
            bearer=token,
            json={"current_password": PASSWORD, "new_password": "brand-new-password"},
        )
        assert resp.status_code == 200
        rows = (await api.call("GET", "/device-tokens", bearer=token)).json()
        assert [r["id"] for r in rows] == [id_keep]
        assert (await api.call("GET", "/me", bearer=other_token)).status_code == 401

    async def test_mint_requires_cookie_session(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        resp = await api.call(
            "POST", "/device-tokens", bearer=token, json={"name": "second"}
        )
        assert resp.status_code == 403

    async def test_mint_validates_sync_profile_ownership(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, _, (other_profile,) = await _seed_user()
        resp = await api.call(
            "POST",
            "/device-tokens",
            cookie=await api.login(email),
            json={"name": "x", "sync_profile_id": other_profile},
        )
        assert resp.status_code == 403

    async def test_list_marks_current_device_and_hides_revoked(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        id_a, token_a = await api.mint(browser, "A")
        id_b, _ = await api.mint(browser, "B")
        id_c, _ = await api.mint(browser, "C")
        await api.call("DELETE", f"/device-tokens/{id_c}", cookie=browser)

        rows = (await api.call("GET", "/device-tokens", bearer=token_a)).json()
        assert {r["id"]: r["current"] for r in rows} == {id_a: True, id_b: False}
        assert "token" not in rows[0]

    async def test_cannot_revoke_another_users_device(self, api: Api) -> None:
        email_a, _, _ = await _seed_user()
        email_b, _, _ = await _seed_user()
        token_id, token = await api.mint(await api.login(email_a))
        resp = await api.call(
            "DELETE", f"/device-tokens/{token_id}", cookie=await api.login(email_b)
        )
        assert resp.status_code == 404
        assert (await api.call("GET", "/me", bearer=token)).status_code == 200

    async def test_sync_profile_rejects_foreign_profile(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, _, (other_profile,) = await _seed_user()
        _, token = await api.mint(await api.login(email))
        resp = await api.call(
            "PUT",
            "/device-tokens/current/sync-profile",
            bearer=token,
            json={"profile_id": other_profile},
        )
        assert resp.status_code == 403

    async def test_sync_profile_and_web_session_require_bearer(self, api: Api) -> None:
        email, _, (p0,) = await _seed_user()
        _, token = await api.mint(await api.login(email))
        web_cookie = await api.web_session(token)
        put = await api.call(
            "PUT",
            "/device-tokens/current/sync-profile",
            cookie=web_cookie,
            json={"profile_id": p0},
        )
        post = await api.call("POST", "/device-tokens/web-session", cookie=web_cookie)
        assert (put.status_code, post.status_code) == (403, 403)


class TestSessionReissue:
    async def test_password_change_from_web_view_keeps_only_that_device(
        self, api: Api
    ) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        _, token = await api.mint(browser)
        _, other_token = await api.mint(browser, "Other phone")
        web_cookie = await api.web_session(token)

        resp = await api.call(
            "POST",
            "/me/password",
            cookie=web_cookie,
            json={"current_password": PASSWORD, "new_password": "brand-new-password"},
        )
        assert resp.status_code == 200, resp.text
        new_cookie = api.set_cookie(resp)
        claims = decode_session(api.secret, new_cookie or "")
        assert claims is not None and claims.device_token_id is not None

        assert (await api.call("GET", "/me", bearer=token)).status_code == 200
        assert (await api.call("GET", "/me", cookie=new_cookie)).status_code == 200
        assert (await api.call("GET", "/me", bearer=other_token)).status_code == 401
        assert (await api.call("GET", "/me", cookie=browser)).status_code == 401

    async def test_password_change_by_bearer_keeps_device_and_sets_no_cookie(
        self, api: Api
    ) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        _, token = await api.mint(browser)

        resp = await api.call(
            "POST",
            "/me/password",
            bearer=token,
            json={"current_password": PASSWORD, "new_password": "brand-new-password"},
        )
        assert resp.status_code == 200, resp.text
        assert api.set_cookie(resp) is None
        assert (await api.call("GET", "/me", bearer=token)).status_code == 200
        assert (await api.call("GET", "/me", cookie=browser)).status_code == 401

    async def test_totp_confirm_in_web_view_keeps_the_device_bound(
        self, api: Api
    ) -> None:
        email, _, _ = await _seed_user()
        browser = await api.login(email)
        _, token = await api.mint(browser)
        web_cookie = await api.web_session(token)
        setup = await api.call("POST", "/me/totp/setup", cookie=web_cookie)
        confirm = await api.call(
            "POST",
            "/me/totp/confirm",
            cookie=web_cookie,
            json={"code": pyotp.TOTP(setup.json()["secret"]).now()},
        )
        assert confirm.status_code == 200, confirm.text
        renewed = api.set_cookie(confirm)
        claims = decode_session(api.secret, renewed or "")
        assert claims is not None and claims.device_token_id is not None

        assert (await api.call("GET", "/me", cookie=renewed)).status_code == 200
        assert (await api.call("GET", "/me", bearer=token)).status_code == 200
        assert (await api.call("GET", "/me", cookie=browser)).status_code == 401

    async def test_totp_disable_signs_out_the_device_too(self, api: Api) -> None:
        email, _, _ = await _seed_user()
        _, token = await api.mint(await api.login(email))
        setup = await api.call("POST", "/me/totp/setup", bearer=token)
        secret = setup.json()["secret"]
        confirm = await api.call(
            "POST",
            "/me/totp/confirm",
            bearer=token,
            json={"code": pyotp.TOTP(secret).now()},
        )
        assert confirm.status_code == 200, confirm.text
        assert (await api.call("GET", "/me", bearer=token)).status_code == 200

        later = pyotp.TOTP(secret).at(datetime.now(UTC).timestamp() + 30)
        resp = await api.call(
            "DELETE",
            "/me/totp",
            bearer=token,
            json={"password": PASSWORD, "code": later},
        )
        assert resp.status_code == 200, resp.text
        assert (await api.call("GET", "/me", bearer=token)).status_code == 401


class TestTotpEnrollment:
    async def test_enrollment_required_blocks_mint_until_enrolled(
        self, totp_api: Api
    ) -> None:
        api = totp_api
        email, _, _ = await _seed_user()
        cookie = await api.login(email)
        assert (
            await api.call("POST", "/device-tokens", cookie=cookie, json={"name": "x"})
        ).status_code == 403

        setup = await api.call("POST", "/me/totp/setup", cookie=cookie)
        assert setup.status_code == 200, setup.text
        confirm = await api.call(
            "POST",
            "/me/totp/confirm",
            cookie=cookie,
            json={"code": pyotp.TOTP(setup.json()["secret"]).now()},
        )
        assert confirm.status_code == 200, confirm.text
        rotated = api.set_cookie(confirm)
        assert rotated is not None

        assert (await api.call("GET", "/me", cookie=rotated)).status_code == 200
        _, token = await api.mint(rotated)
        assert (
            await api.call("GET", "/device-tokens", bearer=token)
        ).status_code == 200
