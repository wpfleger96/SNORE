"""Sign-in and password change while another connection holds the SQLite write lock.

Runs the full multiuser app against a real database file, so the routes'
``BEGIN IMMEDIATE`` really queues on ``busy_timeout``.  Also covers the
``/auth/status`` exemption from the per-IP auth rate limit.
"""

from __future__ import annotations

import asyncio
import http.cookies
import sqlite3
import time
import uuid

from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyotp
import pytest

from argon2 import PasswordHasher
from sqlalchemy import delete

from snore.api.app import create_app
from snore.api.config import get_config, load_config, set_config
from snore.auth.passwords import _hasher, hash_password
from snore.auth.session_cookie import decode_session
from snore.database import models
from tests.integration.test_api.conftest import _multiuser_env

ORIGIN = "http://127.0.0.1:8000"
PASSWORD = "busy-test-password"
NEW_PASSWORD = "busy-test-password-2"
BUSY_TIMEOUT_MS = 1000


@pytest.fixture
async def client(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[httpx.AsyncClient]:
    from snore.database import session  # noqa: PLC0415

    _multiuser_env(monkeypatch)
    monkeypatch.setattr(session, "BUSY_TIMEOUT_MS", BUSY_TIMEOUT_MS)
    set_config(
        load_config(auth_mode_override="multiuser", bind_host_override="127.0.0.1")
    )
    await session.init_database(str(temp_db))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()),
        base_url=ORIGIN,
        headers={"origin": ORIGIN},
    ) as c:
        yield c
    await session.cleanup_database()


RELEASE_AFTER_S = BUSY_TIMEOUT_MS / 1000 / 2


@contextmanager
def write_lock(db_path: Path, release_after: float | None = None) -> Iterator[None]:
    """Hold the database write lock from a separate connection, like an import.

    With ``release_after``, the lock is released that many seconds in.
    """
    conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
    conn.execute("BEGIN IMMEDIATE")
    release = (
        asyncio.get_running_loop().call_later(release_after, conn.execute, "ROLLBACK")
        if release_after is not None
        else None
    )
    try:
        yield
    finally:
        if release is not None:
            release.cancel()
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()


async def _seed_user() -> str:
    from snore.database.session import session_scope  # noqa: PLC0415

    email = f"busy_{uuid.uuid4().hex[:8]}@example.com"
    async with session_scope() as db:
        user = models.User(
            canonical_email=email,
            role="member",
            session_version=0,
            password_hash=hash_password(PASSWORD),
        )
        db.add(user)
        await db.flush()
        profile = models.Profile(user_id=user.id, name="P")
        db.add(profile)
        await db.flush()
        user.default_profile_id = profile.id
    return email


async def _login(
    client: httpx.AsyncClient, email: str, password: str = PASSWORD
) -> httpx.Response:
    client.cookies.clear()
    return await client.post(
        "/api/v1/auth/login", json={"email": email, "password": password}
    )


async def _change_password(client: httpx.AsyncClient) -> httpx.Response:
    return await client.post(
        "/api/v1/auth/me/password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
    )


async def test_login_waits_for_a_briefly_held_lock(
    client: httpx.AsyncClient, temp_db: Path
) -> None:
    email = await _seed_user()
    started = time.monotonic()
    with write_lock(temp_db, release_after=RELEASE_AFTER_S):
        resp = await _login(client, email)
    assert resp.status_code == 200, resp.text
    assert time.monotonic() - started >= RELEASE_AFTER_S


async def test_password_change_waits_for_a_briefly_held_lock(
    client: httpx.AsyncClient, temp_db: Path
) -> None:
    email = await _seed_user()
    assert (await _login(client, email)).status_code == 200
    started = time.monotonic()
    with write_lock(temp_db, release_after=RELEASE_AFTER_S):
        resp = await _change_password(client)
    assert resp.status_code == 200, resp.text
    assert time.monotonic() - started >= RELEASE_AFTER_S
    assert (await _login(client, email, NEW_PASSWORD)).status_code == 200


async def test_login_past_the_busy_timeout_is_a_retryable_409(
    client: httpx.AsyncClient, temp_db: Path
) -> None:
    email = await _seed_user()
    with write_lock(temp_db):
        resp = await _login(client, email)
    assert resp.status_code == 409, resp.text
    assert "Database is busy" in resp.json()["detail"]
    assert (await _login(client, email)).status_code == 200


async def test_password_change_past_the_busy_timeout_is_a_retryable_409(
    client: httpx.AsyncClient, temp_db: Path
) -> None:
    email = await _seed_user()
    assert (await _login(client, email)).status_code == 200
    with write_lock(temp_db):
        resp = await _change_password(client)
    assert resp.status_code == 409, resp.text
    assert "Database is busy" in resp.json()["detail"]
    # Nothing changed: the old password still signs in.
    assert (await _login(client, email)).status_code == 200


@pytest.mark.parametrize("known_email", [True, False])
async def test_failed_login_does_not_wait_for_the_lock(
    client: httpx.AsyncClient, temp_db: Path, known_email: bool
) -> None:
    # Seeding in both cases also opens a pooled connection before the lock.
    seeded = await _seed_user()
    email = seeded if known_email else "nobody@example.com"
    started = time.monotonic()
    with write_lock(temp_db):
        resp = await _login(client, email, "wrong-password")
    assert resp.status_code == 401
    # A failed sign-in is a pure read: it never queues behind the writer.
    assert time.monotonic() - started < BUSY_TIMEOUT_MS / 1000


async def test_auth_status_is_not_rate_limited_but_login_is(
    client: httpx.AsyncClient,
) -> None:
    for _ in range(60):
        assert (await client.get("/api/v1/auth/status")).status_code == 200
    statuses = {
        (
            await client.post(
                "/api/v1/auth/login", json={"email": "x@example.com", "password": "x"}
            )
        ).status_code
        for _ in range(40)
    }
    assert 429 in statuses


# ---------------------------------------------------------------------------
# The successful sign-in's write: rehash, last_login_at, and the re-check
# ---------------------------------------------------------------------------

# A valid hash with weaker parameters than the app's, so signing in rehashes it.
OUTDATED_HASH = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1).hash(PASSWORD)


async def _seed_account(
    *, password_hash: str, totp_secret: str | None = None
) -> tuple[int, str, int]:
    """Seed a user whose default profile is its second one; return (id, email, profile)."""
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        user = models.User(
            canonical_email=f"busy_{uuid.uuid4().hex[:8]}@example.com",
            role="member",
            session_version=3,
            password_hash=password_hash,
            totp_secret=totp_secret,
            totp_enabled_at=datetime.now(UTC) if totp_secret else None,
        )
        db.add(user)
        await db.flush()
        first, second = (
            models.Profile(user_id=user.id, name="A"),
            models.Profile(user_id=user.id, name="B"),
        )
        db.add_all([first, second])
        await db.flush()
        user.default_profile_id = second.id
        return user.id, user.canonical_email, second.id


async def _user_row(user_id: int) -> models.User | None:
    from snore.database.session import session_scope  # noqa: PLC0415

    async with session_scope() as db:
        return await db.get(models.User, user_id)


def _session_claims(resp: httpx.Response) -> tuple[int, int, int] | None:
    """The (user, profile, session_version) a response's session cookie carries."""
    for header in resp.headers.get_list("set-cookie"):
        jar = http.cookies.SimpleCookie()
        jar.load(header)
        if "snore_session" in jar and jar["snore_session"].value:
            claims = decode_session(
                get_config().session_secret, jar["snore_session"].value
            )
            if claims is not None:
                return claims.user_id, claims.active_profile_id, claims.session_version
    return None


@pytest.mark.parametrize("outdated", [True, False])
async def test_login_records_sign_in_and_upgrades_an_outdated_hash(
    client: httpx.AsyncClient, outdated: bool
) -> None:
    start = OUTDATED_HASH if outdated else hash_password(PASSWORD)
    user_id, email, profile_id = await _seed_account(password_hash=start)

    resp = await _login(client, email)
    assert resp.status_code == 200, resp.text
    assert _session_claims(resp) == (user_id, profile_id, 3)
    user = await _user_row(user_id)
    assert user is not None and user.password_hash is not None
    assert user.last_login_at is not None
    assert (user.password_hash != start) is outdated
    assert not _hasher.check_needs_rehash(user.password_hash)


@pytest.mark.parametrize("outdated", [True, False])
async def test_totp_password_step_stores_rehash_but_not_last_login(
    client: httpx.AsyncClient, outdated: bool
) -> None:
    secret = pyotp.random_base32()
    start = OUTDATED_HASH if outdated else hash_password(PASSWORD)
    user_id, email, profile_id = await _seed_account(
        password_hash=start, totp_secret=secret
    )

    resp = await _login(client, email)
    assert resp.status_code == 200, resp.text
    assert resp.json()["totp_required"] is True
    assert _session_claims(resp) is None
    user = await _user_row(user_id)
    assert user is not None and user.password_hash is not None
    assert user.last_login_at is None
    assert (user.password_hash != start) is outdated

    resp = await client.post(
        "/api/v1/auth/login/totp",
        json={
            "pending_token": resp.json()["pending_token"],
            "code": pyotp.TOTP(secret).now(),
        },
    )
    assert resp.status_code == 200, resp.text
    assert _session_claims(resp) == (user_id, profile_id, 3)
    after = await _user_row(user_id)
    assert after is not None and after.last_login_at is not None


@pytest.mark.parametrize(
    "change", ["password", "session_version", "disabled", "deleted"]
)
async def test_login_refuses_an_account_changed_during_the_password_check(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    from snore.api.routers.auth import routes_session  # noqa: PLC0415
    from snore.database.session import session_scope  # noqa: PLC0415

    user_id, email, _ = await _seed_account(password_hash=hash_password(PASSWORD))
    verify = routes_session.verify_password_async

    async def verify_then_change(stored: str, password: str) -> tuple[bool, str | None]:
        result = await verify(stored, password)
        async with session_scope() as db:
            user = await db.get(models.User, user_id)
            assert user is not None
            if change == "password":
                user.password_hash = hash_password("another-password")
            elif change == "session_version":
                user.session_version += 1
            elif change == "disabled":
                user.disabled_at = datetime.now(UTC)
            else:
                user.default_profile_id = None
                await db.flush()
                await db.execute(
                    delete(models.Profile).where(models.Profile.user_id == user_id)
                )
                await db.delete(user)
        return result

    monkeypatch.setattr(routes_session, "verify_password_async", verify_then_change)
    resp = await _login(client, email)
    assert resp.status_code == 401, resp.text
    assert _session_claims(resp) is None
    user = await _user_row(user_id)
    assert user is None or user.last_login_at is None
