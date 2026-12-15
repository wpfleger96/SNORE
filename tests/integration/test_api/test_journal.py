import uuid

from datetime import date, datetime

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session as DbSession

from snore.database.models import Day, Device, NightBookmark, Profile, User
from snore.services.journal_service import JournalService

JOURNAL_URL = "/api/v1/journal"
NIGHT = "2025-06-01"


def _bookmark(**overrides: object) -> dict[str, object]:
    return {
        "start_time": "2025-06-01T23:00:00",
        "end_time": "2025-06-01T23:10:00",
        "note": "mask leak",
        **overrides,
    }


class TestJournalApi:
    def test_patch_then_get_round_trips(self, api_client, test_profile):
        response = api_client.patch(
            f"{JOURNAL_URL}/{NIGHT}",
            json={"notes": "  restless  ", "feeling": 40, "weight_kg": 81.5},
        )
        assert response.status_code == 200

        journal = api_client.get(f"{JOURNAL_URL}/{NIGHT}").json()
        assert journal["notes"] == "restless"
        assert journal["feeling"] == 40
        assert journal["weight"] == {"kg": 81.5, "source": "manual"}
        assert journal["bmi"] is None

    def test_explicit_null_clears_field(self, api_client, test_profile):
        api_client.patch(f"{JOURNAL_URL}/{NIGHT}", json={"notes": "x", "feeling": 10})

        journal = api_client.patch(
            f"{JOURNAL_URL}/{NIGHT}", json={"notes": None}
        ).json()

        assert journal["notes"] is None
        assert journal["feeling"] == 10

    def test_out_of_range_values_rejected(self, api_client, test_profile):
        for body in (
            {"feeling": 101},
            {"weight_kg": 0},
            {"notes": "x" * 10_001},
            {"bmi": 20},
        ):
            response = api_client.patch(f"{JOURNAL_URL}/{NIGHT}", json=body)
            assert response.status_code == 422, body

    def test_bookmark_crud(self, api_client, test_profile):
        created = api_client.post(f"{JOURNAL_URL}/{NIGHT}/bookmarks", json=_bookmark())
        assert created.status_code == 201
        bookmark_id = created.json()["id"]

        updated = api_client.patch(
            f"{JOURNAL_URL}/bookmarks/{bookmark_id}", json={"note": None}
        )
        assert updated.status_code == 200
        assert updated.json()["note"] is None

        assert (
            api_client.delete(f"{JOURNAL_URL}/bookmarks/{bookmark_id}").status_code
            == 204
        )
        assert api_client.get(f"{JOURNAL_URL}/{NIGHT}").json()["bookmarks"] == []

    def test_inverted_bookmark_rejected(self, api_client, test_profile):
        created = api_client.post(
            f"{JOURNAL_URL}/{NIGHT}/bookmarks",
            json=_bookmark(end_time="2025-06-01T22:00:00"),
        )
        assert created.status_code == 422

        bookmark_id = api_client.post(
            f"{JOURNAL_URL}/{NIGHT}/bookmarks", json=_bookmark()
        ).json()["id"]
        for body in ({"end_time": "2025-06-01T22:00:00"}, {"start_time": None}):
            response = api_client.patch(
                f"{JOURNAL_URL}/bookmarks/{bookmark_id}", json=body
            )
            assert response.status_code == 422, body

    def test_foreign_bookmark_returns_404(
        self, api_client: TestClient, test_profile: Profile, db_session: DbSession
    ) -> None:
        user = User(
            canonical_email=f"o_{uuid.uuid4().hex[:8]}@example.com", role="member"
        )
        db_session.add(user)
        db_session.flush()
        other = Profile(user_id=user.id, name="Other")
        db_session.add(other)
        db_session.flush()
        foreign = NightBookmark(
            profile_id=other.id,
            night_date=date(2025, 6, 1),
            start_time=datetime(2025, 6, 1, 23),
            end_time=datetime(2025, 6, 1, 23),
        )
        db_session.add(foreign)
        db_session.flush()

        assert (
            api_client.delete(f"{JOURNAL_URL}/bookmarks/{foreign.id}").status_code
            == 404
        )


class TestJournalOnDays:
    def test_day_detail_and_list_carry_journal(
        self,
        api_client: TestClient,
        test_profile: Profile,
        test_device: Device,
        db_session: DbSession,
    ) -> None:
        db_session.add(
            Day(device_id=test_device.id, date=date(2025, 6, 1), session_count=1)
        )
        db_session.flush()
        api_client.patch(
            f"/api/v1/profiles/{test_profile.id}", json={"height_cm": 180.0}
        )
        api_client.patch(
            f"{JOURNAL_URL}/{NIGHT}",
            json={"notes": "x", "feeling": 60, "weight_kg": 80.0},
        )
        api_client.post(f"{JOURNAL_URL}/{NIGHT}/bookmarks", json=_bookmark())

        detail = api_client.get(f"/api/v1/days/{NIGHT}").json()
        assert detail["journal"]["bmi"] == 24.7
        assert len(detail["journal"]["bookmarks"]) == 1
        assert detail["has_notes"] and detail["has_bookmarks"]

        (item,) = api_client.get("/api/v1/days/").json()["items"]
        assert item["has_notes"] and item["has_bookmarks"]
        assert item["feeling"] == 60


class TestProfileHeight:
    def test_height_set_and_cleared(self, api_client, test_profile):
        url = f"/api/v1/profiles/{test_profile.id}"

        updated = api_client.patch(url, json={"height_cm": 175.5}).json()
        assert updated["height_cm"] == 175.5
        assert updated["height"] == {"cm": 175.5, "source": "manual"}
        (listed,) = api_client.get("/api/v1/profiles/").json()
        assert listed["height"] == {"cm": 175.5, "source": "manual"}

        cleared = api_client.patch(url, json={"height_cm": None}).json()
        assert cleared["height_cm"] is None and cleared["height"] is None
        assert api_client.patch(url, json={"height_cm": 0}).status_code == 422


async def test_mcp_nightly_summary_includes_journal(
    async_db_session, async_test_profile, async_test_device
):
    from snore.mcp.tools.summary import get_nightly_summary

    async_test_profile.height_cm = 180.0
    async_db_session.add(
        Day(device_id=async_test_device.id, date=date(2025, 6, 1), session_count=1)
    )
    await JournalService(async_db_session, async_test_profile.id).update_journal(
        date(2025, 6, 1), {"notes": "x", "feeling": 30, "weight_kg": 80.0}
    )

    result = await get_nightly_summary(
        async_db_session, date(2025, 6, 1), date(2025, 6, 1), async_test_profile.id
    )

    (night,) = result.nights
    assert (night.feeling, night.weight_kg, night.bmi, night.has_notes) == (
        30,
        80.0,
        24.7,
        True,
    )
