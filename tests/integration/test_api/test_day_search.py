from datetime import date

import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session as DbSession

from snore.database.models import Day, Device, Profile

URL = "/api/v1/days/search"


def _day(db: DbSession, device: Device, night: str, **values: float) -> None:
    db.add(
        Day(
            device_id=device.id,
            date=date.fromisoformat(night),
            session_count=1,
            **values,
        )
    )
    db.flush()


def _search(client: TestClient, *conditions: dict) -> list[tuple[str, int]]:
    response = client.post(URL, json={"conditions": list(conditions)})
    assert response.status_code == 200, response.text
    return [(i["date"], i["device_id"]) for i in response.json()["items"]]


@pytest.fixture
def second_device(db_session: DbSession, test_profile: Profile) -> Device:
    device = Device(
        profile_id=test_profile.id,
        manufacturer="ResMed",
        model="AirSense",
        serial_number="SECOND",
    )
    db_session.add(device)
    db_session.flush()
    return device


class TestDaySearch:
    def test_device_and_journal_conditions_combine(
        self, api_client, db_session, test_device
    ):
        _day(db_session, test_device, "2025-06-01", ahi=3.0, total_therapy_hours=7.0)
        _day(db_session, test_device, "2025-06-02", ahi=8.0, total_therapy_hours=7.0)
        _day(db_session, test_device, "2025-06-03", ahi=2.0, total_therapy_hours=7.0)
        api_client.patch("/api/v1/journal/2025-06-01", json={"feeling": 80})
        api_client.patch("/api/v1/journal/2025-06-02", json={"feeling": 80})

        assert _search(
            api_client,
            {"field": "ahi", "op": "<", "value": 5},
            {"field": "feeling", "op": ">=", "value": 70},
        ) == [("2025-06-01", test_device.id)]

    def test_night_on_two_devices_matches_device_meeting_all(
        self, api_client, db_session, test_device, second_device
    ):
        _day(db_session, test_device, "2025-06-01", ahi=1.0, leak_95th=40.0)
        _day(db_session, second_device, "2025-06-01", ahi=9.0, leak_95th=5.0)

        assert (
            _search(
                api_client,
                {"field": "ahi", "op": "<", "value": 5},
                {"field": "leak_95th", "op": "<", "value": 24},
            )
            == []
        )
        assert _search(api_client, {"field": "leak_95th", "op": "<", "value": 24}) == [
            ("2025-06-01", second_device.id)
        ]

    def test_notes_and_bookmarks_text(self, api_client, db_session, test_device):
        _day(db_session, test_device, "2025-06-01")
        _day(db_session, test_device, "2025-06-02")
        api_client.patch("/api/v1/journal/2025-06-01", json={"notes": "New Mask 100%"})
        api_client.post(
            "/api/v1/journal/2025-06-02/bookmarks",
            json={
                "start_time": "2025-06-02T23:00:00",
                "end_time": "2025-06-02T23:05:00",
                "note": "big leak",
            },
        )

        assert _search(
            api_client, {"field": "notes", "op": "contains", "value": "mask 100%"}
        ) == [("2025-06-01", test_device.id)]
        assert _search(
            api_client, {"field": "notes", "op": "contains", "value": "%"}
        ) == [("2025-06-01", test_device.id)]
        assert _search(api_client, {"field": "bookmarks", "op": "exists"}) == [
            ("2025-06-02", test_device.id)
        ]
        assert _search(
            api_client, {"field": "bookmarks", "op": "contains", "value": "LEAK"}
        ) == [("2025-06-02", test_device.id)]

    def test_bmi_at_rounding_boundary_agrees_with_display(
        self, api_client, db_session, test_profile, test_device
    ):
        _day(db_session, test_device, "2025-06-01")
        api_client.patch(f"/api/v1/profiles/{test_profile.id}", json={"height_cm": 180})
        # 80 / 1.8^2 = 24.69..., shown as 24.7.
        api_client.patch("/api/v1/journal/2025-06-01", json={"weight_kg": 80.0})
        assert api_client.get("/api/v1/journal/2025-06-01").json()["bmi"] == 24.7

        assert _search(api_client, {"field": "bmi", "op": ">=", "value": 24.7}) == [
            ("2025-06-01", test_device.id)
        ]
        assert _search(api_client, {"field": "bmi", "op": "<", "value": 24.7}) == []

    def test_weight_at_exact_threshold_matches_inclusive_ops(
        self, api_client, db_session, test_device
    ):
        _day(db_session, test_device, "2025-06-01")
        api_client.patch("/api/v1/journal/2025-06-01", json={"weight_kg": 80.0})
        night = [("2025-06-01", test_device.id)]

        for op, expected in ((">=", night), ("=", night), ("<", [])):
            condition = {"field": "weight_kg", "op": op, "value": 80}
            assert _search(api_client, condition) == expected

    def test_weight_carried_from_earlier_weigh_in_matches(
        self, api_client, db_session, test_device
    ):
        for night in ("2025-06-01", "2025-06-02", "2025-06-05"):
            _day(db_session, test_device, night)
        api_client.patch("/api/v1/journal/2025-06-02", json={"weight_kg": 80.0})

        assert _search(api_client, {"field": "weight_kg", "op": "=", "value": 80}) == [
            ("2025-06-05", test_device.id),
            ("2025-06-02", test_device.id),
        ]

    def test_night_without_value_never_matches(
        self, api_client, db_session, test_device
    ):
        _day(db_session, test_device, "2025-06-01")

        assert (
            _search(api_client, {"field": "weight_kg", "op": "!=", "value": 80}) == []
        )
        assert _search(api_client, {"field": "ahi", "op": "!=", "value": 1}) == []

    def test_result_carries_matched_values_and_pages(
        self, api_client, db_session, test_device
    ):
        for night in ("2025-06-01", "2025-06-02", "2025-06-03"):
            _day(db_session, test_device, night, ahi=1.0, leak_95th=12.5)

        page = api_client.post(
            URL,
            json={
                "conditions": [{"field": "ahi", "op": "<", "value": 5}],
                "limit": 2,
                "offset": 1,
                "from_date": "2025-06-01",
            },
        ).json()

        assert page["total"] == 3
        assert [i["date"] for i in page["items"]] == ["2025-06-02", "2025-06-01"]
        assert page["items"][0]["leak_95th"] == 12.5

    @pytest.mark.parametrize(
        "body",
        [
            {"conditions": []},
            {"conditions": [{"field": "ahi", "op": "<", "value": 1}] * 11},
            {"conditions": [{"field": "pressure", "op": "<", "value": 1}]},
            {"conditions": [{"field": "ahi", "op": "contains", "value": "x"}]},
            {"conditions": [{"field": "notes", "op": "<", "value": 1}]},
            {"conditions": [{"field": "notes", "op": "contains"}]},
            {"conditions": [{"field": "notes", "op": "exists", "value": "x"}]},
        ],
    )
    def test_invalid_conditions_rejected(self, api_client, test_profile, body):
        assert api_client.post(URL, json=body).status_code == 422


async def test_mcp_search_nights_matches_rest(
    async_db_session, async_test_profile, async_test_device
):
    from snore.mcp.tools.search import search_nights
    from snore.services.schemas import NumberCondition

    for night, ahi in ((date(2025, 6, 1), 2.0), (date(2025, 6, 2), 9.0)):
        async_db_session.add(
            Day(device_id=async_test_device.id, date=night, session_count=1, ahi=ahi)
        )
    await async_db_session.flush()

    result = await search_nights(
        async_db_session,
        async_test_profile.id,
        [NumberCondition(field="ahi", op="<", value=5)],
    )

    assert result.total_nights == 1
    assert [(n.date, n.device_id) for n in result.nights] == [
        (date(2025, 6, 1), async_test_device.id)
    ]
