"""REST shape of the device channel statistics and mask-on spans."""

from datetime import date, datetime

import numpy as np
import pytest

from sqlalchemy import text
from sqlalchemy.orm import Session as DbSession

from snore.database.models import Day, Session, Waveform
from snore.services.channel_stats import COMPUTED_CHANNELS, COMPUTED_LEAD_IN_SECONDS
from snore.services.schemas import DeviceChannelStats

_NIGHT = date(2025, 3, 1)


def _add_channel(
    db_session: DbSession, session: Session, channel: str, values: list[float]
) -> None:
    start = COMPUTED_LEAD_IN_SECONDS if channel in COMPUTED_CHANNELS else 0.0
    pairs = [(start + i * 2.0, value) for i, value in enumerate(values)]
    db_session.add(
        Waveform(
            session_id=session.id,
            waveform_type=channel,
            sample_rate=0.5,
            data_blob=np.array(pairs, dtype=np.float32).tobytes(),
            sample_count=len(values),
        )
    )
    db_session.flush()


@pytest.fixture
def night(db_session, test_device, test_session_factory):
    """One session on a Day row, with FL, snore and RR channels and two mask-on segments."""
    day = Day(
        device_id=test_device.id,
        date=_NIGHT,
        session_count=1,
        total_therapy_hours=8.0,
    )
    db_session.add(day)
    db_session.flush()
    session = test_session_factory(
        test_device.id, start_time=datetime(2025, 3, 1, 22, 0), ahi_device=3.1
    )
    session.day_id = day.id
    session.mask_on_segments = [[0.0, 3600.0], [5400.0, 9000.0]]
    db_session.flush()
    _add_channel(db_session, session, "fl", [-0.01, 0.0, 0.5])
    _add_channel(db_session, session, "snore", [0.0, 2.0])
    _add_channel(db_session, session, "rr", [12.0, 16.0])
    return session


# Channels the night has no waveform for serialize as null.
_EXPECTED_STATS = {
    **dict.fromkeys(DeviceChannelStats.model_fields),
    "device_flg_min": 0.0,
    "device_flg_median": 0.25,
    "device_flg_95th": 0.5,
    "device_flg_99_5th": 0.5,
    "device_flg_max": 0.5,
    "snore_min": 0.0,
    "snore_median": 1.0,
    "snore_95th": 2.0,
    "snore_99_5th": 2.0,
    "snore_max": 2.0,
    "respiratory_rate_min": 12.0,
    "respiratory_rate_median": 14.0,
    "respiratory_rate_95th": 16.0,
    "respiratory_rate_99_5th": 16.0,
    "respiratory_rate_max": 16.0,
}


def _expected_spans(session_id: int) -> list[dict[str, object]]:
    return [
        {
            "session_id": session_id,
            "start": "2025-03-01T22:00:00",
            "end": "2025-03-01T23:00:00",
            "duration_seconds": 3600.0,
        },
        {
            "session_id": session_id,
            "start": "2025-03-01T23:30:00",
            "end": "2025-03-02T00:30:00",
            "duration_seconds": 3600.0,
        },
    ]


def test_session_detail_serializes_channels_and_spans(api_client, night):
    response = api_client.get(f"/api/v1/sessions/{night.id}")

    assert response.status_code == 200
    data = response.json()
    assert data["channel_stats"] == _EXPECTED_STATS
    assert data["mask_on_spans"] == _expected_spans(night.id)
    assert data["statistics"]["ahi_device"] == pytest.approx(3.1)


def test_session_without_channels_or_segments_serializes_nulls(
    api_client, test_device, test_session_factory
):
    session = test_session_factory(
        test_device.id, start_time=datetime(2025, 3, 1, 22, 0)
    )

    data = api_client.get(f"/api/v1/sessions/{session.id}").json()

    assert data["channel_stats"] is None
    assert data["mask_on_spans"] is None


def test_day_detail_serializes_channels_and_spans(api_client, night):
    response = api_client.get(f"/api/v1/days/{_NIGHT}")

    assert response.status_code == 200
    data = response.json()
    assert data["channel_stats"] == _EXPECTED_STATS
    assert data["mask_on_spans"] == _expected_spans(night.id)


def test_list_items_carry_no_channel_detail(api_client, night):
    days = api_client.get("/api/v1/days/").json()
    sessions = api_client.get("/api/v1/sessions/").json()

    assert not {"channel_stats", "mask_on_spans"} & set(days["items"][0])
    assert not {"channel_stats", "mask_on_spans"} & set(sessions["items"][0])


def test_periods_serialize_channel_percentiles(api_client, night):
    response = api_client.get("/api/v1/stats/periods", params={"period_type": "month"})

    assert response.status_code == 200
    [period] = response.json()
    assert period["device_flg_95th"] == 0.5
    assert period["snore_95th"] == 2.0


def test_trends_carry_no_channel_series(api_client, night):
    response = api_client.get("/api/v1/stats/trends", params={"period_type": "month"})

    assert response.status_code == 200
    assert not {"device_flg_95th", "snore_95th"} & set(response.json())


def test_patch_omits_channel_stats_and_keeps_spans(api_client, night):
    response = api_client.patch(f"/api/v1/sessions/{night.id}", json={"enabled": False})

    assert response.status_code == 200
    data = response.json()
    assert data["enabled"] is False
    assert data["channel_stats"] is None
    assert data["mask_on_spans"] == _expected_spans(night.id)


def test_segments_past_the_last_datetime_serialize_null_spans(
    api_client, db_session, night
):
    night.mask_on_segments = [[0, 1e12]]
    db_session.flush()

    session = api_client.get(f"/api/v1/sessions/{night.id}")
    day = api_client.get(f"/api/v1/days/{_NIGHT}")

    assert session.status_code == 200
    assert session.json()["mask_on_spans"] is None
    assert day.status_code == 200
    assert day.json()["mask_on_spans"] is None


def test_day_with_a_session_of_unknown_segments_serializes_null_spans(
    api_client, db_session, night
):
    night.mask_on_segments = None
    db_session.flush()

    assert api_client.get(f"/api/v1/days/{_NIGHT}").json()["mask_on_spans"] is None


def test_day_with_invalid_stored_segments_json_returns_200(
    api_client, db_session, night, caplog
):
    db_session.execute(
        text("UPDATE sessions SET mask_on_segments = :stored WHERE id = :id"),
        {"stored": "{not json", "id": night.id},
    )

    with caplog.at_level("WARNING", logger="snore.services.day_service"):
        response = api_client.get(f"/api/v1/days/{_NIGHT}")

    assert response.status_code == 200
    data = response.json()
    assert data["mask_on_spans"] is None
    assert data["channel_stats"] == _EXPECTED_STATS
    assert f"Session {night.id}" in caplog.text


def _expected_leak_redline(session_id: int) -> dict[str, object]:
    # Leak samples [10, 30, 30, 5] every 2 s: one span from 2 s to 6 s.
    return {
        "leak_above_24_pct": 50.0,
        "large_leak_pct": round(100 * 4 / (8 * 3600), 2),
        "large_leak_span_count": 1,
        "large_leak_spans": [
            {
                "session_id": session_id,
                "offset_seconds": 2.0,
                "start": "2025-03-01T22:00:02",
                "end": "2025-03-01T22:00:06",
                "duration_seconds": 4.0,
            }
        ],
    }


def test_session_and_day_detail_serialize_leak_redline(api_client, db_session, night):
    _add_channel(db_session, night, "leak", [10.0, 30.0, 30.0, 5.0])

    session = api_client.get(f"/api/v1/sessions/{night.id}").json()
    day = api_client.get(f"/api/v1/days/{_NIGHT}").json()

    # No usage hours are stored, so the 8 h session span is the mask-on time.
    assert session["leak_redline"] == _expected_leak_redline(night.id)
    assert day["leak_redline"] == _expected_leak_redline(night.id)


def test_leak_redline_is_null_without_leak_channel_and_on_patch(
    api_client, db_session, night
):
    day = api_client.get(f"/api/v1/days/{_NIGHT}").json()
    _add_channel(db_session, night, "leak", [30.0])
    patched = api_client.patch(f"/api/v1/sessions/{night.id}", json={"enabled": True})

    assert day["leak_redline"] is None
    assert patched.json()["leak_redline"] is None


def test_list_items_carry_no_leak_redline(api_client, db_session, night):
    _add_channel(db_session, night, "leak", [30.0])

    days = api_client.get("/api/v1/days/").json()
    sessions = api_client.get("/api/v1/sessions/").json()

    assert "leak_redline" not in days["items"][0]
    assert "leak_redline" not in sessions["items"][0]


def test_leak_with_unusable_sample_times_serializes_null(api_client, db_session, night):
    db_session.add(
        Waveform(
            session_id=night.id,
            waveform_type="leak",
            sample_rate=0.5,
            data_blob=np.array(
                [(0.0, 30.0), (float("nan"), 30.0)], dtype=np.float32
            ).tobytes(),
            sample_count=2,
        )
    )
    db_session.flush()

    session = api_client.get(f"/api/v1/sessions/{night.id}")
    day = api_client.get(f"/api/v1/days/{_NIGHT}")

    assert (session.status_code, day.status_code) == (200, 200)
    assert session.json()["leak_redline"] is None
    assert day.json()["leak_redline"] is None


def test_records_rank_nights_by_flg_95th(
    api_client, db_session, test_device, test_session_factory, night
):
    """A second night with a lower FLG 95th ranks best; disabled sessions are left out."""
    day = Day(
        device_id=test_device.id,
        date=date(2025, 3, 2),
        session_count=2,
        total_therapy_hours=8.0,
    )
    db_session.add(day)
    db_session.flush()
    for start, enabled, values in [
        (datetime(2025, 3, 2, 22, 0), True, [0.0, 0.1]),
        (datetime(2025, 3, 3, 2, 0), False, [0.9]),
    ]:
        session = test_session_factory(test_device.id, start_time=start)
        session.day_id = day.id
        session.enabled = enabled
        _add_channel(db_session, session, "fl", values)

    response = api_client.get("/api/v1/stats/records")

    assert response.status_code == 200
    assert response.json()["flow_limitation"] == {
        "best": [["2025-03-02", 0.1], ["2025-03-01", 0.5]],
        "worst": [["2025-03-01", 0.5], ["2025-03-02", 0.1]],
    }


def test_records_prefer_fl_event_index_over_flg(
    api_client, db_session, test_device, test_session_factory, night
):
    """A night with device FL events ranks by events per hour, not its FLG 95th."""
    day = Day(
        device_id=test_device.id,
        date=date(2025, 3, 2),
        session_count=1,
        total_therapy_hours=8.0,
    )
    db_session.add(day)
    db_session.flush()
    session = test_session_factory(
        test_device.id, start_time=datetime(2025, 3, 2, 22, 0), flow_limitations=16
    )
    session.day_id = day.id
    _add_channel(db_session, session, "fl", [0.0, 0.1])

    response = api_client.get("/api/v1/stats/records")

    assert response.status_code == 200
    assert response.json()["flow_limitation"]["worst"] == [
        ["2025-03-02", 2.0],
        ["2025-03-01", 0.5],
    ]
