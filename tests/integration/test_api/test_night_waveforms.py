"""GET /days/{date}/timeline and GET /days/{date}/waveforms/{type}."""

import uuid

from datetime import date, datetime, timedelta

import numpy as np
import pytest

from sqlalchemy.orm import Session as OrmSession

from snore.database.models import Day, Device, Event, Session, Waveform

NIGHT = date(2024, 3, 1)
START = datetime(2024, 3, 1, 22, 0)


def _day(db: OrmSession, device: Device, night: date = NIGHT) -> Day:
    day = Day(device_id=device.id, date=night, session_count=1, total_therapy_hours=1)
    db.add(day)
    db.flush()
    return day


def _session(
    db: OrmSession,
    device: Device,
    day: Day,
    start: datetime,
    seconds: float,
    *,
    enabled: bool = True,
    segments: list[list[float]] | None = None,
) -> Session:
    session = Session(
        device_id=device.id,
        day_id=day.id,
        device_session_id=f"sess_{uuid.uuid4().hex[:8]}",
        start_time=start,
        end_time=start + timedelta(seconds=seconds),
        duration_seconds=seconds,
        enabled=enabled,
        mask_on_segments=segments if segments is not None else [[0.0, seconds]],
    )
    db.add(session)
    db.flush()
    return session


def _waveform(
    db: OrmSession,
    session: Session,
    channel: str,
    timestamps: np.ndarray,
    values: np.ndarray,
    rate: float,
) -> None:
    blob = np.column_stack([timestamps, values]).astype(np.float32).tobytes()
    db.add(
        Waveform(
            session_id=session.id,
            waveform_type=channel,
            sample_rate=rate,
            unit="L/min",
            data_blob=blob,
            sample_count=len(timestamps),
        )
    )
    db.flush()


def _event(
    db: OrmSession,
    session: Session,
    code: str,
    offset: float,
    duration: float | None,
) -> None:
    db.add(
        Event(
            session_id=session.id,
            event_type=code,
            start_time=session.start_time + timedelta(seconds=offset),
            duration_seconds=duration,
        )
    )
    db.flush()


def _ramp(n: int, rate: float, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=np.float64) / rate


def _lane(timeline: dict, lane: str) -> dict:
    return next(entry for entry in timeline["lanes"] if entry["lane"] == lane)


def _points(channel: dict) -> int:
    return sum(
        sum(v is not None for v in segment["values"]) for segment in channel["segments"]
    )


class TestTimeline:
    def test_two_sessions_share_one_axis_and_disabled_is_excluded(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        first = _session(db_session, test_device, day, START, 3600)
        _session(
            db_session,
            test_device,
            day,
            START + timedelta(minutes=30),
            600,
            enabled=False,
        )
        second = _session(
            db_session, test_device, day, START + timedelta(hours=2), 1800
        )

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        assert body["device_id"] == test_device.id
        assert body["night_start"] == START.isoformat()
        assert [s["session_id"] for s in body["sessions"]] == [first.id, second.id]
        assert body["sessions"][1]["offset_seconds"] == 7200
        assert body["duration_seconds"] == 9000
        assert body["excluded_session_count"] == 1
        assert body["overlaps"] == []
        assert [s["offset_seconds"] for s in body["mask_on_spans"]] == [0, 7200]

    def test_flag_sits_at_event_end_and_null_duration_at_start(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 3600)
        _event(db_session, session, "OA", 100.0, 12.0)
        _event(db_session, session, "H", 200.0, None)
        _event(db_session, session, "CAA", 300.0, 10.0)

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        [oa] = _lane(body, "OA")["markers"]
        assert (oa["kind"], oa["offset_seconds"], oa["duration_seconds"]) == (
            "flag",
            112.0,
            12.0,
        )
        [hypopnea] = _lane(body, "H")["markers"]
        assert hypopnea["offset_seconds"] == 200.0
        [central] = _lane(body, "CA")["markers"]
        assert central["event_type"] == "CAA"

    def test_lanes_follow_contract_order_and_keep_device_known_empty_lanes(
        self, api_client, db_session, test_device
    ):
        earlier = _day(db_session, test_device, date(2024, 2, 1))
        old = _session(db_session, test_device, earlier, datetime(2024, 2, 1, 22), 600)
        _event(db_session, old, "CA", 10.0, 10.0)
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 3600)
        _event(db_session, session, "H", 50.0, None)
        _event(db_session, session, "OA", 60.0, 10.0)

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        assert [lane["lane"] for lane in body["lanes"]] == ["CA", "OA", "H"]
        assert _lane(body, "CA")["markers"] == []

    def test_large_leak_derived_spans_are_uncapped_and_device_ll_wins(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        derived = _session(db_session, test_device, day, START, 3600)
        # 600 one-sample spans above the 24 L/min redline.
        n = 1200
        leak = np.where(np.arange(n) % 2 == 0, 30.0, 0.0)
        _waveform(db_session, derived, "leak", _ramp(n, 0.5), leak, 0.5)
        recorded = _session(
            db_session, test_device, day, START + timedelta(hours=1), 3600
        )
        _waveform(db_session, recorded, "leak", _ramp(n, 0.5), leak, 0.5)
        _event(db_session, recorded, "LL", 30.0, 60.0)

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        markers = _lane(body, "LL")["markers"]
        derived_markers = [m for m in markers if m["source"] == "derived"]
        device_markers = [m for m in markers if m["source"] == "device"]
        assert len(derived_markers) == 600
        assert {m["session_id"] for m in derived_markers} == {derived.id}
        assert [(m["session_id"], m["kind"]) for m in device_markers] == [
            (recorded.id, "span")
        ]
        assert device_markers[0]["offset_seconds"] == 3630.0
        assert body["completeness"]["derived_large_leak_truncated"] is False
        assert body["completeness"]["derived_large_leak_unavailable"] is False

    def test_device_ll_without_leak_waveform_still_shows(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 3600)
        _event(db_session, session, "LL", 30.0, 60.0)

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        assert [m["source"] for m in _lane(body, "LL")["markers"]] == ["device"]

    def test_three_overlapping_sessions_name_every_session_per_stretch(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        a = _session(db_session, test_device, day, START, 300)
        b = _session(db_session, test_device, day, START + timedelta(seconds=100), 300)
        c = _session(db_session, test_device, day, START + timedelta(seconds=200), 300)

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        assert body["overlaps"] == [
            {
                "session_ids": [a.id, b.id],
                "offset_seconds": 100,
                "duration_seconds": 100,
            },
            {
                "session_ids": [a.id, b.id, c.id],
                "offset_seconds": 200,
                "duration_seconds": 100,
            },
            {
                "session_ids": [b.id, c.id],
                "offset_seconds": 300,
                "duration_seconds": 100,
            },
        ]

    def test_unknown_mask_segments_give_null_spans(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 3600)
        session.mask_on_segments = None
        db_session.flush()

        body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

        assert body["mask_on_spans"] is None

    def test_two_devices_resolve_lowest_and_explicit_choice(
        self, api_client, db_session, test_device, test_profile
    ):
        other = Device(
            profile_id=test_profile.id,
            manufacturer="ResMed",
            model="X",
            serial_number="2",
        )
        db_session.add(other)
        db_session.flush()
        for device in (test_device, other):
            day = _day(db_session, device)
            _session(db_session, device, day, START, 600)
        low, high = sorted((test_device.id, other.id))

        default = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()
        chosen = api_client.get(
            f"/api/v1/days/{NIGHT}/timeline?device_id={high}"
        ).json()
        detail = api_client.get(f"/api/v1/days/{NIGHT}").json()

        assert (default["device_id"], default["other_device_ids"]) == (low, [high])
        assert (chosen["device_id"], chosen["other_device_ids"]) == (high, [low])
        assert detail["device_id"] == default["device_id"]

    def test_unknown_date_is_404(self, api_client):
        assert api_client.get(f"/api/v1/days/{NIGHT}/timeline").status_code == 404


class TestNightWaveform:
    def test_sessions_are_segments_and_recording_gap_is_null(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        first = _session(db_session, test_device, day, START, 600)
        ts = np.concatenate([_ramp(10, 0.5), _ramp(10, 0.5, start=200)])
        _waveform(db_session, first, "leak", ts, np.ones(20), 0.5)
        second = _session(db_session, test_device, day, START + timedelta(hours=1), 600)
        _waveform(db_session, second, "leak", _ramp(5, 0.5), np.ones(5), 0.5)

        body = api_client.get(f"/api/v1/days/{NIGHT}/waveforms/leak").json()

        assert [s["session_id"] for s in body["segments"]] == [first.id, second.id]
        values = body["segments"][0]["values"]
        assert values.count(None) == 1 and values[10] is None
        assert body["segments"][1]["timestamps"][0] == 3600.0
        assert (body["thinning"], body["total_samples"], body["returned_samples"]) == (
            "none",
            25,
            25,
        )

    def test_lttb_shares_budget_and_many_short_runs_keep_two_points(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 10_000)
        # 51 two-sample runs separated by gaps.
        ts = np.concatenate([_ramp(2, 0.5, start=100.0 * i) for i in range(51)])
        _waveform(db_session, session, "leak", ts, np.ones(102), 0.5)
        _waveform(
            db_session, session, "flow", _ramp(5000, 25), np.sin(np.arange(5000)), 25
        )

        short = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/leak?max_points=100"
        ).json()
        long = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/flow?max_points=100"
        ).json()

        assert (short["thinning"], short["returned_samples"]) == ("none", 102)
        assert (long["thinning"], long["returned_samples"]) == ("lttb", 100)

    def test_categorical_run_starts_keep_one_sample_runs_or_report_unavailable(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 600)
        codes = np.zeros(1000)
        codes[500] = 3  # one-sample code run
        codes[700:710] = 1
        _waveform(db_session, session, "trigger_cycle", _ramp(1000, 25), codes, 25)

        fits = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/trigger_cycle?max_points=100"
        ).json()

        assert fits["categorical"] is True
        assert fits["thinning"] == "run_starts"
        assert 3.0 in fits["segments"][0]["values"]

        dense = np.arange(1000) % 2
        session2 = _session(
            db_session, test_device, day, START + timedelta(hours=1), 600
        )
        _waveform(db_session, session2, "trigger_cycle", _ramp(1000, 25), dense, 25)
        too_dense = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/trigger_cycle?max_points=100"
        ).json()

        assert (
            too_dense["thinning"],
            too_dense["too_dense"],
            too_dense["segments"],
        ) == (
            "unavailable",
            True,
            [],
        )

    def test_window_across_sessions_returns_only_inside_samples(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        for hour in (0, 1):
            session = _session(
                db_session, test_device, day, START + timedelta(hours=hour), 3600
            )
            _waveform(db_session, session, "leak", _ramp(1800, 0.5), np.ones(1800), 0.5)

        body = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/leak?start_seconds=3590&end_seconds=3610"
        ).json()
        empty = api_client.get(
            f"/api/v1/days/{NIGHT}/waveforms/leak?start_seconds=90000&end_seconds=90010"
        ).json()

        stamps = [t for s in body["segments"] for t in s["timestamps"]]
        assert (
            min(stamps) >= 3590 and max(stamps) <= 3610 and len(body["segments"]) == 2
        )
        assert (empty["segments"], empty["thinning"]) == ([], "none")

    def test_channel_missing_from_one_session_gives_one_segment(
        self, api_client, db_session, test_device
    ):
        day = _day(db_session, test_device)
        _session(db_session, test_device, day, START, 600)
        second = _session(db_session, test_device, day, START + timedelta(hours=1), 600)
        _waveform(db_session, second, "leak", _ramp(5, 0.5), np.ones(5), 0.5)

        body = api_client.get(f"/api/v1/days/{NIGHT}/waveforms/leak").json()

        assert [s["session_id"] for s in body["segments"]] == [second.id]
        assert api_client.get(f"/api/v1/days/{NIGHT}/waveforms/flow").status_code == 404

    @pytest.mark.parametrize(
        "query",
        [
            "start_seconds=10&end_seconds=5",
            "start_seconds=-1",
            "end_seconds=inf",
            "max_points=5",
        ],
    )
    def test_bad_bounds_are_rejected(self, api_client, db_session, test_device, query):
        day = _day(db_session, test_device)
        session = _session(db_session, test_device, day, START, 600)
        _waveform(db_session, session, "leak", _ramp(5, 0.5), np.ones(5), 0.5)

        assert (
            api_client.get(f"/api/v1/days/{NIGHT}/waveforms/leak?{query}").status_code
            == 422
        )

    def test_unknown_channel_is_422(self, api_client):
        assert api_client.get(f"/api/v1/days/{NIGHT}/waveforms/nope").status_code == 422


async def test_mcp_timeline_equals_rest_timeline(
    api_client, async_db_session, db_session, test_device, test_profile
):
    from snore.mcp.tools.night import get_night_timeline

    day = _day(db_session, test_device)
    session = _session(db_session, test_device, day, START, 600)
    _event(db_session, session, "OA", 10.0, 10.0)

    rest = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()
    mcp = await get_night_timeline(async_db_session, NIGHT, test_profile.id)

    assert mcp.model_dump(mode="json") == rest


def test_session_detail_carries_its_own_device(
    api_client, db_session, test_device, test_profile
):
    other = Device(
        profile_id=test_profile.id, manufacturer="ResMed", model="X", serial_number="2"
    )
    db_session.add(other)
    db_session.flush()
    sessions = {}
    for device in (test_device, other):
        sessions[device.id] = _session(
            db_session, device, _day(db_session, device), START, 600
        )

    for device_id, session in sessions.items():
        body = api_client.get(f"/api/v1/sessions/{session.id}").json()
        assert (body["device_id"], body["therapy_day"]) == (device_id, str(NIGHT))


@pytest.mark.parametrize("blob", [b"\x00\x01\x02", b""], ids=["corrupt", "empty"])
@pytest.mark.parametrize("good_sessions", [0, 1])
def test_corrupt_leak_makes_derived_large_leak_unavailable_for_night(
    api_client, db_session, test_device, good_sessions, blob
):
    day = _day(db_session, test_device)
    leak = np.where(np.arange(20) % 2 == 0, 30.0, 0.0)
    for i in range(good_sessions):
        good = _session(
            db_session, test_device, day, START + timedelta(hours=3 + i), 600
        )
        _waveform(db_session, good, "leak", _ramp(20, 0.5), leak, 0.5)
    bad = _session(db_session, test_device, day, START, 600)
    db_session.add(
        Waveform(
            session_id=bad.id,
            waveform_type="leak",
            sample_rate=0.5,
            unit="L/min",
            data_blob=blob,
            sample_count=20,
        )
    )
    recorded = _session(db_session, test_device, day, START + timedelta(hours=1), 600)
    _event(db_session, recorded, "LL", 30.0, 60.0)
    db_session.flush()

    body = api_client.get(f"/api/v1/days/{NIGHT}/timeline").json()

    assert body["completeness"]["derived_large_leak_unavailable"] is True
    assert [m["source"] for m in _lane(body, "LL")["markers"]] == ["device"]
    leak = api_client.get(f"/api/v1/days/{NIGHT}/waveforms/leak")
    assert leak.status_code == 422
    assert leak.json()["detail"] == f"leak data unreadable for session {bad.id}"


async def test_health_answers_while_whole_night_flow_is_thinned(
    api_client, db_session, test_device
):
    import asyncio
    import threading

    import httpx

    from snore.services.night_timeline_service import NightTimelineService
    from snore.services.waveform_service import clear_waveform_array_cache

    day = _day(db_session, test_device)
    session = _session(db_session, test_device, day, START, 30_000)
    n = 720_000  # one 8 h flow night at 25 Hz
    _waveform(db_session, session, "flow", _ramp(n, 25), np.sin(np.arange(n) / 50), 25)
    db_session.commit()
    clear_waveform_array_cache()

    building, release = threading.Event(), threading.Event()
    build = NightTimelineService._build_channel.__func__

    def gated(cls, *args, **kwargs):
        building.set()
        release.wait(timeout=10)
        return build(cls, *args, **kwargs)

    transport = httpx.ASGITransport(app=api_client.app)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(NightTimelineService, "_build_channel", classmethod(gated))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            flow = asyncio.create_task(c.get(f"/api/v1/days/{NIGHT}/waveforms/flow"))
            assert await asyncio.to_thread(building.wait, 10)
            health = await asyncio.wait_for(c.get("/health"), timeout=5)
            assert not flow.done()  # answered while the flow build was running
            release.set()
            body = (await flow).json()

    assert health.status_code == 200
    assert body["thinning"] == "lttb"
