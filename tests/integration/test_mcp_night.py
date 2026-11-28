from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from snore.mcp.errors import ValidationError
from snore.mcp.rendering import render_night
from snore.mcp.tools.night import get_night_timeline, load_night
from tests.integration.test_api.test_night_waveforms import (
    _day,
    _event,
    _ramp,
    _session,
    _waveform,
)

NIGHT = date(2024, 3, 1)
START = datetime(2024, 3, 1, 22, 0)


@pytest.fixture
def seeded(db_session, test_device):
    day = _day(db_session, test_device)
    session = _session(db_session, test_device, day, START, 3600)
    _waveform(db_session, session, "flow", _ramp(2000, 25), np.sin(np.arange(2000)), 25)
    _event(db_session, session, "OA", 10.0, 10.0)
    _session(
        db_session, test_device, day, START + timedelta(hours=2), 600, enabled=False
    )
    db_session.commit()
    return session


async def test_render_night_returns_png_with_disabled_excluded(
    async_db_session, test_profile, seeded
):
    timeline, channels, window = await load_night(
        async_db_session,
        NIGHT,
        test_profile.id,
        device_id=None,
        channels=["flow", "leak"],
        offset_start=None,
        offset_end=None,
        max_points=500,
    )

    assert timeline.excluded_session_count == 1
    assert [name for name, _ in channels] == ["flow"]
    assert window == (0.0, 3600.0)
    assert render_night(timeline, channels, window).startswith(b"\x89PNG")


async def test_unknown_channel_and_bad_window_are_validation_errors(
    async_db_session, test_profile, seeded
):
    with pytest.raises(ValidationError):
        await load_night(
            async_db_session,
            NIGHT,
            test_profile.id,
            device_id=None,
            channels=["nope"],
            offset_start=None,
            offset_end=None,
            max_points=500,
        )
    with pytest.raises(ValidationError):
        await load_night(
            async_db_session,
            NIGHT,
            test_profile.id,
            device_id=None,
            channels=["flow"],
            offset_start=50,
            offset_end=10,
            max_points=500,
        )


async def test_missing_night_is_validation_error(async_db_session, test_profile):
    with pytest.raises(ValidationError):
        await get_night_timeline(async_db_session, NIGHT, test_profile.id)


async def test_render_night_tool_on_all_disabled_night_returns_empty_png(
    async_db_session, async_test_profile, async_test_device
):
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    import fastmcp

    from snore.database.models import Day, Session
    from snore.mcp.server import StaticRuntime, make_server

    day = Day(
        device_id=async_test_device.id,
        date=NIGHT,
        session_count=1,
        total_therapy_hours=0,
    )
    async_db_session.add(day)
    await async_db_session.flush()
    async_db_session.add(
        Session(
            device_id=async_test_device.id,
            day_id=day.id,
            device_session_id="off",
            start_time=START,
            end_time=START + timedelta(hours=1),
            duration_seconds=3600,
            enabled=False,
        )
    )
    await async_db_session.flush()

    @asynccontextmanager
    async def _scope():
        yield async_db_session

    @asynccontextmanager
    async def _lifespan(*_a, **_k):
        yield StaticRuntime(
            base_scope_provider=_scope, profile_id=async_test_profile.id
        )

    with patch("snore.mcp.server._lifespan", _lifespan):
        async with fastmcp.Client(make_server()) as client:
            result = await client.call_tool("render_night", {"date": str(NIGHT)})
            bad = await client.call_tool(
                "render_night",
                {"date": str(NIGHT), "offset_start": 5, "offset_end": 1},
                raise_on_error=False,
            )

    assert result.content[0].type == "image"
    assert bad.is_error


async def _call_render_night(
    async_db_session: Any, profile_id: int, *arguments: dict[str, Any]
) -> tuple[list[Any], list[Any]]:
    """Each ``render_night`` call through the registered tool, and its figures."""
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    import fastmcp

    from snore.mcp import rendering
    from snore.mcp.server import StaticRuntime, make_server

    figures: list[Any] = []
    build = rendering._build_night_figure

    def spy(*args: Any) -> Any:
        figures.append(build(*args))
        return figures[-1]

    @asynccontextmanager
    async def _scope():
        yield async_db_session

    @asynccontextmanager
    async def _lifespan(*_a, **_k):
        yield StaticRuntime(base_scope_provider=_scope, profile_id=profile_id)

    with (
        patch("snore.mcp.server._lifespan", _lifespan),
        patch.object(rendering, "_build_night_figure", spy),
    ):
        async with fastmcp.Client(make_server()) as client:
            results = [
                await client.call_tool("render_night", args, raise_on_error=False)
                for args in arguments
            ]
    return results, figures


@pytest.mark.parametrize("good_sessions", [0, 1])
async def test_render_night_default_channels_with_corrupt_leak_draws_the_rest(
    async_db_session, db_session, test_device, test_profile, good_sessions
):
    from snore.database.models import Waveform
    from snore.mcp.rendering import LARGE_LEAK_UNAVAILABLE_NOTE, UNREADABLE_NOTE
    from snore.services.waveform_service import clear_waveform_array_cache

    day = _day(db_session, test_device)
    bad = _session(db_session, test_device, day, START, 600)
    _waveform(db_session, bad, "flow", _ramp(100, 25), np.sin(np.arange(100)), 25)
    db_session.add(
        Waveform(
            session_id=bad.id,
            waveform_type="leak",
            sample_rate=0.5,
            unit="L/min",
            data_blob=b"\x00\x01\x02",
            sample_count=20,
        )
    )
    recorded = _session(db_session, test_device, day, START + timedelta(hours=1), 600)
    _event(db_session, recorded, "LL", 30.0, 60.0)
    for i in range(good_sessions):
        good = _session(
            db_session, test_device, day, START + timedelta(hours=2 + i), 600
        )
        _waveform(db_session, good, "leak", _ramp(20, 0.5), np.full(20, 30.0), 0.5)
    db_session.commit()
    clear_waveform_array_cache()  # decode from the blob, as a cold process does

    [result], [fig] = await _call_render_night(
        async_db_session, test_profile.id, {"date": str(NIGHT)}
    )

    assert not result.is_error
    assert result.content[0].type == "image"
    lane_ax, flow_ax, leak_ax = fig.axes
    assert lane_ax.get_title(loc="right") == LARGE_LEAK_UNAVAILABLE_NOTE
    assert len(lane_ax.patches) == 1  # the device's Large Leak span, no derived ones
    assert flow_ax.lines
    assert not leak_ax.lines
    assert [t.get_text() for t in leak_ax.texts] == [UNREADABLE_NOTE]


async def test_render_night_tool_bounds_on_all_disabled_night(
    async_db_session, db_session, test_device, test_profile
):
    day = _day(db_session, test_device)
    _session(db_session, test_device, day, START, 600, enabled=False)
    db_session.commit()
    date_arg = {"date": str(NIGHT)}

    results, _ = await _call_render_night(
        async_db_session,
        test_profile.id,
        {**date_arg, "offset_end": 0},
        {**date_arg, "offset_start": 0, "offset_end": 0},
        {**date_arg, "offset_start": "inf"},
        {**date_arg, "offset_end": "nan"},
        {**date_arg, "offset_start": 0},
        date_arg,
    )

    assert [r.is_error for r in results] == [True, True, True, True, True, False]
