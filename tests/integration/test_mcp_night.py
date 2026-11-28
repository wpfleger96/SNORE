from datetime import date, datetime, timedelta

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
