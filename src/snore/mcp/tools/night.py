"""get_night_timeline / render_night: a whole night on one axis.

Both use ``NightTimelineService``, so the device, enabled sessions, event lanes
and thinning match the web Day page.
"""

from __future__ import annotations

import asyncio
import math

from datetime import date
from typing import TYPE_CHECKING, Any, get_args

from fastmcp import Context
from fastmcp.utilities.types import Image
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.schemas import WaveformType
from snore.exceptions import NotFoundError, UnreadableWaveformError
from snore.mcp.errors import ValidationError
from snore.mcp.tools._scaffold import _runtime, _scope_and_run, tool_error_boundary
from snore.services.night_timeline_service import NightTimelineService
from snore.services.schemas import NightChannel, NightTimeline

if TYPE_CHECKING:
    from fastmcp import FastMCP

DEFAULT_CHANNELS = ("flow", "therapy_pressure", "leak", "fl")


async def get_night_timeline(
    db_session: AsyncSession,
    night_date: date,
    profile_id: int,
    device_id: int | None = None,
) -> NightTimeline:
    try:
        return await NightTimelineService(db_session, profile_id).get_timeline(
            night_date, device_id
        )
    except NotFoundError as exc:
        raise ValidationError(str(exc)) from None


async def load_night(
    db_session: AsyncSession,
    night_date: date,
    profile_id: int,
    *,
    device_id: int | None,
    channels: list[str],
    offset_start: float | None,
    offset_end: float | None,
    max_points: int,
) -> tuple[NightTimeline, list[tuple[str, NightChannel | None]], tuple[float, float]]:
    """The timeline, each recorded requested channel, and the drawn window.

    A channel is ``None`` when some session's data for it is unreadable.
    """
    unknown = sorted(set(channels) - set(get_args(WaveformType)))
    if unknown:
        raise ValidationError(f"Unknown channels: {', '.join(unknown)}")
    service = NightTimelineService(db_session, profile_id)
    timeline = await get_night_timeline(db_session, night_date, profile_id, device_id)
    for bound in (offset_start, offset_end):
        if bound is not None and (not math.isfinite(bound) or bound < 0):
            raise ValidationError("offsets must be finite and ≥ 0")
    if (
        offset_start is not None
        and offset_end is not None
        and offset_end <= offset_start
    ):
        raise ValidationError("offset_start must be before offset_end")
    if timeline.night_start is None:
        return timeline, [], (0.0, 0.0)
    window = (
        offset_start if offset_start is not None else 0.0,
        offset_end if offset_end is not None else timeline.duration_seconds,
    )
    if window[0] < 0 or window[1] <= window[0]:
        raise ValidationError("offset_start must be ≥ 0 and before offset_end")
    loaded: list[tuple[str, NightChannel | None]] = []
    for name in channels:
        if name not in timeline.channels:
            continue
        try:
            channel: NightChannel | None = await service.get_channel(
                night_date,
                name,
                max_points=max_points,
                start_seconds=window[0],
                end_seconds=window[1],
                device_id=timeline.device_id,
            )
        except UnreadableWaveformError:
            channel = None
        loaded.append((name, channel))
    return timeline, loaded, window


def register(mcp: FastMCP) -> None:
    from snore.mcp.validation import parse_date  # noqa: PLC0415

    @mcp.tool(name="get_night_timeline")
    @tool_error_boundary
    async def get_night_timeline_tool(
        ctx: Context, date: str, device_id: int | None = None
    ) -> dict[str, Any]:
        """Return one night's enabled sessions and device event lanes on one axis, as the web Day page draws them.

        Offsets are seconds from ``night_start``. Disabled sessions are excluded and
        counted. Lanes follow OSCAR's Daily order and include every event type the
        device has reported, empty on nights without one. Flags sit at the event's
        end; spans at their start. Large Leak with ``source`` ``"derived"`` comes from
        the 24 L/min leak redline. Without ``device_id`` the lowest device ID is used;
        ``other_device_ids`` lists the rest.

        Args:
            date: Night date (YYYY-MM-DD); sessions before noon belong to the previous
                date.
            device_id: Optional device ID.
        """
        return await _scope_and_run(
            ctx,
            get_night_timeline,
            tool_name="get_night_timeline",
            night_date=parse_date(date, "date"),
            device_id=device_id,
        )

    @mcp.tool()
    @tool_error_boundary
    async def render_night(
        ctx: Context,
        date: str,
        device_id: int | None = None,
        channels: list[str] | None = None,
        offset_start: float | None = None,
        offset_end: float | None = None,
        max_points: int = 1500,
    ) -> Image:
        """PNG of a whole therapy night: device event lanes, then one panel per channel, on wall-clock time.

        No window cap; mask-off time is shaded; a channel with unreadable data is labelled, not drawn. ``trigger_cycle`` draws as steps, or a
        note when its code changes exceed ``max_points``. The title names the device,
        other devices, overlaps and excluded disabled sessions.

        Args:
            date: Night date (YYYY-MM-DD).
            device_id: Optional device ID.
            channels: As in ``get_waveform``. Default [flow, therapy_pressure, leak, fl].
            offset_start: Seconds from the night's start. Default 0.
            offset_end: Seconds from the night's start. Default the night's end.
            max_points: Per-channel point target (100-10000).
        """
        from snore.mcp.rendering import render_night as _render  # noqa: PLC0415

        if not 100 <= max_points <= 10000:
            raise ValidationError("max_points must be between 100 and 10000")
        runtime = _runtime(ctx)
        async with runtime.scope_provider() as db:
            timeline, loaded, window = await load_night(
                db,
                parse_date(date, "date"),
                runtime.profile_id,
                device_id=device_id,
                channels=list(channels or DEFAULT_CHANNELS),
                offset_start=offset_start,
                offset_end=offset_end,
                max_points=max_points,
            )
        png = await asyncio.to_thread(_render, timeline, loaded, window)
        return Image(data=png, format="png")
