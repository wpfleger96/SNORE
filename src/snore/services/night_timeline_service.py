"""One night's enabled sessions on a single axis, for the Day page and MCP.

Every offset is seconds from ``night_start``, the device wall-clock start of the
night's earliest enabled session.  Disabled sessions are left out, as in the
Day aggregates.  The device is resolved like Day detail (``_select_day``): an
explicit ``device_id``, otherwise the lowest device ID with a night that date.
"""

from __future__ import annotations

import asyncio
import logging
import math

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any, Literal

import numpy as np

from sqlalchemy import Text, select, type_coerce

from snore.database import models
from snore.database.waveform_blobs import decode_channel_series, recording_gaps
from snore.exceptions import NotFoundError, UnreadableWaveformError
from snore.services._base import ProfileScopedService
from snore.services.breath.algorithms import run_starts
from snore.services.breath.dtos import CATEGORICAL_WAVEFORM_CHANNELS
from snore.services.channel_stats import mask_on_spans
from snore.services.day_service import DayService, _decode_stored_segments
from snore.services.event_lanes import (
    EVENT_LANES,
    LANE_BY_CODE,
    LARGE_LEAK_LANE,
    chart_sort_key,
)
from snore.services.leak_redline import large_leak_offsets
from snore.services.lttb import lttb_downsample
from snore.services.schemas import (
    EventLane,
    LaneCompleteness,
    LaneMarker,
    NightChannel,
    NightOverlap,
    NightSegment,
    NightSession,
    NightSpan,
    NightTimeline,
)
from snore.services.waveform_service import WaveformService

logger = logging.getLogger(__name__)

__all__ = ["NightTimelineService", "overlap_stretches", "share_budget"]

type Thinning = Literal["none", "lttb", "run_starts", "unavailable"]


def overlap_stretches(
    intervals: Sequence[tuple[int, float, float]],
) -> list[NightOverlap]:
    """Maximal stretches where two or more ``(id, start, end)`` intervals overlap.

    A new record starts whenever the set of recording sessions changes.
    """
    edges = sorted(
        {t for _, start, end in intervals for t in (start, end)},
    )
    overlaps: list[NightOverlap] = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        active = sorted(sid for sid, start, end in intervals if start < hi and end > lo)
        if len(active) < 2:
            continue
        last = overlaps[-1] if overlaps else None
        if (
            last is not None
            and last.session_ids == active
            and math.isclose(last.offset_seconds + last.duration_seconds, lo)
        ):
            last.duration_seconds = hi - last.offset_seconds
        else:
            overlaps.append(
                NightOverlap(
                    session_ids=active, offset_seconds=lo, duration_seconds=hi - lo
                )
            )
    return overlaps


def share_budget(lengths: Sequence[int], max_points: int) -> list[int]:
    """Points per run: ``max_points`` shared by length, at least 2 per run.

    A run never gets more points than it has samples.  The 2-point floor wins
    over the budget, so the total can exceed ``max_points`` by up to 2 per run.
    """
    total = sum(lengths)
    shares = [min(n, max(2, max_points * n // total)) for n in lengths]
    spare = max_points - sum(shares)
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if spare <= 0:
            break
        extra = min(spare, lengths[i] - shares[i])
        shares[i] += extra
        spare -= extra
    return shares


def _runs(ts: np.ndarray, sample_rate: float) -> list[slice]:
    """Contiguous recording runs of ascending offsets."""
    if ts.size == 0:
        return []
    cuts = (np.flatnonzero(recording_gaps(ts, sample_rate)) + 1).tolist()
    bounds = [0, *cuts, ts.size]
    return [slice(a, b) for a, b in zip(bounds, bounds[1:], strict=False)]


def _segment(
    session_id: int,
    runs: Sequence[tuple[np.ndarray, np.ndarray]],
    offset: float,
) -> NightSegment:
    """Join a session's runs into one segment, a ``None`` at each gap."""
    timestamps: list[float] = []
    values: list[float | None] = []
    for i, (ts, vs) in enumerate(runs):
        if i:
            gap_at = (timestamps[-1] + float(ts[0]) + offset) / 2
            timestamps.append(gap_at)
            values.append(None)
        timestamps.extend((ts.astype(np.float64) + offset).tolist())
        values.extend(vs.astype(np.float64).tolist())
    return NightSegment(session_id=session_id, timestamps=timestamps, values=values)


class NightTimelineService(ProfileScopedService):
    """The night timeline and per-channel night series."""

    async def _night(
        self, day_date: date, device_id: int | None
    ) -> tuple[Any, list[Any], list[int]]:
        """``(day, enabled session rows by start, other device ids)``."""
        day = await DayService(self.db_session, self.profile_id)._select_day(
            day_date, device_id
        )
        others = (
            (
                await self.db_session.execute(
                    select(models.Day.device_id)
                    .join(models.Device, models.Day.device_id == models.Device.id)
                    .where(
                        self._profile_filter(),
                        models.Day.date == day_date,
                        models.Day.device_id != day.device_id,
                    )
                    .order_by(models.Day.device_id)
                )
            )
            .scalars()
            .all()
        )
        rows = (
            await self.db_session.execute(
                select(
                    models.Session.id,
                    models.Session.enabled,
                    models.Session.start_time,
                    models.Session.duration_seconds,
                    type_coerce(models.Session.mask_on_segments, Text).label(
                        "mask_on_segments"
                    ),
                )
                .where(models.Session.day_id == day.id)
                .order_by(models.Session.start_time, models.Session.id)
            )
        ).all()
        return day, list(rows), list(others)

    async def get_timeline(
        self, day_date: date, device_id: int | None = None
    ) -> NightTimeline:
        day, rows, others = await self._night(day_date, device_id)
        enabled = [row for row in rows if row.enabled]
        excluded = len(rows) - len(enabled)
        if not enabled:
            return NightTimeline(
                date=day_date,
                device_id=day.device_id,
                other_device_ids=others,
                night_start=None,
                duration_seconds=0.0,
                sessions=[],
                excluded_session_count=excluded,
                overlaps=[],
                mask_on_spans=[],
                **await self._lanes(day.device_id, [], {}, set()),
                channels=[],
            )
        night_start: datetime = enabled[0].start_time
        offsets = {
            row.id: (row.start_time - night_start).total_seconds() for row in enabled
        }
        sessions = [
            NightSession(
                session_id=row.id,
                offset_seconds=offsets[row.id],
                duration_seconds=float(row.duration_seconds or 0.0),
            )
            for row in enabled
        ]
        end = max(s.offset_seconds + s.duration_seconds for s in sessions)
        ids = [row.id for row in enabled]
        channels = sorted(
            (
                await self.db_session.execute(
                    select(models.Waveform.waveform_type)
                    .where(models.Waveform.session_id.in_(ids))
                    .distinct()
                )
            )
            .scalars()
            .all(),
            key=chart_sort_key,
        )
        return NightTimeline(
            date=day_date,
            device_id=day.device_id,
            other_device_ids=others,
            night_start=night_start,
            duration_seconds=end,
            sessions=sessions,
            excluded_session_count=excluded,
            overlaps=overlap_stretches(
                [
                    (
                        s.session_id,
                        s.offset_seconds,
                        s.offset_seconds + s.duration_seconds,
                    )
                    for s in sessions
                ]
            ),
            mask_on_spans=self._mask_on_spans(enabled, night_start),
            **await self._lanes(day.device_id, ids, offsets, set(channels)),
            channels=channels,
        )

    @staticmethod
    def _mask_on_spans(
        rows: Sequence[Any], night_start: datetime
    ) -> list[NightSpan] | None:
        spans: list[NightSpan] = []
        for row in rows:
            session_spans = mask_on_spans(
                row.id,
                row.start_time,
                _decode_stored_segments(row.id, row.mask_on_segments),
            )
            if session_spans is None:
                return None
            spans.extend(
                NightSpan(
                    session_id=span.session_id,
                    offset_seconds=(span.start - night_start).total_seconds(),
                    duration_seconds=span.duration_seconds,
                )
                for span in session_spans
            )
        return sorted(spans, key=lambda span: span.offset_seconds)

    async def _lanes(
        self,
        device_id: int,
        session_ids: Sequence[int],
        offsets: dict[int, float],
        channels: set[str],
    ) -> dict[str, Any]:
        """``lanes`` and ``completeness`` fields of the timeline."""
        known = set(
            (
                await self.db_session.execute(
                    select(models.Event.event_type)
                    .join(models.Session, models.Session.id == models.Event.session_id)
                    .where(models.Session.device_id == device_id)
                    .distinct()
                )
            )
            .scalars()
            .all()
        )
        markers: dict[str, list[LaneMarker]] = {spec.lane: [] for spec in EVENT_LANES}
        events = (
            await self.db_session.execute(
                select(
                    models.Event.session_id,
                    models.Event.event_type,
                    models.Event.start_time,
                    models.Event.duration_seconds,
                    models.Session.start_time.label("session_start"),
                )
                .join(models.Session, models.Session.id == models.Event.session_id)
                .where(models.Event.session_id.in_(session_ids))
            )
        ).all()
        device_large_leak: set[int] = set()
        for event in events:
            spec = LANE_BY_CODE.get(event.event_type)
            if spec is None:
                continue
            start = (
                offsets[event.session_id]
                + (event.start_time - event.session_start).total_seconds()
            )
            duration = event.duration_seconds
            if spec.lane == LARGE_LEAK_LANE:
                device_large_leak.add(event.session_id)
            markers[spec.lane].append(
                LaneMarker(
                    session_id=event.session_id,
                    event_type=event.event_type,
                    kind=spec.kind,
                    # ResMed annotates a flag at the event's end (ahi_event_flags).
                    offset_seconds=start + (duration or 0.0)
                    if spec.kind == "flag"
                    else start,
                    duration_seconds=duration,
                    source="device",
                )
            )
        derived = [sid for sid in session_ids if sid not in device_large_leak]
        unavailable = False
        if "leak" in channels and derived:
            spans = await self._derived_large_leak(derived, offsets)
            unavailable = spans is None
            markers[LARGE_LEAK_LANE].extend(spans or [])
        lanes = [
            EventLane(
                lane=spec.lane,
                label=spec.label,
                kind=spec.kind,
                markers=sorted(markers[spec.lane], key=lambda m: m.offset_seconds),
            )
            for spec in EVENT_LANES
            if markers[spec.lane]
            or known.intersection(spec.codes)
            or (spec.lane == LARGE_LEAK_LANE and "leak" in channels)
        ]
        return {
            "lanes": lanes,
            "completeness": LaneCompleteness(
                derived_large_leak_truncated=False,
                derived_large_leak_unavailable=unavailable,
            ),
        }

    async def _derived_large_leak(
        self, session_ids: Sequence[int], offsets: dict[int, float]
    ) -> list[LaneMarker] | None:
        """Every Large Leak span from the leak redline, uncapped.

        ``None`` when any session's leak data is unusable: like
        ``load_leak_redline``, the others alone would be a partial lane.
        """
        spans, corrupt = await decode_channel_series(
            self.db_session,
            session_ids,
            ("leak",),
            lambda _ch, ts, vs, rate: large_leak_offsets(ts, vs, rate),
        )
        if corrupt["leak"]:
            return None
        return [
            LaneMarker(
                session_id=sid,
                event_type=LARGE_LEAK_LANE,
                kind="span",
                offset_seconds=offsets[sid] + float(start),
                duration_seconds=float(end - start),
                source="derived",
            )
            for sid, session_spans in spans["leak"].items()
            for start, end in session_spans.tolist()
        ]

    async def get_channel(
        self,
        day_date: date,
        waveform_type: str,
        *,
        max_points: int,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        device_id: int | None = None,
    ) -> NightChannel:
        """The channel across the night's enabled sessions, thinned to ``max_points``.

        Raises NotFoundError when no enabled session recorded the channel, and
        UnreadableWaveformError when any session's blob cannot be decoded: the
        rest alone would be a partial series.
        """
        day, rows, _others = await self._night(day_date, device_id)
        enabled = [row for row in rows if row.enabled]
        waveforms = WaveformService(self.db_session, self.profile_id)
        # (session_id, offset, timestamps, values, sample rate) per recording session.
        loaded: list[tuple[int, float, np.ndarray, np.ndarray, float]] = []
        meta: dict[str, Any] | None = None
        for row in enabled:
            offset = (row.start_time - enabled[0].start_time).total_seconds()
            try:
                ts, vs, row_meta = await waveforms.get_waveform_data(
                    row.id,
                    waveform_type,
                    start_seconds=None
                    if start_seconds is None
                    else start_seconds - offset,
                    end_seconds=None if end_seconds is None else end_seconds - offset,
                )
            except NotFoundError:
                continue
            except ValueError as exc:
                raise UnreadableWaveformError(
                    f"{waveform_type} data unreadable for session {row.id}"
                ) from exc
            meta = meta or row_meta
            rate = float(row_meta.get("sample_rate") or 0.0)
            loaded.append((row.id, offset, ts, vs, rate))
        if meta is None:
            raise NotFoundError(
                f"No enabled session on {day_date} recorded {waveform_type}"
            )
        # CPU-bound: run splitting, LTTB and list building, off the event loop.
        return await asyncio.to_thread(
            self._build_channel,
            loaded,
            device_id=day.device_id,
            unit=meta.get("unit") or "",
            sample_rate=float(meta.get("sample_rate") or 0.0),
            categorical=waveform_type
            in {c.value for c in CATEGORICAL_WAVEFORM_CHANNELS},
            max_points=max_points,
        )

    @classmethod
    def _build_channel(
        cls,
        loaded: list[tuple[int, float, np.ndarray, np.ndarray, float]],
        *,
        device_id: int,
        unit: str,
        sample_rate: float,
        categorical: bool,
        max_points: int,
    ) -> NightChannel:
        """Pure: thin each session's runs and build the segments."""
        sessions = [
            (sid, offset, [(ts[r], vs[r]) for r in _runs(ts, rate)])
            for sid, offset, ts, vs, rate in loaded
        ]
        total = sum(len(ts) for _, _, runs in sessions for ts, _ in runs)
        thinned, thinning = (
            cls._run_starts(sessions, sample_rate, max_points)
            if categorical
            else cls._lttb(sessions, max_points)
        )
        segments = [
            _segment(sid, runs, offset) for sid, offset, runs in thinned if runs
        ]
        return NightChannel(
            device_id=device_id,
            unit=unit,
            sample_rate=sample_rate,
            categorical=categorical,
            segments=segments,
            total_samples=total,
            returned_samples=sum(len(ts) for _, _, runs in thinned for ts, _ in runs),
            thinning=thinning,
            too_dense=thinning == "unavailable",
        )

    @staticmethod
    def _lttb(
        sessions: list[tuple[int, float, list[tuple[np.ndarray, np.ndarray]]]],
        max_points: int,
    ) -> tuple[list[tuple[int, float, list[tuple[np.ndarray, np.ndarray]]]], Thinning]:
        lengths = [len(ts) for _, _, runs in sessions for ts, _ in runs]
        if sum(lengths) <= max_points:
            return sessions, "none"
        shares = iter(share_budget(lengths, max_points))
        out = []
        reduced = False
        for sid, offset, runs in sessions:
            kept = []
            for ts, vs in runs:
                share = next(shares)
                if len(ts) <= share:
                    kept.append((ts, vs))
                else:
                    kept.append(lttb_downsample(ts, vs, share))
                    reduced = True
            out.append((sid, offset, kept))
        # The per-run floor can keep every sample; then nothing was lost.
        return out, "lttb" if reduced else "none"

    @staticmethod
    def _run_starts(
        sessions: list[tuple[int, float, list[tuple[np.ndarray, np.ndarray]]]],
        sample_rate: float,
        max_points: int,
    ) -> tuple[list[tuple[int, float, list[tuple[np.ndarray, np.ndarray]]]], Thinning]:
        if sum(len(ts) for _, _, runs in sessions for ts, _ in runs) <= max_points:
            return sessions, "none"
        out = [
            (sid, offset, [run_starts(ts, vs, sample_rate) for ts, vs in runs])
            for sid, offset, runs in sessions
        ]
        if sum(len(ts) for _, _, runs in out for ts, _ in runs) > max_points:
            # Thinning further would invent a code sequence the device never produced.
            return [], "unavailable"
        return out, "run_starts"
