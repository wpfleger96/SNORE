"""Day aggregate service — queries Day table and returns Pydantic models."""

from __future__ import annotations

import json
import logging

from collections.abc import Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING

from sqlalchemy import Text, select, type_coerce
from sqlalchemy import inspect as sa_inspect

from snore.database import models
from snore.exceptions import NotFoundError
from snore.services._base import ProfileScopedService, paginate
from snore.services.channel_stats import (
    REPORTED_CHANNELS,
    load_channel_histograms,
    mask_on_spans,
    pool_channel_stats,
)
from snore.services.event_service import (
    ahi_event_flags,
    apnea_seconds_by_session,
    device_reported_types,
    reported_counts,
)
from snore.services.journal_service import JournalService, NightJournalSummary
from snore.services.leak_redline import LeakSource, load_leak_redline
from snore.services.pressure_views import PressureSource, load_pressure_views
from snore.services.running_ahi import RunningAhiSource, running_ahi
from snore.services.schemas import (
    DayDetail,
    DayExperimentalMetrics,
    DayListItem,
    HealthNightSummaryRead,
    MaskOnSpan,
)
from snore.therapy_hours import effective_session_hours, parse_mask_on_segments

if TYPE_CHECKING:
    from snore.analysis.shared.versioning import NullReason

logger = logging.getLogger(__name__)

__all__ = ["DayService"]

# DayDetail fields stored on the Day row under the same name; get_day copies
# them by identity and passes only renamed, defaulted, or joined fields.
_DAY_DETAIL_IDENTITY_FIELDS = tuple(
    name
    for name in DayDetail.model_fields
    if name in sa_inspect(models.Day).column_attrs.keys()
)


def _null_fl_rera(day_date: date, reason: str) -> DayExperimentalMetrics:
    """The six FL/RERA fields all null, sharing one companion reason code."""
    return DayExperimentalMetrics(
        date=day_date,
        fl_class_ge4_pct_reason=reason,
        rera_index_reason=reason,
        rera_count_reason=reason,
    )


def _reason_value(reason: NullReason | None) -> str | None:
    """Plain-string form of a NullReason companion, or None when computable."""
    return reason.value if reason is not None else None


def _decode_stored_segments(session_id: int, stored: str | None) -> object:
    """The JSON value of a stored ``mask_on_segments``, ``None`` when it is not JSON."""
    if stored is None:
        return None
    try:
        return json.loads(stored)
    except ValueError:
        logger.warning(
            "Session %d: mask_on_segments is not valid JSON; "
            "treating segments as unknown",
            session_id,
        )
        return None


def _day_mask_on_spans(
    sessions: Sequence[tuple[int, datetime, object]],
) -> list[MaskOnSpan] | None:
    """Spans of ``(id, start_time, decoded segments)``, ``None`` if any is unknown.

    Sessions can overlap, so the spans are sorted rather than concatenated.
    """
    spans: list[MaskOnSpan] = []
    for session_id, start_time, decoded in sessions:
        session_spans = mask_on_spans(session_id, start_time, decoded)
        if session_spans is None:
            return None
        spans.extend(session_spans)
    return sorted(spans, key=lambda span: span.start)


def _day_list_item(day: models.Day, journal: NightJournalSummary | None) -> DayListItem:
    item = DayListItem.model_validate(day)
    if journal is None:
        return item
    return item.model_copy(
        update={
            "has_notes": journal.has_notes,
            "has_bookmarks": journal.has_bookmarks,
            "feeling": journal.feeling,
        }
    )


class DayService(ProfileScopedService):
    async def list_days(
        self,
        from_date: date | None = None,
        to_date: date | None = None,
        device_id: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[DayListItem], int]:
        """Return paginated list of days with optional filters."""
        query = (
            select(models.Day)
            .join(models.Device, models.Day.device_id == models.Device.id)
            .where(self._profile_filter())
        )

        if from_date is not None:
            query = query.where(models.Day.date >= from_date)
        if to_date is not None:
            query = query.where(models.Day.date <= to_date)
        if device_id is not None:
            query = query.where(models.Day.device_id == device_id)

        result, total = await paginate(
            self.db_session,
            query,
            order_by=models.Day.date.desc(),
            limit=limit,
            offset=offset,
        )
        days = result.scalars().all()
        journal = await JournalService(self.db_session, self.profile_id).summaries(
            {d.date for d in days}
        )
        items = [_day_list_item(d, journal.get(d.date)) for d in days]
        return items, total

    async def list_dates(self) -> list[date]:
        query = (
            select(models.Day.date)
            .distinct()
            .join(models.Device, models.Day.device_id == models.Device.id)
            .where(self._profile_filter())
            .order_by(models.Day.date)
        )
        rows = (await self.db_session.execute(query)).scalars().all()
        return list(rows)

    async def _select_day(self, day_date: date, device_id: int | None) -> models.Day:
        """Return the Day row for a date in the actor's profile.

        When multiple devices have Day rows on the same date (e.g. a machine-switch
        date), returns the first row ordered by device_id with a warning rather than
        raising MultipleResultsFound.  Pass device_id to select a specific device.

        Raises NotFoundError if no day exists for this date in the actor's profile.
        """
        stmt = (
            select(models.Day)
            .join(models.Device, models.Day.device_id == models.Device.id)
            .where(self._profile_filter(), models.Day.date == day_date)
        )
        if device_id is not None:
            stmt = stmt.where(models.Day.device_id == device_id)

        stmt = stmt.order_by(models.Day.device_id)

        rows = (await self.db_session.execute(stmt)).scalars().all()

        if not rows:
            if device_id is not None:
                raise NotFoundError(
                    f"No data found for device_id={device_id} on date {day_date}"
                )
            raise NotFoundError(f"No data found for date {day_date}")

        if len(rows) > 1:
            device_ids = [r.device_id for r in rows]
            logger.warning(
                f"Multiple Day rows for date {day_date}: device_ids={device_ids}; "
                f"returning device_id={rows[0].device_id}"
            )

        return rows[0]

    async def get_day(self, day_date: date, device_id: int | None = None) -> DayDetail:
        """Return detailed day record with session IDs (see ``_select_day``)."""
        day = await self._select_day(day_date, device_id)

        session_rows = (
            await self.db_session.execute(
                select(
                    models.Session.id,
                    models.Session.enabled,
                    models.Session.start_time,
                    models.Session.end_time,
                    # Selected as text: the column type's own JSON decode raises
                    # on an invalid stored value, failing the whole fetch.
                    type_coerce(models.Session.mask_on_segments, Text).label(
                        "mask_on_segments"
                    ),
                    models.Session.duration_seconds,
                    models.Statistics,
                )
                .outerjoin(
                    models.Statistics,
                    models.Statistics.session_id == models.Session.id,
                )
                .where(models.Session.day_id == day.id)
                .order_by(models.Session.start_time)
            )
        ).all()
        # Like the Day aggregates, device detail covers enabled sessions only.
        enabled_rows = [row for row in session_rows if row.enabled]
        enabled_ids = [row.id for row in enabled_rows]
        segments = {
            row.id: _decode_stored_segments(row.id, row.mask_on_segments)
            for row in enabled_rows
        }
        histograms = await load_channel_histograms(
            self.db_session, enabled_ids, REPORTED_CHANNELS
        )
        leak_redline = await load_leak_redline(
            self.db_session,
            [
                LeakSource(
                    session_id=row.id,
                    start_time=row.start_time,
                    mask_on_hours=effective_session_hours(
                        row.Statistics.usage_hours if row.Statistics else None,
                        row.duration_seconds,
                    ),
                )
                for row in enabled_rows
            ],
        )
        apnea_seconds = await apnea_seconds_by_session(self.db_session, enabled_ids)
        flags = await ahi_event_flags(self.db_session, enabled_ids)
        pressure_views = await load_pressure_views(
            self.db_session,
            [
                PressureSource.of(row.id, row.Statistics, row.duration_seconds)
                for row in enabled_rows
            ],
            flags,
        )
        running = running_ahi(
            [
                RunningAhiSource(
                    session_id=row.id,
                    start_time=row.start_time,
                    end_time=row.end_time,
                    mask_on_segments=parse_mask_on_segments(segments[row.id], row.id),
                )
                for row in enabled_rows
            ],
            flags,
        )
        spans = _day_mask_on_spans(
            [(row.id, row.start_time, segments[row.id]) for row in enabled_rows]
        )

        health_summary_row = (
            await self.db_session.execute(
                select(models.HealthNightlySummary).where(
                    models.HealthNightlySummary.profile_id == self.profile_id,
                    models.HealthNightlySummary.night_date == day_date,
                )
            )
        ).scalar_one_or_none()

        health_sleep = (
            HealthNightSummaryRead.model_validate(health_summary_row)
            if health_summary_row is not None
            else None
        )

        journal = await JournalService(self.db_session, self.profile_id).get_journal(
            day_date
        )
        reported = await device_reported_types(self.db_session, day.device_id)
        identity = {name: getattr(day, name) for name in _DAY_DETAIL_IDENTITY_FIELDS}
        return DayDetail.model_validate(
            {
                **identity,
                "avg_pressure": day.pressure_median,
                "avg_leak": day.leak_median,
                "avg_spo2": day.spo2_mean,
                "obstructive_apneas": day.obstructive_apneas or 0,
                "central_apneas": day.central_apneas or 0,
                "hypopneas": day.hypopneas or 0,
                **reported_counts(day, reported),
                "session_ids": [row.id for row in session_rows],
                "health_sleep": health_sleep,
                "channel_stats": pool_channel_stats(histograms, enabled_ids),
                "time_in_apnea_seconds": (
                    sum(apnea_seconds.values()) if enabled_ids else None
                ),
                "leak_redline": leak_redline,
                **pressure_views.model_dump(),
                "running_ahi": running,
                "mask_on_spans": spans,
                "journal": journal,
                "has_notes": journal.notes is not None,
                "has_bookmarks": bool(journal.bookmarks),
                "feeling": journal.feeling,
            }
        )

    async def get_day_experimental(
        self, day_date: date, device_id: int | None = None
    ) -> DayExperimentalMetrics:
        """Return FL / RERA-proxy metrics for the Day row ``get_day`` would select."""
        return await self._nightly_fl_rera(await self._select_day(day_date, device_id))

    async def _nightly_fl_rera(self, day: models.Day) -> DayExperimentalMetrics:
        """Read-time flow-limitation / RERA-proxy metrics for one night.

        Sourced from BreathService.get_experimental_day_summary — the same
        latest-run aggregation the experimental MCP nightly tool uses — so this
        never recomputes breath logic.  The Day row is passed through, so the
        night's Day and its sessions are each read once.

        Two distinct null-with-reason outcomes are possible:

        * An ordinary un-analyzed night (sessions exist, none with an OK
          analysis) returns a valid summary whose FL/RERA reasons are
          ``not_available`` — this is the success path, not an error.
        * A genuine lookup failure (the Day has no session owned by this
          profile, or a breath-table DB error) degrades to null values with an
          ``analysis_not_run`` reason and a warning, so this never fails on
          missing breath analysis.

        A night whose sessions are all disabled is a normal user choice: the
        breath service returns no summary, and this nulls with the same
        ``analysis_not_run`` reason without the warning.
        """
        from sqlalchemy.exc import SQLAlchemyError  # noqa: PLC0415

        from snore.analysis.shared.versioning import NullReason  # noqa: PLC0415
        from snore.services.breath_service import BreathService  # noqa: PLC0415

        day_date = day.date
        not_run = _null_fl_rera(day_date, NullReason.ANALYSIS_NOT_RUN.value)
        try:
            night = await BreathService(
                self.db_session, self.profile_id
            ).get_experimental_day_summary(day)
        except SQLAlchemyError:
            logger.warning(
                "FL/RERA nightly lookup for %s hit a breath-table DB error; "
                "returning null metrics",
                day_date,
                exc_info=True,
            )
            return not_run
        except ValueError:
            # The Day row exists but no session of this profile points at it
            # (by day_id): anomalous, so surface it rather than silently nulling.
            logger.warning(
                "FL/RERA nightly lookup for %s found no analyzable sessions; "
                "returning null metrics",
                day_date,
            )
            return not_run
        if night is None:
            return not_run

        return DayExperimentalMetrics(
            date=day_date,
            fl_class_ge4_pct=night.fl_class_ge4_pct,
            fl_class_ge4_pct_reason=_reason_value(night.fl_class_ge4_pct_reason),
            rera_index=night.rera_index,
            rera_index_reason=_reason_value(night.rera_index_reason),
            rera_count=night.rera_count,
            rera_count_reason=_reason_value(night.rera_reason),
        )
