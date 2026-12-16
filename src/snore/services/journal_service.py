"""The user's own data for each night: notes, feeling, weight and bookmarks.

Rows are keyed by profile and noon-split night date, never by Day, so they
outlive device changes and re-imports.  BMI is derived on read from the
night's weight and the profile's height, as OSCAR does
(``daily.cpp:2275-2279``), and is never stored.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import date, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from snore.database import models
from snore.exceptions import NotFoundError
from snore.parsers.apple_health.normalize import BODY_MASS_TYPE, HEIGHT_TYPE
from snore.services._base import ProfileScopedService
from snore.services.schemas import (
    JournalWeight,
    NightBookmarkRead,
    NightJournalRead,
    NightJournalSummary,
    ProfileHeight,
)

__all__ = [
    "JournalService",
    "NightJournalSummary",
    "calculate_bmi",
    "resolve_height",
]

# Every resolver picks the same sample: the latest start, then the newest row.
_LATEST_FIRST = (models.HealthSample.start_time.desc(), models.HealthSample.id.desc())
_JOURNAL_FIELDS = frozenset({"notes", "feeling", "weight_kg"})
_BOOKMARK_FIELDS = frozenset({"start_time", "end_time", "note"})


def calculate_bmi(weight_kg: float | None, height_cm: float | None) -> float | None:
    """Return BMI rounded to one decimal, or None when either input is missing."""
    if weight_kg is None or not height_cm:
        return None
    height_m = height_cm / 100
    return round(weight_kg / (height_m * height_m), 1)


async def resolve_height(
    db_session: AsyncSession, profile: models.Profile
) -> ProfileHeight | None:
    """The height BMI uses: the typed one, else the latest Apple Health height."""
    if profile.height_cm is not None:
        return ProfileHeight(cm=profile.height_cm, source="manual")
    apple_cm = (
        await db_session.execute(
            select(models.HealthSample.value_num)
            .where(
                models.HealthSample.profile_id == profile.id,
                models.HealthSample.record_type == HEIGHT_TYPE,
            )
            .order_by(*_LATEST_FIRST)
            .limit(1)
        )
    ).scalar_one_or_none()
    return ProfileHeight(cm=apple_cm, source="apple_health") if apple_cm else None


def _night_weight(
    manual_kg: float | None, apple_kg: float | None
) -> JournalWeight | None:
    """The typed weight wins; the night's latest Apple Health weight fills in."""
    if manual_kg is not None:
        return JournalWeight(kg=manual_kg, source="manual")
    if apple_kg is not None:
        return JournalWeight(kg=apple_kg, source="apple_health")
    return None


class JournalService(ProfileScopedService):
    """Read and edit one profile's per-night journal and bookmarks."""

    async def get_journal(self, night_date: date) -> NightJournalRead:
        """Return the night's journal; an untouched night has every field empty."""
        entry = await self._entry(night_date)
        bookmarks = (
            (
                await self.db_session.execute(
                    select(models.NightBookmark)
                    .where(
                        models.NightBookmark.profile_id == self.profile_id,
                        models.NightBookmark.night_date == night_date,
                    )
                    .order_by(models.NightBookmark.start_time, models.NightBookmark.id)
                )
            )
            .scalars()
            .all()
        )
        weight = _night_weight(
            entry.weight_kg if entry else None,
            (await self._apple_weights([night_date])).get(night_date),
        )
        return NightJournalRead(
            notes=entry.notes if entry else None,
            feeling=entry.feeling if entry else None,
            weight=weight,
            bmi=calculate_bmi(weight.kg if weight else None, await self._height_cm()),
            bookmarks=[NightBookmarkRead.model_validate(b) for b in bookmarks],
        )

    async def update_journal(
        self, night_date: date, updates: Mapping[str, Any]
    ) -> NightJournalRead:
        """Apply PATCH updates (explicit None clears); an all-empty row is deleted."""
        unknown = set(updates) - _JOURNAL_FIELDS
        if unknown:
            raise ValueError(f"unexpected journal fields: {sorted(unknown)}")
        entry = await self._entry(night_date)
        if entry is None:
            entry = models.NightJournal(
                profile_id=self.profile_id, night_date=night_date
            )
            self.db_session.add(entry)
        for key, value in updates.items():
            setattr(entry, key, value)
        if all(getattr(entry, key) is None for key in _JOURNAL_FIELDS):
            if entry in self.db_session.new:
                self.db_session.expunge(entry)
            else:
                await self.db_session.delete(entry)
        await self.db_session.flush()
        return await self.get_journal(night_date)

    async def summaries(
        self, night_dates: Collection[date]
    ) -> dict[date, NightJournalSummary]:
        """Return the journal summary of each given night that has journal data."""
        if not night_dates:
            return {}
        entries = (
            (
                await self.db_session.execute(
                    select(models.NightJournal).where(
                        models.NightJournal.profile_id == self.profile_id,
                        models.NightJournal.night_date.in_(night_dates),
                    )
                )
            )
            .scalars()
            .all()
        )
        bookmarked = set(
            (
                await self.db_session.execute(
                    select(models.NightBookmark.night_date)
                    .distinct()
                    .where(
                        models.NightBookmark.profile_id == self.profile_id,
                        models.NightBookmark.night_date.in_(night_dates),
                    )
                )
            ).scalars()
        )
        by_night = {e.night_date: e for e in entries}
        apple = await self._apple_weights(night_dates)
        height_cm = await self._height_cm()
        result = {}
        for night_date in by_night.keys() | bookmarked | apple.keys():
            entry = by_night.get(night_date)
            weight = _night_weight(
                entry.weight_kg if entry else None, apple.get(night_date)
            )
            weight_kg = weight.kg if weight else None
            result[night_date] = NightJournalSummary(
                feeling=entry.feeling if entry else None,
                weight_kg=weight_kg,
                bmi=calculate_bmi(weight_kg, height_cm),
                has_notes=entry is not None and entry.notes is not None,
                has_bookmarks=night_date in bookmarked,
            )
        return result

    async def create_bookmark(
        self,
        night_date: date,
        *,
        start_time: datetime,
        end_time: datetime,
        note: str | None = None,
    ) -> NightBookmarkRead:
        bookmark = models.NightBookmark(
            profile_id=self.profile_id,
            night_date=night_date,
            start_time=start_time,
            end_time=end_time,
            note=note,
        )
        self.db_session.add(bookmark)
        await self.db_session.flush()
        return NightBookmarkRead.model_validate(bookmark)

    async def update_bookmark(
        self, bookmark_id: int, updates: Mapping[str, Any]
    ) -> NightBookmarkRead:
        """Apply PATCH updates. Raises ValueError when the range would be inverted."""
        unknown = set(updates) - _BOOKMARK_FIELDS
        if unknown:
            raise ValueError(f"unexpected bookmark fields: {sorted(unknown)}")
        bookmark = await self._owned_bookmark(bookmark_id)
        for key, value in updates.items():
            setattr(bookmark, key, value)
        if bookmark.end_time < bookmark.start_time:
            raise ValueError("end_time must not be before start_time")
        await self.db_session.flush()
        return NightBookmarkRead.model_validate(bookmark)

    async def delete_bookmark(self, bookmark_id: int) -> None:
        await self.db_session.delete(await self._owned_bookmark(bookmark_id))
        await self.db_session.flush()

    async def _entry(self, night_date: date) -> models.NightJournal | None:
        return (
            await self.db_session.execute(
                select(models.NightJournal).where(
                    models.NightJournal.profile_id == self.profile_id,
                    models.NightJournal.night_date == night_date,
                )
            )
        ).scalar_one_or_none()

    async def _height_cm(self) -> float | None:
        """The resolved height BMI uses, as the profile endpoints report it."""
        profile = await self.db_session.get(models.Profile, self.profile_id)
        height = await resolve_height(self.db_session, profile) if profile else None
        return height.cm if height else None

    async def _apple_weights(self, night_dates: Collection[date]) -> dict[date, float]:
        """Each night's latest Apple Health weight, for nights that have one."""
        rows = (
            await self.db_session.execute(
                select(models.HealthSample.night_date, models.HealthSample.value_num)
                .where(
                    models.HealthSample.profile_id == self.profile_id,
                    models.HealthSample.record_type == BODY_MASS_TYPE,
                    models.HealthSample.night_date.in_(night_dates),
                )
                .order_by(models.HealthSample.start_time, models.HealthSample.id)
            )
        ).all()
        # Ascending order, so the latest sample of each night is written last.
        return {row.night_date: row.value_num for row in rows}

    async def _owned_bookmark(self, bookmark_id: int) -> models.NightBookmark:
        """Foreign id → NotFoundError, not 403, matching MaskLogService."""
        bookmark = (
            await self.db_session.execute(
                select(models.NightBookmark).where(
                    models.NightBookmark.id == bookmark_id,
                    models.NightBookmark.profile_id == self.profile_id,
                )
            )
        ).scalar_one_or_none()
        if bookmark is None:
            raise NotFoundError(f"Bookmark {bookmark_id} not found")
        return bookmark
