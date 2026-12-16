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

from snore.database import models
from snore.exceptions import NotFoundError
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

_JOURNAL_FIELDS = frozenset({"notes", "feeling", "weight_kg"})
_BOOKMARK_FIELDS = frozenset({"start_time", "end_time", "note"})


def calculate_bmi(weight_kg: float | None, height_cm: float | None) -> float | None:
    """Return BMI rounded to one decimal, or None when either input is missing."""
    if weight_kg is None or not height_cm:
        return None
    height_m = height_cm / 100
    return round(weight_kg / (height_m * height_m), 1)


def resolve_height(profile: models.Profile) -> ProfileHeight | None:
    """The height BMI uses: the hand-entered one (Apple Health fallback comes later)."""
    if profile.height_cm is None:
        return None
    return ProfileHeight(cm=profile.height_cm, source="manual")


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
        weight_kg = entry.weight_kg if entry else None
        return NightJournalRead(
            notes=entry.notes if entry else None,
            feeling=entry.feeling if entry else None,
            weight=(
                JournalWeight(kg=weight_kg, source="manual")
                if weight_kg is not None
                else None
            ),
            bmi=calculate_bmi(weight_kg, await self._height_cm()),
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
        height_cm = await self._height_cm()
        result = {
            e.night_date: NightJournalSummary(
                feeling=e.feeling,
                weight_kg=e.weight_kg,
                bmi=calculate_bmi(e.weight_kg, height_cm),
                has_notes=e.notes is not None,
                has_bookmarks=e.night_date in bookmarked,
            )
            for e in entries
        }
        for night_date in bookmarked - result.keys():
            result[night_date] = NightJournalSummary(has_bookmarks=True)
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
        height = resolve_height(profile) if profile else None
        return height.cm if height else None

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
