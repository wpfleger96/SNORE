"""Daily Search: find nights whose device numbers and own data meet every condition.

Device conditions filter ``Day`` rows in SQL, so a night recorded on two devices
matches when one device meets all of them, and the result names that device.
Journal values (feeling, weight, BMI) are compared after resolving them through
``JournalService.summaries``, the same code the Day pages show, so search and
display cannot disagree on a typed-vs-Apple weight or a rounded BMI.
"""

from __future__ import annotations

import operator

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

from sqlalchemy import select

from snore.database import models
from snore.services._base import ProfileScopedService
from snore.services.journal_service import JournalService, NightJournalSummary
from snore.services.schemas import (
    DayListItem,
    NightSearchResult,
    NumberCondition,
    TextCondition,
)

__all__ = ["DaySearchService", "SearchCondition"]

SearchCondition = NumberCondition | TextCondition

_OPS: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "=": operator.eq,
    "!=": operator.ne,
}
_JOURNAL_KEYS = {"has_notes", "has_bookmarks", "feeling"}
_DEVICE_COLUMNS = {
    "ahi": models.Day.ahi,
    "hours_used": models.Day.total_therapy_hours,
    "leak_95th": models.Day.leak_95th,
    "leak_median": models.Day.leak_median,
}


class DaySearchService(ProfileScopedService):
    async def search(
        self,
        conditions: Sequence[SearchCondition],
        *,
        from_date: date | None = None,
        to_date: date | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[NightSearchResult], int]:
        """Return one page of matching nights, newest first, and the match count."""
        query = (
            select(models.Day)
            .join(models.Device, models.Day.device_id == models.Device.id)
            .where(self._profile_filter())
            .order_by(models.Day.date.desc(), models.Day.device_id)
        )
        if from_date is not None:
            query = query.where(models.Day.date >= from_date)
        if to_date is not None:
            query = query.where(models.Day.date <= to_date)
        for condition in conditions:
            if (
                isinstance(condition, NumberCondition)
                and condition.field in _DEVICE_COLUMNS
            ):
                column = _DEVICE_COLUMNS[condition.field]
                query = query.where(_OPS[condition.op](column, condition.value))
            elif isinstance(condition, TextCondition) and condition.op == "contains":
                query = query.where(models.Day.date.in_(self._text_nights(condition)))
        days = (await self.db_session.execute(query)).scalars().all()

        journal = await JournalService(self.db_session, self.profile_id).summaries(
            {d.date for d in days}
        )
        matches = [
            _result(day, journal.get(day.date, NightJournalSummary()))
            for day in days
            if all(
                _journal_matches(c, journal.get(day.date, NightJournalSummary()))
                for c in conditions
            )
        ]
        return matches[offset : offset + limit], len(matches)

    def _text_nights(self, condition: TextCondition) -> Any:
        """Night dates whose notes, or any bookmark note, contain the text."""
        model, column = (
            (models.NightJournal, models.NightJournal.notes)
            if condition.field == "notes"
            else (models.NightBookmark, models.NightBookmark.note)
        )
        return select(model.night_date).where(
            model.profile_id == self.profile_id,
            column.icontains(condition.value, autoescape=True),
        )


def _journal_matches(condition: SearchCondition, journal: NightJournalSummary) -> bool:
    """Whether the night's own data meets a condition SQL did not already apply."""
    if isinstance(condition, TextCondition):
        if condition.op == "contains":
            return True
        return (
            journal.has_notes if condition.field == "notes" else journal.has_bookmarks
        )
    if condition.field in _DEVICE_COLUMNS:
        return True
    value = getattr(journal, condition.field)
    return value is not None and bool(_OPS[condition.op](value, condition.value))


def _result(day: models.Day, journal: NightJournalSummary) -> NightSearchResult:
    return NightSearchResult(
        **DayListItem.model_validate(day).model_dump(exclude=_JOURNAL_KEYS),
        has_notes=journal.has_notes,
        has_bookmarks=journal.has_bookmarks,
        feeling=journal.feeling,
        leak_median=day.leak_median,
        leak_95th=day.leak_95th,
        weight_kg=journal.weight_kg,
        bmi=journal.bmi,
    )
