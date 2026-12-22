"""Unit tests for JournalService and BMI."""

import uuid

from datetime import date, datetime

import pytest

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from snore.database.models import NightBookmark, NightJournal, Profile, User
from snore.exceptions import NotFoundError
from snore.services.database_service import DatabaseService
from snore.services.journal_service import JournalService, calculate_bmi

NIGHT = date(2025, 6, 1)


async def _count(
    db: AsyncSession, model: type[NightJournal | NightBookmark], profile_id: int
) -> int:
    return (
        await db.execute(
            select(func.count())
            .select_from(model)
            .where(model.profile_id == profile_id)
        )
    ).scalar_one()


async def _make_profile(db: AsyncSession) -> Profile:
    user = User(canonical_email=f"j_{uuid.uuid4().hex[:8]}@example.com", role="member")
    db.add(user)
    await db.flush()
    profile = Profile(user_id=user.id, name="Other")
    db.add(profile)
    await db.flush()
    return profile


class TestCalculateBmi:
    def test_weight_and_height_rounds_to_one_decimal(self):
        assert calculate_bmi(80.0, 180.0) == 24.7

    @pytest.mark.parametrize(("weight", "height"), [(None, 180.0), (80.0, None)])
    def test_missing_input_returns_none(self, weight, height):
        assert calculate_bmi(weight, height) is None


class TestJournal:
    async def test_untouched_night_empty(self, async_db_session, async_test_profile):
        journal = await JournalService(
            async_db_session, async_test_profile.id
        ).get_journal(NIGHT)
        assert journal.model_dump() == {
            "notes": None,
            "feeling": None,
            "weight": None,
            "bmi": None,
            "bookmarks": [],
        }

    async def test_update_with_height_returns_manual_weight_and_bmi(
        self, async_db_session, async_test_profile
    ):
        async_test_profile.height_cm = 175.5
        service = JournalService(async_db_session, async_test_profile.id)

        journal = await service.update_journal(
            NIGHT, {"notes": "slept well", "feeling": 70, "weight_kg": 80.0}
        )

        assert journal.notes == "slept well"
        assert journal.feeling == 70
        assert journal.weight is not None
        assert journal.weight.model_dump() == {
            "kg": 80.0,
            "source": "manual",
            "night_date": NIGHT,
        }
        assert journal.bmi == 26.0

    async def test_clearing_every_field_deletes_row(
        self, async_db_session, async_test_profile
    ):
        service = JournalService(async_db_session, async_test_profile.id)
        await service.update_journal(NIGHT, {"notes": "x", "feeling": 0})

        journal = await service.update_journal(NIGHT, {"notes": None, "feeling": None})

        assert journal.notes is None and journal.feeling is None
        assert await _count(async_db_session, NightJournal, async_test_profile.id) == 0

    async def test_clearing_one_field_keeps_others(
        self, async_db_session, async_test_profile
    ):
        service = JournalService(async_db_session, async_test_profile.id)
        await service.update_journal(NIGHT, {"notes": "x", "feeling": 0})

        journal = await service.update_journal(NIGHT, {"notes": None})

        assert journal.feeling == 0

    async def test_summaries_cover_journal_and_bookmark_only_nights(
        self, async_db_session, async_test_profile
    ):
        service = JournalService(async_db_session, async_test_profile.id)
        other_night = date(2025, 6, 2)
        await service.update_journal(NIGHT, {"notes": "x", "feeling": 50})
        await service.create_bookmark(
            other_night,
            start_time=datetime(2025, 6, 2, 23),
            end_time=datetime(2025, 6, 2, 23, 5),
        )

        summaries = await service.summaries({NIGHT, other_night, date(2025, 6, 3)})

        assert summaries[NIGHT].has_notes and summaries[NIGHT].feeling == 50
        assert not summaries[NIGHT].has_bookmarks
        assert summaries[other_night].has_bookmarks
        assert not summaries[other_night].has_notes
        assert date(2025, 6, 3) not in summaries


class TestWeightCarriesForward:
    async def test_night_uses_latest_earlier_weigh_in(
        self, async_db_session, async_test_profile
    ):
        async_test_profile.height_cm = 180.0
        service = JournalService(async_db_session, async_test_profile.id)
        first, second = date(2025, 6, 3), date(2025, 6, 10)
        await service.update_journal(first, {"weight_kg": 80.0})
        await service.update_journal(second, {"weight_kg": 90.0})

        nights = [date(2025, 6, d) for d in (2, 3, 9, 10, 30)]
        summaries = await service.summaries(nights)

        assert nights[0] not in summaries
        assert [
            (summaries[n].weight_kg, summaries[n].weight_night_date, summaries[n].bmi)
            for n in nights[1:]
        ] == [
            (80.0, first, 24.7),
            (80.0, first, 24.7),
            (90.0, second, 27.8),
            (90.0, second, 27.8),
        ]
        for night in nights:
            journal = await service.get_journal(night)
            summary = summaries.get(night)
            assert (journal.weight.kg if journal.weight else None) == (
                summary.weight_kg if summary else None
            )
            assert journal.bmi == (summary.bmi if summary else None)

    async def test_same_number_records_new_weigh_in(
        self, async_db_session, async_test_profile
    ):
        service = JournalService(async_db_session, async_test_profile.id)
        await service.update_journal(NIGHT, {"weight_kg": 80.0})
        later = date(2025, 6, 5)

        journal = await service.update_journal(later, {"weight_kg": 80.0})

        assert journal.weight is not None and journal.weight.night_date == later

    async def test_other_profiles_weigh_in_not_used(
        self, async_db_session, async_test_profile
    ):
        other = await _make_profile(async_db_session)
        await JournalService(async_db_session, other.id).update_journal(
            NIGHT, {"weight_kg": 80.0}
        )

        service = JournalService(async_db_session, async_test_profile.id)

        assert await service.latest_weight() is None
        assert await service.summaries([date(2025, 6, 5)]) == {}


class TestBookmarks:
    async def test_update_inverting_range_raises(
        self, async_db_session, async_test_profile
    ):
        service = JournalService(async_db_session, async_test_profile.id)
        bookmark = await service.create_bookmark(
            NIGHT, start_time=datetime(2025, 6, 1, 23), end_time=datetime(2025, 6, 2, 1)
        )

        with pytest.raises(ValueError, match="end_time"):
            await service.update_bookmark(
                bookmark.id, {"start_time": datetime(2025, 6, 2, 2)}
            )

    async def test_foreign_bookmark_not_found(
        self, async_db_session, async_test_profile
    ):
        other = await _make_profile(async_db_session)
        bookmark = await JournalService(async_db_session, other.id).create_bookmark(
            NIGHT, start_time=datetime(2025, 6, 1, 23), end_time=datetime(2025, 6, 2, 1)
        )

        service = JournalService(async_db_session, async_test_profile.id)
        with pytest.raises(NotFoundError):
            await service.delete_bookmark(bookmark.id)


class TestDeleteUserData:
    async def test_delete_removes_callers_journal_only(
        self, async_db_session, async_test_profile, tmp_path
    ):
        other = await _make_profile(async_db_session)
        for profile_id in (async_test_profile.id, other.id):
            service = JournalService(async_db_session, profile_id)
            await service.update_journal(NIGHT, {"notes": "x"})
            await service.create_bookmark(
                NIGHT,
                start_time=datetime(2025, 6, 1, 23),
                end_time=datetime(2025, 6, 2, 1),
            )

        await DatabaseService.delete_user_data(
            async_db_session, async_test_profile.user_id, tmp_path / "raw"
        )

        for model in (NightJournal, NightBookmark):
            assert await _count(async_db_session, model, async_test_profile.id) == 0
            assert await _count(async_db_session, model, other.id) == 1
