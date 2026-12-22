"""Integration tests for HealthKit sync batches (POST /api/v1/health/samples)."""

from __future__ import annotations

import json
import math
import uuid

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx
import pytest

from sqlalchemy import select
from sqlalchemy.orm import Session

from snore.auth.actor import ActorContext, AuthMode, Role
from snore.database.health_importers import HealthSampleImporter
from snore.database.models import (
    HealthNightlySummary,
    HealthSample,
    HealthSampleUuid,
    Profile,
)
from tests.helpers.api_client import make_test_client

_URL = "/api/v1/health/samples"
_SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
_SPO2 = "HKQuantityTypeIdentifierOxygenSaturation"
_WATCH = "Will's Apple Watch"


def _device_actor(profile: Profile, **overrides: Any) -> ActorContext:
    fields: dict[str, Any] = {
        "user_id": profile.user_id,
        "profile_id": profile.id,
        "role": Role.MEMBER,
        "mode": AuthMode.MULTIUSER,
        "device_token_id": 1,
        "sync_profile_id": profile.id,
        "via_bearer": True,
    }
    fields.update(overrides)
    return ActorContext(**fields)


def _sleep(
    stage: str = "AsleepCore",
    start_time: str = "2026-11-27T23:10:00",
    end_time: str = "2026-11-28T00:02:30",
    **overrides: Any,
) -> dict[str, Any]:
    sample = {
        "uuid": str(uuid.uuid4()).upper(),
        "record_type": _SLEEP,
        "start_time": start_time,
        "end_time": end_time,
        "utc_offset_seconds": -18000,
        "value_text": stage,
        "source_name": _WATCH,
        "source_version": "11.2",
        "device_info": None,
    }
    sample.update(overrides)
    return sample


def _spo2(value: float = 0.95, **overrides: Any) -> dict[str, Any]:
    sample = _sleep()
    del sample["value_text"]
    sample.update(record_type=_SPO2, value_num=value)
    sample.update(overrides)
    return sample


@pytest.fixture
def client(async_db_session, db_session, test_profile):
    return make_test_client(async_db_session, actor=_device_actor(test_profile))


def _rows(db_session: Session, profile_id: int) -> list[HealthSample]:
    db_session.expire_all()
    return list(
        db_session.scalars(
            select(HealthSample).where(HealthSample.profile_id == profile_id)
        )
    )


def _uuids(db_session: Session, profile_id: int) -> dict[str, int]:
    """UUID → mapped ``health_samples`` row id."""
    db_session.expire_all()
    return {
        m.external_uuid: m.health_sample_id
        for m in db_session.scalars(
            select(HealthSampleUuid).where(HealthSampleUuid.profile_id == profile_id)
        )
    }


def _summaries(db_session: Session, profile_id: int) -> list[HealthNightlySummary]:
    db_session.expire_all()
    return list(
        db_session.scalars(
            select(HealthNightlySummary)
            .where(HealthNightlySummary.profile_id == profile_id)
            .order_by(HealthNightlySummary.night_date)
        )
    )


def _summary_fields(db_session: Session, profile_id: int) -> tuple[Any, ...]:
    summary = _summary(db_session, profile_id)
    assert summary is not None
    return (summary.night_date, summary.total_sleep_seconds, summary.awake_seconds)


def _summary(db_session: Session, profile_id: int) -> HealthNightlySummary | None:
    db_session.expire_all()
    return db_session.scalars(
        select(HealthNightlySummary).where(
            HealthNightlySummary.profile_id == profile_id
        )
    ).first()


class TestInsert:
    def test_new_samples_insert_and_recompute_night(
        self, client, db_session, test_profile
    ):
        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [_sleep(), _spo2()]}
        )

        assert resp.status_code == 200, resp.text
        assert resp.json() == {
            "inserted": 2,
            "adopted": 0,
            "skipped_duplicates": 0,
            "deleted": 0,
            "affected_nights": ["2026-11-27"],
        }
        rows = {r.record_type: r for r in _rows(db_session, test_profile.id)}
        assert rows[_SLEEP].ingest_channel == "healthkit"
        assert rows[_SLEEP].night_date == date(2026, 11, 27)
        assert rows[_SPO2].value_num == pytest.approx(95.0)  # zip import's percent rule
        assert rows[_SPO2].unit == "%"
        summary = _summary(db_session, test_profile.id)
        assert summary is not None
        assert summary.core_seconds == pytest.approx(52.5 * 60)

    def test_identical_repeat_batch_skips_everything(self, client, test_profile):
        body = {"profile_id": test_profile.id, "samples": [_sleep(), _spo2()]}
        client.post(_URL, json=body)

        resp = client.post(_URL, json=body)

        assert resp.status_code == 200
        assert resp.json()["inserted"] == 0
        assert resp.json()["adopted"] == 0
        assert resp.json()["skipped_duplicates"] == 2

    def test_lowercase_uuid_is_stored_uppercase(self, client, db_session, test_profile):
        sample = _sleep()
        sample["uuid"] = sample["uuid"].lower()

        client.post(_URL, json={"profile_id": test_profile.id, "samples": [sample]})

        assert list(_uuids(db_session, test_profile.id)) == [sample["uuid"].upper()]

    def test_fractional_seconds_are_truncated_to_match_zip_rows(
        self, client, db_session, test_profile
    ):
        sample = _sleep(
            start_time="2026-11-27T23:10:00.750", end_time="2026-11-28T00:02:30.250"
        )

        client.post(_URL, json={"profile_id": test_profile.id, "samples": [sample]})

        (row,) = _rows(db_session, test_profile.id)
        assert row.start_time == datetime(2026, 11, 27, 23, 10)
        assert row.end_time == datetime(2026, 11, 28, 0, 2, 30)


class TestAdoption:
    def _seed_zip_row(self, db_session: Session, profile_id: int) -> None:
        db_session.add(
            HealthSample(
                profile_id=profile_id,
                record_type=_SLEEP,
                source_name=_WATCH,
                start_time=datetime(2026, 11, 27, 23, 10),
                end_time=datetime(2026, 11, 28, 0, 2, 30),
                value_text="AsleepCore",
                night_date=date(2026, 11, 27),
                utc_offset_seconds=-18000,
                ingest_channel="export_xml",
                imported_at=datetime.now(UTC),
            )
        )
        db_session.flush()

    def test_sample_matching_zip_row_adopts_uuid_without_second_row(
        self, client, db_session, test_profile
    ):
        self._seed_zip_row(db_session, test_profile.id)
        sample = _sleep()

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [sample]}
        )

        assert resp.json()["inserted"] == 0
        assert resp.json()["adopted"] == 1
        assert resp.json()["skipped_duplicates"] == 0
        (row,) = _rows(db_session, test_profile.id)
        assert row.ingest_channel == "export_xml"
        assert _uuids(db_session, test_profile.id) == {sample["uuid"]: row.id}

    def test_adopted_zip_row_is_deleted_by_uuid(self, client, db_session, test_profile):
        self._seed_zip_row(db_session, test_profile.id)
        sample = _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [sample]})

        resp = client.post(
            _URL,
            json={"profile_id": test_profile.id, "deleted_uuids": [sample["uuid"]]},
        )

        assert resp.json()["deleted"] == 1
        assert _rows(db_session, test_profile.id) == []

    def test_identical_sample_with_new_uuid_maps_to_same_row(
        self, client, db_session, test_profile
    ):
        first, second = _sleep(), _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [first]})

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [second]}
        )

        assert resp.json()["inserted"] == 0
        assert resp.json()["adopted"] == 1
        (row,) = _rows(db_session, test_profile.id)
        assert _uuids(db_session, test_profile.id) == {
            first["uuid"]: row.id,
            second["uuid"]: row.id,
        }

    def test_identical_samples_in_one_batch_insert_one_row_with_both_uuids(
        self, client, db_session, test_profile
    ):
        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [_sleep(), _sleep()]}
        )

        assert resp.json()["inserted"] == 1
        assert resp.json()["adopted"] == 0
        assert len(_rows(db_session, test_profile.id)) == 1
        assert len(_uuids(db_session, test_profile.id)) == 2

    @pytest.mark.parametrize("first_deleted", [0, 1], ids=["a-then-b", "b-then-a"])
    def test_shared_row_stays_until_last_uuid_is_deleted(
        self, client, db_session, test_profile, first_deleted
    ):
        samples = [_sleep(), _sleep()]
        client.post(_URL, json={"profile_id": test_profile.id, "samples": samples})
        order = [samples[first_deleted]["uuid"], samples[1 - first_deleted]["uuid"]]

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "deleted_uuids": order[:1]}
        )

        assert resp.json()["deleted"] == 0
        assert len(_rows(db_session, test_profile.id)) == 1
        assert _summary(db_session, test_profile.id) is not None

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "deleted_uuids": order[1:]}
        )

        assert resp.json()["deleted"] == 1
        assert resp.json()["affected_nights"] == ["2026-11-27"]
        assert _rows(db_session, test_profile.id) == []
        assert _uuids(db_session, test_profile.id) == {}
        assert _summary(db_session, test_profile.id) is None

    def test_zip_row_without_uuid_is_never_deleted(
        self, client, db_session, test_profile
    ):
        self._seed_zip_row(db_session, test_profile.id)

        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "deleted_uuids": [str(uuid.uuid4()).upper()],
            },
        )

        assert resp.json()["deleted"] == 0
        assert len(_rows(db_session, test_profile.id)) == 1


class TestUuidIdentity:
    def test_resent_uuid_with_changed_content_replaces_old_row(
        self, client, db_session, test_profile
    ):
        sample = _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [sample]})
        moved = {
            **sample,
            "value_text": "AsleepDeep",
            "start_time": "2026-11-28T23:10:00",
            "end_time": "2026-11-29T00:02:30",
        }

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [moved]}
        )

        assert resp.json()["inserted"] == 1
        assert resp.json()["deleted"] == 1
        assert resp.json()["affected_nights"] == ["2026-11-27", "2026-11-28"]
        (row,) = _rows(db_session, test_profile.id)
        assert (row.value_text, row.night_date) == ("AsleepDeep", date(2026, 11, 28))
        assert _uuids(db_session, test_profile.id) == {sample["uuid"]: row.id}
        summaries = _summaries(db_session, test_profile.id)
        assert [s.night_date for s in summaries] == [date(2026, 11, 28)]

    def test_resent_uuid_moving_onto_pre_existing_row_counts_as_adopted(
        self, client, db_session, test_profile
    ):
        a = _sleep()
        b = _sleep(stage="Awake")
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [a, b]})

        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "samples": [{**a, "value_text": "Awake"}],
            },
        )

        assert resp.json()["inserted"] == 0
        assert resp.json()["adopted"] == 1
        assert resp.json()["skipped_duplicates"] == 0
        assert resp.json()["deleted"] == 1
        (row,) = _rows(db_session, test_profile.id)
        assert _uuids(db_session, test_profile.id) == {
            a["uuid"]: row.id,
            b["uuid"]: row.id,
        }

    def test_resent_uuid_keeps_old_row_still_mapped_by_another_uuid(
        self, client, db_session, test_profile
    ):
        a, b = _sleep(), _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [a, b]})

        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "samples": [{**a, "value_text": "Awake"}],
            },
        )

        assert resp.json()["deleted"] == 0
        uuids = _uuids(db_session, test_profile.id)
        rows = {r.id: r.value_text for r in _rows(db_session, test_profile.id)}
        assert rows[uuids[a["uuid"]]] == "Awake"
        assert rows[uuids[b["uuid"]]] == "AsleepCore"

    def test_full_history_resync_with_changed_content_keeps_only_latest(
        self, client, db_session, test_profile
    ):
        history = [
            _sleep(
                start_time=f"2026-11-{day}T23:10:00",
                end_time=f"2026-11-{day + 1}T00:00:00",
            )
            for day in range(20, 27)
        ] + [
            _spo2(
                0.95, start_time="2026-11-21T02:00:00", end_time="2026-11-21T02:00:00"
            )
        ]
        client.post(_URL, json={"profile_id": test_profile.id, "samples": history})
        # A new app version maps the same samples differently (here: another source name).
        resynced = [{**s, "source_name": "Will's Apple Watch Ultra"} for s in history]

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": resynced}
        )

        assert resp.status_code == 200
        assert resp.json()["deleted"] == len(history)
        rows = _rows(db_session, test_profile.id)
        assert len(rows) == len(history)
        assert {r.source_name for r in rows} == {"Will's Apple Watch Ultra"}
        assert set(_uuids(db_session, test_profile.id)) == {s["uuid"] for s in history}
        assert {
            s.preferred_source for s in _summaries(db_session, test_profile.id)
        } == {"Will's Apple Watch Ultra"}
        assert len(_summaries(db_session, test_profile.id)) == 7

    def test_same_uuid_twice_in_one_batch_returns_422(
        self, client, db_session, test_profile
    ):
        sample = _sleep()
        twin = {**sample, "value_text": "Awake"}

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [sample, twin]}
        )

        assert resp.status_code == 422
        assert _rows(db_session, test_profile.id) == []


class TestDeletion:
    def test_deletion_removes_row_and_recomputes_its_night(
        self, client, db_session, test_profile
    ):
        sample = _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [sample]})
        assert _summary(db_session, test_profile.id) is not None

        resp = client.post(
            _URL,
            json={"profile_id": test_profile.id, "deleted_uuids": [sample["uuid"]]},
        )

        assert resp.status_code == 200
        assert resp.json()["deleted"] == 1
        assert resp.json()["affected_nights"] == ["2026-11-27"]
        assert _rows(db_session, test_profile.id) == []
        assert _summary(db_session, test_profile.id) is None

    def test_deletion_recomputes_night_with_remaining_samples(
        self, client, db_session, test_profile
    ):
        core = _sleep()
        deep = _sleep(
            stage="AsleepDeep",
            start_time="2026-11-28T00:02:30",
            end_time="2026-11-28T00:32:30",
        )
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [core, deep]})

        client.post(
            _URL, json={"profile_id": test_profile.id, "deleted_uuids": [deep["uuid"]]}
        )

        summary = _summary(db_session, test_profile.id)
        assert summary is not None
        assert summary.deep_seconds == 0
        assert summary.core_seconds == pytest.approx(52.5 * 60)

    def test_unknown_uuid_deletes_nothing(self, client, db_session, test_profile):
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [_sleep()]})

        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "deleted_uuids": [str(uuid.uuid4()).upper()],
            },
        )

        assert resp.json()["deleted"] == 0
        assert len(_rows(db_session, test_profile.id)) == 1

    def test_replayed_batch_with_insert_and_delete_changes_nothing(
        self, client, db_session, test_profile
    ):
        gone = _sleep(
            stage="Awake",
            start_time="2026-11-28T01:00:00",
            end_time="2026-11-28T01:05:00",
        )
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [gone]})
        body = {
            "profile_id": test_profile.id,
            "samples": [_sleep()],
            "deleted_uuids": [gone["uuid"]],
        }
        client.post(_URL, json=body)
        before = _uuids(db_session, test_profile.id)
        rows_before = [(r.id, r.value_text) for r in _rows(db_session, test_profile.id)]
        summary_before = _summary_fields(db_session, test_profile.id)

        resp = client.post(_URL, json=body)

        assert resp.json()["inserted"] == 0
        assert resp.json()["deleted"] == 0
        assert resp.json()["skipped_duplicates"] == 1
        assert _uuids(db_session, test_profile.id) == before
        assert [
            (r.id, r.value_text) for r in _rows(db_session, test_profile.id)
        ] == rows_before
        assert _summary_fields(db_session, test_profile.id) == summary_before


class TestDestination:
    def test_profile_other_than_sync_profile_returns_409(self, client, test_profile):
        resp = client.post(
            _URL, json={"profile_id": test_profile.id + 1, "samples": [_sleep()]}
        )

        assert resp.status_code == 409
        assert resp.json()["detail"] == "sync_destination_changed"

    def test_device_without_sync_profile_returns_409(
        self, async_db_session, db_session, test_profile
    ):
        client = make_test_client(
            async_db_session, actor=_device_actor(test_profile, sync_profile_id=None)
        )

        resp = client.post(_URL, json={"profile_id": test_profile.id, "samples": []})

        assert resp.status_code == 409

    def test_sync_profile_being_deleted_returns_409(
        self, client, db_session, test_profile
    ):
        test_profile.deleting_at = datetime.now(UTC)
        db_session.commit()

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [_sleep()]}
        )

        assert resp.status_code == 409
        assert resp.json()["detail"] == "sync_destination_changed"
        assert _rows(db_session, test_profile.id) == []


class TestAuth:
    def test_cookie_session_without_device_token_returns_401(
        self, async_db_session, db_session, test_profile
    ):
        client = make_test_client(
            async_db_session, actor=_device_actor(test_profile, device_token_id=None)
        )

        resp = client.post(_URL, json={"profile_id": test_profile.id, "samples": []})

        assert resp.status_code == 401

    def test_device_bound_web_cookie_returns_401(
        self, async_db_session, db_session, test_profile
    ):
        client = make_test_client(
            async_db_session, actor=_device_actor(test_profile, via_bearer=False)
        )

        resp = client.post(_URL, json={"profile_id": test_profile.id, "samples": []})

        assert resp.status_code == 401

    def test_demo_actor_returns_403(self, async_db_session, db_session, test_profile):
        client = make_test_client(
            async_db_session, actor=_device_actor(test_profile, role=Role.DEMO)
        )

        resp = client.post(_URL, json={"profile_id": test_profile.id, "samples": []})

        assert resp.status_code == 403


class TestValidation:
    @pytest.mark.parametrize(
        "sample",
        [
            _sleep(record_type="HKQuantityTypeIdentifierHeartRate"),
            _sleep(stage="Asleep"),
            _sleep(value_num=1.0),
            _spo2(value_text="AsleepCore"),
            _sleep(source_name="x" * 201),
            _sleep(source_version="x" * 51),
            _sleep(device_info="x" * 501),
            _sleep(uuid="not-a-uuid"),
            _sleep(start_time="2026-11-27T23:10:00+00:00"),
            _sleep(start_time="2026-11-28T00:03:00"),
            # Zero-length samples, so only the bounds check can reject them.
            _sleep(start_time="0001-01-01T00:00:00", end_time="0001-01-01T00:00:00"),
            _sleep(start_time="9999-12-31T23:59:59", end_time="9999-12-31T23:59:59"),
            _sleep(start_time="1969-12-31T23:59:59", end_time="1969-12-31T23:59:59"),
            _sleep(start_time="2100-01-01T00:00:00", end_time="2100-01-01T00:00:00"),
            _sleep(end_time="2026-11-30T00:00:00"),
        ],
        ids=[
            "unknown-type",
            "unknown-stage",
            "sleep-with-value-num",
            "quantity-with-value-text",
            "long-source-name",
            "long-source-version",
            "long-device-info",
            "bad-uuid",
            "aware-time",
            "end-before-start",
            "year-1",
            "year-9999",
            "before-1970",
            "from-2100",
            "longer-than-2-days",
        ],
    )
    def test_invalid_sample_returns_422(self, client, db_session, test_profile, sample):
        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [sample]}
        )

        assert resp.status_code == 422
        assert _rows(db_session, test_profile.id) == []

    @pytest.mark.parametrize("value", [math.nan, math.inf])
    def test_non_finite_value_returns_422(self, client, test_profile, value):
        # json.dumps writes NaN/Infinity literals, which httpx's json= refuses.
        body = json.dumps({"profile_id": test_profile.id, "samples": [_spo2(value)]})

        resp = client.post(
            _URL, content=body, headers={"content-type": "application/json"}
        )

        assert resp.status_code == 422

    @pytest.mark.parametrize("field", ["samples", "deleted_uuids"])
    def test_more_than_2000_items_returns_422(self, client, test_profile, field):
        item = _sleep() if field == "samples" else str(uuid.uuid4()).upper()

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, field: [item] * 2001}
        )

        assert resp.status_code == 422

    def test_failure_mid_batch_rolls_back_inserts_and_deletes(
        self, client, db_session, test_profile, monkeypatch
    ):
        kept = _sleep()
        client.post(_URL, json={"profile_id": test_profile.id, "samples": [kept]})

        async def _fail(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("recompute failed")

        # Fails after the insert, mapping and delete statements have all run.
        monkeypatch.setattr(HealthSampleImporter, "recompute_nightly_summary", _fail)
        with pytest.raises(RuntimeError, match="recompute failed"):
            client.post(
                _URL,
                json={
                    "profile_id": test_profile.id,
                    "samples": [_sleep(stage="Awake")],
                    "deleted_uuids": [kept["uuid"]],
                },
            )

        (row,) = _rows(db_session, test_profile.id)
        assert row.value_text == "AsleepCore"
        assert list(_uuids(db_session, test_profile.id)) == [kept["uuid"]]


class TestBodyLimit:
    _OVER = 8 * 1024 * 1024 + 1

    def test_body_over_8_mib_with_content_length_returns_413(
        self, client, test_profile
    ):
        resp = client.post(
            _URL,
            content=b"x" * self._OVER,
            headers={"content-type": "application/json"},
        )

        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_chunked_body_over_8_mib_without_content_length_returns_413(
        self, async_db_session, db_session, test_profile
    ):
        app = make_test_client(async_db_session, actor=_device_actor(test_profile)).app

        async def _chunks() -> AsyncIterator[bytes]:
            for _ in range(9):
                yield b"x" * (1024 * 1024)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as ac:
            resp = await ac.post(
                _URL, content=_chunks(), headers={"content-type": "application/json"}
            )

        assert "content-length" not in resp.request.headers
        assert resp.status_code == 413

    def test_largest_batch_the_schema_accepts_fits_under_limit(
        self, client, test_profile
    ):
        wide = "\N{GRINNING FACE}"  # 4 bytes in UTF-8, the widest a character gets
        base = datetime(2026, 11, 27, 22, 0)
        samples = [
            _spo2(
                start_time=(base + timedelta(seconds=i)).isoformat(),
                end_time=(base + timedelta(seconds=i)).isoformat(),
                source_name=wide * 200,
                source_version=wide * 50,
                device_info=wide * 500,
            )
            for i in range(2000)
        ]
        body = json.dumps(
            {
                "profile_id": test_profile.id,
                "samples": samples,
                "deleted_uuids": [str(uuid.uuid4()).upper() for _ in range(2000)],
            },
            ensure_ascii=False,
        ).encode()

        resp = client.post(
            _URL, content=body, headers={"content-type": "application/json"}
        )

        assert len(body) > 6 * 1024 * 1024
        assert resp.status_code == 200, resp.text[:200]
        assert resp.json()["inserted"] == 2000


_BODY_MASS = "HKQuantityTypeIdentifierBodyMass"
_HEIGHT = "HKQuantityTypeIdentifierHeight"


def _measurement(record_type: str, value: float, start_time: str) -> dict[str, Any]:
    sample = _spo2(record_type=record_type, value_num=value)
    sample.update(start_time=start_time, end_time=start_time)
    return sample


class TestBodyMeasurements:
    @pytest.fixture
    def web(self, async_db_session, test_profile):
        actor = _device_actor(test_profile, via_bearer=False, device_token_id=None)
        return make_test_client(async_db_session, actor=actor)

    def test_weight_and_height_stored_in_metric(self, client, db_session, test_profile):
        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "samples": [
                    _measurement(_BODY_MASS, 80.0, "2026-11-28T07:00:00"),
                    _measurement(_HEIGHT, 180.0, "2026-11-28T07:00:00"),
                ],
            },
        )

        assert resp.status_code == 200, resp.text
        rows = {r.record_type: r for r in _rows(db_session, test_profile.id)}
        assert (rows[_BODY_MASS].value_num, rows[_BODY_MASS].unit) == (80.0, "kg")
        assert (rows[_HEIGHT].value_num, rows[_HEIGHT].unit) == (180.0, "cm")
        assert rows[_BODY_MASS].night_date == date(2026, 11, 27)

    def test_clearing_typed_weight_falls_back_to_apple(self, client, web, test_profile):
        client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "samples": [
                    _measurement(_BODY_MASS, 81.0, "2026-11-28T06:00:00"),
                    _measurement(_BODY_MASS, 80.0, "2026-11-28T07:00:00"),
                    _measurement(_HEIGHT, 180.0, "2026-11-28T07:00:00"),
                ],
            },
        )
        url = "/api/v1/journal/2026-11-27"

        typed = web.patch(url, json={"weight_kg": 85.0}).json()
        assert typed["weight"] == {
            "kg": 85.0,
            "source": "manual",
            "night_date": "2026-11-27",
        }

        cleared = web.patch(url, json={"weight_kg": None}).json()
        apple = {"kg": 80.0, "source": "apple_health", "night_date": "2026-11-27"}
        assert cleared["weight"] == apple
        assert cleared["bmi"] == 24.7

        later = "/api/v1/journal/2026-12-05"
        assert web.get(later).json()["weight"] == apple
        assert web.patch(later, json={"weight_kg": 82.0}).json()["weight"]["kg"] == 82.0
        assert web.patch(later, json={"weight_kg": None}).json()["weight"] == apple

    def test_deleting_latest_height_falls_back_to_previous(
        self, client, web, test_profile
    ):
        older = _measurement(_HEIGHT, 178.0, "2026-10-01T07:00:00")
        latest = _measurement(_HEIGHT, 180.0, "2026-11-28T07:00:00")
        client.post(
            _URL, json={"profile_id": test_profile.id, "samples": [older, latest]}
        )
        url = f"/api/v1/profiles/{test_profile.id}"
        assert web.patch(url, json={"height_cm": None}).json()["height"] == {
            "cm": 180.0,
            "source": "apple_health",
        }

        client.post(
            _URL,
            json={"profile_id": test_profile.id, "deleted_uuids": [latest["uuid"]]},
        )

        (profile,) = web.get("/api/v1/profiles/").json()
        assert profile["height"] == {"cm": 178.0, "source": "apple_health"}
        typed = web.patch(url, json={"height_cm": 175.5}).json()
        assert typed["height"] == {"cm": 175.5, "source": "manual"}
