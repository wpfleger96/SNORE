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
        assert resp.json()["adopted"] == 1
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

        resp = client.post(_URL, json=body)

        assert resp.json()["inserted"] == 0
        assert resp.json()["deleted"] == 0
        assert _uuids(db_session, test_profile.id) == before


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


class TestAuth:
    def test_cookie_session_without_device_token_returns_401(
        self, async_db_session, db_session, test_profile
    ):
        client = make_test_client(
            async_db_session, actor=_device_actor(test_profile, device_token_id=None)
        )

        resp = client.post(_URL, json={"profile_id": test_profile.id, "samples": []})

        assert resp.status_code == 401

    def test_device_bound_web_cookie_returns_401(self, client, test_profile):
        client.cookies.set("snore_session", "device-bound")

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

    def test_invalid_sample_rolls_back_whole_batch(
        self, client, db_session, test_profile
    ):
        resp = client.post(
            _URL,
            json={
                "profile_id": test_profile.id,
                "samples": [_sleep(), _sleep(stage="x")],
            },
        )

        assert resp.status_code == 422
        assert _rows(db_session, test_profile.id) == []


class TestBodyLimit:
    _OVER = 2 * 1024 * 1024 + 1

    def test_body_over_2_mib_with_content_length_returns_413(
        self, client, test_profile
    ):
        resp = client.post(
            _URL,
            content=b"x" * self._OVER,
            headers={"content-type": "application/json"},
        )

        assert resp.status_code == 413

    @pytest.mark.asyncio
    async def test_chunked_body_over_2_mib_without_content_length_returns_413(
        self, async_db_session, db_session, test_profile
    ):
        app = make_test_client(async_db_session, actor=_device_actor(test_profile)).app

        async def _chunks() -> AsyncIterator[bytes]:
            for _ in range(3):
                yield b"x" * (1024 * 1024)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as ac:
            resp = await ac.post(
                _URL, content=_chunks(), headers={"content-type": "application/json"}
            )

        assert "content-length" not in resp.request.headers
        assert resp.status_code == 413

    def test_full_batch_of_2000_samples_is_accepted(
        self, client, db_session, test_profile
    ):
        base = datetime(2026, 11, 27, 22, 0)
        samples = [
            _spo2(
                start_time=(base + timedelta(seconds=30 * i)).isoformat(),
                end_time=(base + timedelta(seconds=30 * i)).isoformat(),
                device_info="x" * 300,
            )
            for i in range(2000)
        ]

        resp = client.post(
            _URL, json={"profile_id": test_profile.id, "samples": samples}
        )

        assert resp.status_code == 200, resp.text[:200]
        assert resp.json()["inserted"] == 2000
