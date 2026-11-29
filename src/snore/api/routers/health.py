from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.deps import (
    DateRangeParams,
    PaginationParams,
    get_db_immediate,
    service_dep,
)
from snore.api.guards import RequireWritable
from snore.api.schemas import (
    DateListResponse,
    HealthKitBatchResult,
    HealthKitSample,
    HealthKitSleepSample,
    HealthNightDetailRead,
    HealthNightSummaryRead,
    HealthSampleRead,
    HealthSamplesBatch,
    PaginatedResponse,
)
from snore.auth.actor import ActorContext
from snore.database.models import Profile
from snore.parsers.apple_health.models import RawHealthRecord
from snore.parsers.apple_health.normalize import (
    BREATHING_DISTURBANCES_TYPE,
    RESPIRATORY_RATE_TYPE,
    SPO2_TYPE,
    quantity_value,
)
from snore.parsers.base import session_night
from snore.services import HealthService
from snore.services.health_import_service import apply_healthkit_batch

router = APIRouter()

HealthServiceDep = Annotated[HealthService, Depends(service_dep(HealthService))]


@router.get("/nights/dates", response_model=DateListResponse)
async def list_night_dates(service: HealthServiceDep) -> DateListResponse:
    """Return all night dates that have Apple Health sleep data for this profile."""
    dates = await service.list_night_dates()
    return DateListResponse(dates=dates)


@router.get("/nights", response_model=PaginatedResponse[HealthNightSummaryRead])
async def list_nights(
    service: HealthServiceDep,
    pagination: PaginationParams = Depends(),
    dates: DateRangeParams = Depends(),
) -> PaginatedResponse[HealthNightSummaryRead]:
    """Return paginated nightly sleep summaries, most-recent first."""
    items, total = await service.list_nights(
        from_date=dates.from_date,
        to_date=dates.to_date,
        limit=pagination.limit,
        offset=pagination.offset,
    )
    return PaginatedResponse(
        items=items, total=total, limit=pagination.limit, offset=pagination.offset
    )


@router.get("/nights/{night_date}", response_model=HealthNightDetailRead)
async def get_night_detail(
    night_date: date,
    service: HealthServiceDep,
) -> HealthNightDetailRead:
    """Return nightly sleep detail with aggregated SpO2 and respiratory rate metrics."""
    return await service.get_night_detail(night_date)


@router.get("/nights/{night_date}/samples", response_model=list[HealthSampleRead])
async def get_night_samples(
    night_date: date,
    service: HealthServiceDep,
    source_name: str | None = Query(default=None, max_length=200),
) -> list[HealthSampleRead]:
    """Return sleep-stage samples for the night ordered by start time.

    When source_name is omitted, samples are filtered to the night's preferred
    source (no filter if preferred_source is also unset).
    """
    return await service.get_night_samples(night_date, source_name=source_name)


# HealthKit reports each type in one fixed unit (provisional until the
# on-device check of HealthKit data).
_HEALTHKIT_UNITS: dict[str, str] = {
    SPO2_TYPE: "%",
    RESPIRATORY_RATE_TYPE: "count/min",
    BREATHING_DISTURBANCES_TYPE: "count",
}


def require_device_writer(actor: RequireWritable) -> ActorContext:
    """Require a writable actor authenticated by a device bearer token alone.

    A browser session, including a device-bound web-view cookie, gets 401:
    only the app's background sync writes samples.
    """
    if not actor.via_bearer or actor.device_token_id is None:
        raise HTTPException(status_code=401, detail="Device token required")
    return actor


def _to_record(sample: HealthKitSample) -> RawHealthRecord:
    value_text: str | None = None
    value_num: float | None = None
    unit: str | None = None
    if isinstance(sample, HealthKitSleepSample):
        value_text = sample.value_text
    else:
        value_num = quantity_value(sample.record_type, sample.value_num)
        unit = _HEALTHKIT_UNITS[sample.record_type]
    return RawHealthRecord(
        record_type=sample.record_type,
        source_name=sample.source_name,
        source_version=sample.source_version,
        device_info=sample.device_info,
        start_time=sample.start_time,
        end_time=sample.end_time,
        value_text=value_text,
        value_num=value_num,
        unit=unit,
        utc_offset_seconds=sample.utc_offset_seconds,
        night_date=session_night(sample.start_time),
        ingest_channel="healthkit",
        external_uuid=sample.uuid,
    )


@router.post("/samples", response_model=HealthKitBatchResult)
async def post_samples(
    batch: HealthSamplesBatch,
    actor: Annotated[ActorContext, Depends(require_device_writer)],
    # Function scope commits before the response is sent: the app discards a
    # batch once it gets a 2xx, so the 2xx must mean the batch is stored.
    db: Annotated[AsyncSession, Depends(get_db_immediate, scope="function")],
) -> HealthKitBatchResult:
    """Apply one HealthKit sync batch from the app, all or nothing.

    ``profile_id`` must equal the device's sync profile; otherwise 409
    ``sync_destination_changed``, so a batch queued before the sync profile
    changed never lands in the new one.  A sync profile that is being deleted
    gets the same 409.  Replaying a committed batch is a no-op.
    """
    if actor.sync_profile_id is None or batch.profile_id != actor.sync_profile_id:
        raise HTTPException(status_code=409, detail="sync_destination_changed")
    profile = await db.get(Profile, batch.profile_id)
    if profile is None or profile.deleting_at is not None:
        raise HTTPException(status_code=409, detail="sync_destination_changed")
    return await apply_healthkit_batch(
        db,
        batch.profile_id,
        [_to_record(s) for s in batch.samples],
        batch.deleted_uuids,
    )
