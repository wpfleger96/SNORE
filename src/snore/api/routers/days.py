from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from snore.api.deps import (
    BoundedQueryId,
    DateRangeParams,
    PaginationParams,
    service_dep,
)
from snore.api.schemas import (
    DateListResponse,
    DayDetail,
    DayExperimentalMetrics,
    DayListItem,
    DaySearchRequest,
    NightSearchResult,
    PaginatedResponse,
    WaveformType,
)
from snore.exceptions import UnreadableWaveformError
from snore.services import DaySearchService, DayService
from snore.services.night_timeline_service import NightTimelineService
from snore.services.schemas import NightChannel, NightTimeline

router = APIRouter()

DayServiceDep = Annotated[DayService, Depends(service_dep(DayService))]
SearchServiceDep = Annotated[DaySearchService, Depends(service_dep(DaySearchService))]
NightServiceDep = Annotated[
    NightTimelineService, Depends(service_dep(NightTimelineService))
]


@router.get("/", response_model=PaginatedResponse[DayListItem])
async def list_days(
    service: DayServiceDep,
    pagination: PaginationParams = Depends(),
    dates: DateRangeParams = Depends(),
    device_id: BoundedQueryId = None,
) -> PaginatedResponse[DayListItem]:
    items, total = await service.list_days(
        from_date=dates.from_date,
        to_date=dates.to_date,
        device_id=device_id,
        limit=pagination.limit,
        offset=pagination.offset,
    )
    return PaginatedResponse(
        items=items, total=total, limit=pagination.limit, offset=pagination.offset
    )


@router.post("/search", response_model=PaginatedResponse[NightSearchResult])
async def search_days(
    body: DaySearchRequest, service: SearchServiceDep
) -> PaginatedResponse[NightSearchResult]:
    """Find nights meeting every condition, newest first, one row per matching device."""
    items, total = await service.search(
        body.conditions,
        from_date=body.from_date,
        to_date=body.to_date,
        limit=body.limit,
        offset=body.offset,
    )
    return PaginatedResponse(
        items=items, total=total, limit=body.limit, offset=body.offset
    )


@router.get("/dates", response_model=DateListResponse)
async def list_dates(service: DayServiceDep) -> DateListResponse:
    dates = await service.list_dates()
    return DateListResponse(dates=dates)


@router.get("/{day_date}", response_model=DayDetail)
async def get_day(
    day_date: date,
    service: DayServiceDep,
    device_id: BoundedQueryId = None,
) -> DayDetail:
    return await service.get_day(day_date, device_id=device_id)


@router.get(
    "/{day_date}/experimental",
    response_model=DayExperimentalMetrics,
    tags=["experimental"],
)
async def get_day_experimental(
    day_date: date,
    service: DayServiceDep,
    device_id: BoundedQueryId = None,
) -> DayExperimentalMetrics:
    return await service.get_day_experimental(day_date, device_id=device_id)


@router.get("/{day_date}/timeline", response_model=NightTimeline)
async def get_night_timeline(
    day_date: date,
    service: NightServiceDep,
    device_id: BoundedQueryId = None,
) -> NightTimeline:
    return await service.get_timeline(day_date, device_id=device_id)


@router.get("/{day_date}/waveforms/{waveform_type}", response_model=NightChannel)
async def get_night_waveform(
    day_date: date,
    waveform_type: WaveformType,
    service: NightServiceDep,
    device_id: BoundedQueryId = None,
    max_points: int = Query(default=2000, ge=100, le=10000),
    start_seconds: float | None = Query(default=None, ge=0, allow_inf_nan=False),
    end_seconds: float | None = Query(default=None, ge=0, allow_inf_nan=False),
) -> NightChannel:
    if (
        start_seconds is not None
        and end_seconds is not None
        and start_seconds >= end_seconds
    ):
        raise HTTPException(
            status_code=422, detail="start_seconds must be before end_seconds"
        )
    try:
        return await service.get_channel(
            day_date,
            waveform_type,
            max_points=max_points,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            device_id=device_id,
        )
    except UnreadableWaveformError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
