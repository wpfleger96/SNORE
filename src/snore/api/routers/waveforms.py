from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from snore.api.deps import BoundedPathId, service_dep
from snore.api.schemas import WaveformDataResponse, WaveformType
from snore.exceptions import UnreadableWaveformError
from snore.services import WaveformService
from snore.services.schemas import EventComparisonResult, WaveformInfo

router = APIRouter()

WaveformServiceDep = Annotated[WaveformService, Depends(service_dep(WaveformService))]


@router.get("/{session_id}/waveforms", response_model=list[WaveformInfo])
async def list_waveforms(
    session_id: BoundedPathId, service: WaveformServiceDep
) -> list[WaveformInfo]:
    return await service.list_waveforms(session_id)


@router.get(
    "/{session_id}/waveforms/compare",
    response_model=EventComparisonResult,
    tags=["experimental"],
)
async def compare_waveform_events(
    session_id: BoundedPathId,
    service: WaveformServiceDep,
    mode: Literal["aasm", "aasm_relaxed", "resmed"] = Query(default="aasm"),
) -> EventComparisonResult:
    return await service.compare_events(session_id, mode=mode)


@router.get(
    "/{session_id}/waveforms/{waveform_type}", response_model=WaveformDataResponse
)
async def get_waveform(
    session_id: BoundedPathId,
    waveform_type: WaveformType,
    service: WaveformServiceDep,
    max_points: int = Query(default=2000, ge=100, le=10000),
    start_seconds: float | None = Query(default=None, ge=0, allow_inf_nan=False),
    end_seconds: float | None = Query(default=None, ge=0, allow_inf_nan=False),
) -> WaveformDataResponse:
    try:
        timestamps, values, metadata = await service.get_waveform_data(
            session_id=session_id,
            waveform_type=waveform_type,
            max_points=max_points,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
    except UnreadableWaveformError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    total_samples = metadata["sample_count"]
    returned = len(timestamps)

    return WaveformDataResponse(
        timestamps=timestamps.tolist(),
        values=values.tolist(),
        sample_rate=metadata.get("sample_rate", 0.0),
        unit=metadata.get("unit", "") or "",
        total_samples=total_samples,
        downsampled=returned < total_samples,
        returned_samples=returned,
        thinning=metadata["thinning"],
        categorical=metadata["categorical"],
    )
