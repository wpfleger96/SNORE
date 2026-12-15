"""The user's own data for each night: notes, feeling, weight and bookmarks."""

from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from snore.api.deps import service_dep, service_dep_immediate
from snore.api.guards import RequireWritable
from snore.api.schemas import (
    NightBookmarkCreateRequest,
    NightBookmarkUpdateRequest,
    NightJournalUpdateRequest,
)
from snore.services import JournalService
from snore.services.schemas import NightBookmarkRead, NightJournalRead

router = APIRouter()

JournalServiceDep = Annotated[JournalService, Depends(service_dep(JournalService))]
JournalImmediateServiceDep = Annotated[
    JournalService, Depends(service_dep_immediate(JournalService))
]


@router.get("/{night_date}", response_model=NightJournalRead)
async def get_journal(night_date: date, service: JournalServiceDep) -> NightJournalRead:
    return await service.get_journal(night_date)


@router.patch("/{night_date}", response_model=NightJournalRead)
async def update_journal(
    night_date: date,
    body: NightJournalUpdateRequest,
    _actor: RequireWritable,
    service: JournalImmediateServiceDep,
) -> NightJournalRead:
    return await service.update_journal(night_date, body.model_dump(exclude_unset=True))


@router.post(
    "/{night_date}/bookmarks", response_model=NightBookmarkRead, status_code=201
)
async def create_bookmark(
    night_date: date,
    body: NightBookmarkCreateRequest,
    _actor: RequireWritable,
    service: JournalImmediateServiceDep,
) -> NightBookmarkRead:
    return await service.create_bookmark(night_date, **body.model_dump())


@router.patch("/bookmarks/{bookmark_id}", response_model=NightBookmarkRead)
async def update_bookmark(
    bookmark_id: int,
    body: NightBookmarkUpdateRequest,
    _actor: RequireWritable,
    service: JournalImmediateServiceDep,
) -> NightBookmarkRead:
    updates = body.model_dump(exclude_unset=True)
    for key in ("start_time", "end_time"):
        if key in updates and updates[key] is None:
            raise HTTPException(status_code=422, detail=f"{key} cannot be null")
    try:
        return await service.update_bookmark(bookmark_id, updates)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/bookmarks/{bookmark_id}", status_code=204)
async def delete_bookmark(
    bookmark_id: int,
    _actor: RequireWritable,
    service: JournalImmediateServiceDep,
) -> None:
    await service.delete_bookmark(bookmark_id)
