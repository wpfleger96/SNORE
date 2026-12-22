"""Profile management API routes.

Supports: list, create, rename, set-default.
DELETION IS CLI-ONLY (requires exclusive writer lease; the running API always
holds it shared — do not add a DELETE route here, ever).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from snore.api.deps import DbDep, ImmediateDbDep
from snore.api.guards import RequireAuth, RequireWritable
from snore.database import models
from snore.services.journal_service import JournalService, resolve_height
from snore.services.profile_service import (
    InvalidTimezoneError,
    ProfileNotFoundError,
    ProfileService,
)
from snore.services.schemas import JournalWeight, ProfileHeight

router = APIRouter()


class ProfileResponse(BaseModel):
    id: int
    name: str
    user_id: int
    created_at: datetime
    is_default: bool
    timezone: str | None = None
    height_cm: float | None = Field(
        default=None, description="Hand-entered height; null when not typed"
    )
    height: ProfileHeight | None = Field(
        default=None, description="The height BMI uses, and where it came from"
    )
    weight: JournalWeight | None = Field(
        default=None, description="The latest weigh-in, typed or from Apple Health"
    )

    model_config = {"from_attributes": True}


class CreateProfileRequest(BaseModel):
    name: str


class RenameProfileRequest(BaseModel):
    name: str | None = None
    default: bool | None = None
    timezone: str | None = None
    height_cm: Annotated[float, Field(gt=0, lt=300, allow_inf_nan=False)] | None = None


class WeighInRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weight_kg: Annotated[float, Field(gt=0, lt=700, allow_inf_nan=False)]
    measured_at: NaiveDatetime = Field(
        description="The user's local wall-clock time; before noon counts as last night"
    )


async def _get_default_profile_id(db: AsyncSession, user_id: int) -> int | None:
    """Return the user's default_profile_id. User always exists per ActorContextFactory."""
    user = await db.get(models.User, user_id)
    if user is None:
        raise RuntimeError(
            f"user {user_id} missing — ActorContextFactory invariant violated"
        )
    return user.default_profile_id


async def _response(
    db: AsyncSession, profile: models.Profile, default_id: int | None
) -> ProfileResponse:
    return ProfileResponse(
        id=profile.id,
        name=profile.name,
        user_id=profile.user_id,
        created_at=profile.created_at,
        is_default=(profile.id == default_id),
        timezone=profile.timezone,
        height_cm=profile.height_cm,
        height=await resolve_height(db, profile),
        weight=await JournalService(db, profile.id).latest_weight(),
    )


@router.get("/", response_model=list[ProfileResponse])
async def list_profiles(actor: RequireAuth, db: DbDep) -> list[ProfileResponse]:
    """List all live profiles for the current user."""
    svc = ProfileService(db)
    profiles = await svc.list_profiles(actor.user_id)
    default_id = await _get_default_profile_id(db, actor.user_id)
    return [await _response(db, p, default_id) for p in profiles]


@router.post("/", response_model=ProfileResponse, status_code=201)
async def create_profile(
    body: CreateProfileRequest, actor: RequireWritable, db: DbDep
) -> ProfileResponse:
    svc = ProfileService(db)
    try:
        profile = await svc.create_profile(actor.user_id, body.name)
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail=f"A profile named '{body.name}' already exists"
        ) from exc
    default_id = await _get_default_profile_id(db, actor.user_id)
    return await _response(db, profile, default_id)


@router.patch("/{profile_id}", response_model=ProfileResponse)
async def update_profile(
    profile_id: int, body: RenameProfileRequest, actor: RequireWritable, db: DbDep
) -> ProfileResponse:
    svc = ProfileService(db)
    profile = None
    try:
        if body.name is not None:
            profile = await svc.rename_profile(actor.user_id, profile_id, body.name)
        if body.default is True:
            profile = await svc.set_default_profile(actor.user_id, profile_id)
        if "timezone" in body.model_fields_set:
            profile = await svc.set_timezone(actor.user_id, profile_id, body.timezone)
        if "height_cm" in body.model_fields_set:
            profile = await svc.set_height(actor.user_id, profile_id, body.height_cm)
        if profile is None:
            raise HTTPException(
                status_code=422,
                detail="Provide 'name', 'default: true', 'timezone' or 'height_cm'",
            )
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Profile not found") from exc
    except IntegrityError as err:
        raise HTTPException(
            status_code=409,
            detail=f"A profile named '{body.name}' already exists",
        ) from err
    except InvalidTimezoneError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    default_id = await _get_default_profile_id(db, actor.user_id)
    return await _response(db, profile, default_id)


@router.post("/{profile_id}/weigh-ins", response_model=ProfileResponse)
async def record_weigh_in(
    profile_id: int, body: WeighInRequest, actor: RequireWritable, db: ImmediateDbDep
) -> ProfileResponse:
    """Record a typed weight for the night it was measured in, replacing any there."""
    try:
        profile = await ProfileService(db).record_weight(
            actor.user_id, profile_id, body.weight_kg, body.measured_at
        )
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Profile not found") from exc
    default_id = await _get_default_profile_id(db, actor.user_id)
    return await _response(db, profile, default_id)
