from __future__ import annotations

import asyncio
import shutil
import tempfile
import threading

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.types import Receive, Scope, Send

from snore.api.deps import ActorDep, DbDep
from snore.constants import DEFAULT_RAW_BACKUP_DIR
from snore.services.backup_service import InvalidSerialError
from snore.services.export_service import ExportService

router = APIRouter()


# Users with an export being built or streamed. Each export can take tens of
# seconds and hundreds of MB of temp disk, so a user gets one at a time.
_active_exports: set[int] = set()
_active_exports_lock = threading.Lock()


def _release_export(user_id: int) -> None:
    with _active_exports_lock:
        _active_exports.discard(user_id)


class _TempExportResponse(FileResponse):
    """Serve an export file, then remove its temp dir and free the user's slot.

    Cleanup runs in ``__call__``'s ``finally`` rather than a ``BackgroundTask``
    because Starlette skips background tasks when the client disconnects
    mid-stream.
    """

    def __init__(
        self, tmpdir: Path, user_id: int, path: Path, media_type: str, filename: str
    ) -> None:
        super().__init__(path, media_type=media_type, filename=filename)
        self.tmpdir = tmpdir
        self.user_id = user_id

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await asyncio.to_thread(shutil.rmtree, self.tmpdir, ignore_errors=True)
            finally:
                _release_export(self.user_id)


@contextmanager
def _export_slot(user_id: int) -> Iterator[Path]:
    """Claim the user's single export slot and a temp dir for one export.

    Raises 429 while the user has another export running. If building the
    export fails, the temp dir is removed and the slot freed; on success,
    ownership of both passes to the ``_TempExportResponse`` that streams it.
    """
    with _active_exports_lock:
        if user_id in _active_exports:
            raise HTTPException(
                status_code=429,
                detail="An export is already running. Wait for it to finish.",
            )
        _active_exports.add(user_id)
    try:
        tmpdir = Path(tempfile.mkdtemp())
    except BaseException:
        _release_export(user_id)
        raise
    try:
        yield tmpdir
    except BaseException:
        shutil.rmtree(tmpdir, ignore_errors=True)
        _release_export(user_id)
        raise


@router.get("/csv")
async def export_csv(
    actor: ActorDep,
    db: DbDep,
    from_date: date | None = Query(default=None),
    to_date: date | None = Query(default=None),
    device: str | None = Query(default=None),
    include_waveforms: bool = Query(default=False),
) -> FileResponse:
    if include_waveforms and not actor.can_write:
        raise HTTPException(
            status_code=403,
            detail="Waveform export is not available for the demo account",
        )
    svc = ExportService(actor.profile_id)
    with _export_slot(actor.user_id) as tmpdir:
        # The service writes several CSV files into a directory; ship them as one zip.
        output_dir = tmpdir / "export"
        await svc.export_csv(
            db,
            output_dir,
            date_from=from_date,
            date_to=to_date,
            device_serial=device,
            include_waveforms=include_waveforms,
        )
        archive = await asyncio.to_thread(
            shutil.make_archive,
            str(tmpdir / "snore_export_csv"),
            "zip",
            root_dir=output_dir,
        )
        # Only the zip is needed while streaming; don't hold both copies on disk.
        await asyncio.to_thread(shutil.rmtree, output_dir)
        return _TempExportResponse(
            tmpdir,
            actor.user_id,
            Path(archive),
            "application/zip",
            "snore_export_csv.zip",
        )


@router.get("/json")
async def export_json(
    actor: ActorDep,
    db: DbDep,
    from_date: date | None = Query(default=None),
    to_date: date | None = Query(default=None),
    device: str | None = Query(default=None),
) -> FileResponse:
    svc = ExportService(actor.profile_id)
    with _export_slot(actor.user_id) as tmpdir:
        output = tmpdir / "export.json"
        await svc.export_json(
            db,
            output,
            date_from=from_date,
            date_to=to_date,
            device_serial=device,
        )
        return _TempExportResponse(
            tmpdir, actor.user_id, output, "application/json", "snore_export.json"
        )


@router.get("/raw")
async def export_raw(
    actor: ActorDep,
    from_date: date | None = Query(default=None),
    to_date: date | None = Query(default=None),
    device: str | None = Query(default=None),
    trim_str: bool = Query(default=False),
) -> FileResponse:
    if trim_str and not (from_date and to_date):
        raise HTTPException(
            status_code=400, detail="trim_str requires both from_date and to_date"
        )
    # Backup root is always the actor's profile-scoped directory — never
    # client-supplied, to prevent cross-profile file access.
    backup_root = DEFAULT_RAW_BACKUP_DIR / str(actor.profile_id)
    svc = ExportService(actor.profile_id, backup_root=backup_root)
    with _export_slot(actor.user_id) as tmpdir:
        try:
            result = await asyncio.to_thread(
                svc.export_raw,
                tmpdir / "snore_export_raw.zip",
                date_from=from_date,
                date_to=to_date,
                device_serial=device,
                trim_str=trim_str,
            )
        except InvalidSerialError:
            raise HTTPException(
                status_code=400, detail="Invalid device serial"
            ) from None
        except FileNotFoundError:
            raise HTTPException(
                status_code=404, detail="No raw backup found for this device"
            ) from None
        return _TempExportResponse(
            tmpdir,
            actor.user_id,
            result.output_path,
            "application/zip",
            "snore_export_raw.zip",
        )
