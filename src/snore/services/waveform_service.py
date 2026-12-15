"""Waveform service for listing and loading waveform data."""

import logging
import threading

from collections import OrderedDict
from datetime import datetime
from typing import Any

import numpy as np

from sqlalchemy import func, select

from snore.analysis.modes.postprocess import match_events_by_start_time
from snore.analysis.queries import latest_analysis_row
from snore.analysis.shared.types import ApneaEvent, HypopneaEvent, RERAEvent
from snore.constants import EVENT_TYPE_HYPOPNEA, EVENT_TYPE_RERA
from snore.database import models
from snore.database.waveform_blobs import (
    WAVEFORM_BLOB_BYTES_PER_SAMPLE,
    deserialize_waveform_blob,
)
from snore.exceptions import NotFoundError, UnreadableWaveformError
from snore.services._base import (
    ProfileScopedService,
    require_owned_session,
    session_device_join,
)
from snore.services.lttb import lttb_downsample
from snore.services.schemas import (
    EventComparisonDetail,
    EventComparisonResult,
    WaveformInfo,
)

__all__ = ["WaveformService", "clear_waveform_array_cache"]

logger = logging.getLogger(__name__)

# Byte cap for the deserialized-array cache below.  A full night of 25 Hz flow
# is ~5.8 MB (float32 timestamps + values); 64 MB holds ~11 such channels.
# Exposed as a module constant so tests can monkeypatch it (read fresh on every
# insert, so a patched value takes effect immediately).
WAVEFORM_ARRAY_CACHE_MAX_BYTES = 64 * 1024 * 1024

# ``(Waveform.id, Session.import_date)``; see :class:`_WaveformArrayCache`.
type _WaveformCacheKey = tuple[int, datetime]


def _comparison_event_type(event: ApneaEvent | HypopneaEvent | RERAEvent) -> str:
    """Return the event's type code; hypopneas and RERAs carry no ``event_type``."""
    if isinstance(event, HypopneaEvent):
        return EVENT_TYPE_HYPOPNEA
    if isinstance(event, RERAEvent):
        return EVENT_TYPE_RERA
    return event.event_type


def _programmatic_detail(
    event: ApneaEvent | HypopneaEvent | RERAEvent,
) -> EventComparisonDetail:
    """Build the comparison detail for an unmatched programmatic event."""
    return EventComparisonDetail(
        event_type=_comparison_event_type(event),
        start_time=event.start_time,
        duration=event.duration,
        source="programmatic",
        confidence=event.confidence,
        flow_reduction=None if isinstance(event, RERAEvent) else event.flow_reduction,
    )


class _WaveformArrayCache:
    """Module-level, byte-capped LRU of deserialized waveform arrays.

    Keyed by ``(Waveform.id, Session.import_date)``.  ``Waveform.id`` alone is
    not an identity: it is a bare SQLite rowid alias (no
    ``sqlite_autoincrement``), so a later insert can reuse a deleted row's id.
    ``import_date`` closes that gap.  Waveform rows are only ever inserted with
    a brand-new session and ``import_date`` is never rewritten, so a reused id
    always arrives with a different ``import_date`` and misses the cache,
    including when that row belongs to another profile.

    The key cannot be reused, so correctness does not depend on anyone calling
    :func:`clear_waveform_array_cache`, which matters because a separate process
    (``snore import``) can delete and insert rows without reaching this memory.
    Both key parts are read fresh from the DB on every request; an entry for a
    deleted row is simply never looked up again and ages out through the LRU.

    Threads: in the API server, reads run on the event loop (the ``get_waveform``
    route) while the database reset job clears from its worker thread, and
    multi-channel ``snore waveform show`` loads up to four channels on worker
    threads.  The lock is only ever held for in-memory bookkeeping, so taking it
    on the event loop cannot stall the server.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[_WaveformCacheKey, tuple[np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        self._total_bytes = 0
        self._lock = threading.Lock()

    def get(self, key: _WaveformCacheKey) -> tuple[np.ndarray, np.ndarray] | None:
        """Return cached ``(timestamps, values)`` for a key, or ``None``."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(
        self, key: _WaveformCacheKey, timestamps: np.ndarray, values: np.ndarray
    ) -> None:
        """Insert arrays for a key, evicting least-recently-used past the cap.

        ``get`` is called before ``put`` on the miss path, so a repeat key is not
        expected; the guard makes a double insert idempotent rather than
        double-counting bytes.  The just-inserted entry is never evicted, so a
        single oversized channel is still served (all others make way for it).
        """
        with self._lock:
            if key in self._entries:
                return
            self._entries[key] = (timestamps, values)
            self._total_bytes += timestamps.nbytes + values.nbytes
            while (
                self._total_bytes > WAVEFORM_ARRAY_CACHE_MAX_BYTES
                and len(self._entries) > 1
            ):
                _, (old_ts, old_vals) = self._entries.popitem(last=False)
                self._total_bytes -= old_ts.nbytes + old_vals.nbytes

    def clear(self) -> None:
        """Drop all entries."""
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


_waveform_array_cache = _WaveformArrayCache()


def clear_waveform_array_cache() -> None:
    """Drop every entry in the module-level deserialized-array cache.

    User-requested deletes call this so deleted health data doesn't linger in
    memory until LRU eviction.  Nothing depends on it for correctness (see
    :class:`_WaveformArrayCache`), and it is best-effort: a read already in flight
    can re-add an entry, which can never be served and ages out through the LRU.
    """
    _waveform_array_cache.clear()


class WaveformService(ProfileScopedService):
    """Service for waveform listing and loading operations."""

    async def _assert_session_owned(self, session_id: int) -> None:
        """Raise NotFoundError if session_id doesn't belong to this profile."""
        await require_owned_session(self.db_session, self.profile_id, session_id)

    async def list_waveforms(self, session_id: int) -> list[WaveformInfo]:
        """
        List available waveform types for a session.

        Returns empty list if no waveforms found.

        ``sample_count`` is derived from the blob's byte length, not the stored
        column, so a listed channel whose stored count is NULL or wrong can still
        fail to load.

        Args:
            session_id: Database session ID

        Returns:
            List of WaveformInfo objects with metadata
        """
        await self._assert_session_owned(session_id)
        # Bare length() is answered from the record header, while sample_count is
        # stored after the blob and would walk its overflow chain.
        rows = (
            await self.db_session.execute(
                select(
                    models.Waveform.waveform_type,
                    models.Waveform.sample_rate,
                    models.Waveform.unit,
                    func.length(models.Waveform.data_blob).label("blob_bytes"),
                )
                .where(models.Waveform.session_id == session_id)
                .order_by(models.Waveform.waveform_type)
            )
        ).all()

        result = []
        for row in rows:
            sample_count, stray_bytes = divmod(
                row.blob_bytes, WAVEFORM_BLOB_BYTES_PER_SAMPLE
            )
            if stray_bytes:
                logger.warning(
                    "Waveform blob is not a whole number of samples: "
                    "session_id=%s, type=%s, stray_bytes=%s",
                    session_id,
                    row.waveform_type,
                    stray_bytes,
                )
            duration_seconds = (
                sample_count / row.sample_rate if row.sample_rate > 0 else 0
            )
            result.append(
                WaveformInfo(
                    waveform_type=row.waveform_type,
                    sample_rate=row.sample_rate,
                    sample_count=sample_count,
                    unit=row.unit,
                    duration_hours=duration_seconds / 3600,
                )
            )
        return result

    async def _fetch_waveform_metadata(
        self, session_id: int, waveform_type: str
    ) -> tuple[dict[str, Any], _WaveformCacheKey]:
        """Light query for a Waveform row's scalar metadata, WITHOUT the blob.

        Selects only ``waveforms`` columns stored before ``data_blob`` (see the
        note on :class:`models.Waveform`), so SQLite doesn't walk its overflow
        chain.  ``sample_count`` is stored after the blob, so this dict omits it
        and :meth:`get_waveform_data` adds it from the array length.

        Scoped to this profile through Session → Device, so a row the profile
        does not own reads as not found.

        Returns:
            Tuple of (metadata, the row's array cache key).  The key is returned
            separately because ``import_date`` is not part of the metadata
            contract.

        Raises:
            ValueError: If the waveform row is not found.
        """
        row = (
            await self.db_session.execute(
                session_device_join(
                    select(
                        models.Waveform.id,
                        models.Waveform.session_id,
                        models.Waveform.waveform_type,
                        models.Waveform.sample_rate,
                        models.Waveform.unit,
                        models.Waveform.min_value,
                        models.Waveform.max_value,
                        models.Waveform.mean_value,
                        models.Session.import_date,
                    ).join(models.Waveform.session)
                ).where(
                    models.Waveform.session_id == session_id,
                    models.Waveform.waveform_type == waveform_type,
                    self._profile_filter(),
                )
            )
        ).first()

        if row is None:
            raise ValueError(
                f"Waveform not found: session_id={session_id}, type={waveform_type}"
            )

        (
            waveform_id,
            wf_session_id,
            wf_type,
            sample_rate,
            unit,
            min_value,
            max_value,
            mean_value,
            import_date,
        ) = row
        metadata = {
            "waveform_id": waveform_id,
            "session_id": wf_session_id,
            "waveform_type": wf_type,
            "sample_rate": sample_rate,
            "unit": unit,
            "min_value": min_value,
            "max_value": max_value,
            "mean_value": mean_value,
        }
        return metadata, (waveform_id, import_date)

    async def get_waveform_data(
        self,
        session_id: int,
        waveform_type: str,
        max_points: int | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """
        Load waveform data with optional windowing and LTTB downsampling.

        Structured as two explicit phases (§7 I/O–compute split):

        1. **I/O phase**: ``_assert_session_owned`` (ownership check, always
           first — the cache never bypasses it) then a light metadata-only query.
           On a cache miss this phase also reads ``data_blob`` and the stored
           ``sample_count`` by row id (the metadata query already resolved it).
           The injected session is used only here.
        2. **Compute phase** (``deserialize_waveform_blob``): converts raw bytes to
           numpy arrays.  No DB session access occurs here.

        Deserialized arrays are cached module-level by row id and session import
        date (see :class:`_WaveformArrayCache`), so a warm request needs neither
        the blob read nor the deserialize.  Metadata other than ``sample_count``
        comes from the fresh light query, so unit/sample_rate/etc. stay current;
        ``sample_count`` is the length of the full channel array.  Cached arrays
        are marked read-only; the windowing slice below is a read-only view of
        them, and the no-window/no-downsample path returns the read-only arrays
        directly (the router only reads them via ``.tolist()``; LTTB allocates
        its own output).

        Args:
            session_id: Database session ID
            waveform_type: Type of waveform to load
            max_points: If set, downsample to this many points: LTTB, or for a
                categorical channel its run starts, or no samples when those
                exceed it
            start_seconds: If set, filter timestamps >= this value
            end_seconds: If set, filter timestamps <= this value

        Returns:
            Tuple of (timestamps, values, metadata)

        Raises:
            NotFoundError: If the session or waveform is not found
            UnreadableWaveformError: If the stored blob is corrupt or empty
        """
        # --- I/O phase: DB access only ---
        # Ownership check stays FIRST: the cache must never serve a row to a
        # profile that does not own its session.
        await self._assert_session_owned(session_id)
        try:
            metadata, cache_key = await self._fetch_waveform_metadata(
                session_id, waveform_type
            )
        except ValueError as e:
            raise NotFoundError(str(e)) from e

        # --- Compute phase: no DB session needed unless the blob must be read ---
        # Do NOT close self.db_session here: the caller may hold it open for
        # subsequent queries (e.g. loading analysis overlays in waveform show).
        cached = _waveform_array_cache.get(cache_key)
        if cached is None:
            # Fetch the blob and its stored count, keyed by the id the metadata
            # query already resolved.  The stored count validates the blob's size
            # independently of the blob's own length, and the overflow chain is
            # being walked anyway; a count derived from the blob here would make
            # that validation a tautology.  A request reads one snapshot on SQLite
            # WAL, so this always finds that row there; the session filter and the
            # None check are defensive, and fail as the same 404 as a metadata
            # miss above.
            blob_row = (
                await self.db_session.execute(
                    select(
                        models.Waveform.data_blob, models.Waveform.sample_count
                    ).where(
                        models.Waveform.id == metadata["waveform_id"],
                        models.Waveform.session_id == session_id,
                    )
                )
            ).first()
            if blob_row is None:
                raise NotFoundError(
                    f"Waveform not found: session_id={session_id}, type={waveform_type}"
                )
            blob, stored_sample_count = blob_row
            try:
                timestamps, values = deserialize_waveform_blob(
                    blob, stored_sample_count or 0
                )
            except ValueError as exc:
                raise UnreadableWaveformError(
                    f"{waveform_type} data unreadable for session {session_id}"
                ) from exc
            # Freeze so a caller (or a windowing view, which shares this buffer)
            # can never mutate the shared cached arrays.
            timestamps.flags.writeable = False
            values.flags.writeable = False
            _waveform_array_cache.put(cache_key, timestamps, values)
        else:
            timestamps, values = cached

        # Full-channel count, taken here before windowing rebinds the arrays.
        metadata["sample_count"] = len(timestamps)

        if start_seconds is not None or end_seconds is not None:
            # Timestamps are ascending, so bound the window with binary search
            # instead of a full-length boolean mask.  ``left``/``right`` reproduce
            # the old inclusive mask exactly: lo is the first ts >= start, hi is
            # one past the last ts <= end.  Both bounds one-sided or absent (0 /
            # len) and empty results (lo >= hi) fall out naturally.
            lo = (
                int(np.searchsorted(timestamps, start_seconds, side="left"))
                if start_seconds is not None
                else 0
            )
            hi = (
                int(np.searchsorted(timestamps, end_seconds, side="right"))
                if end_seconds is not None
                else len(timestamps)
            )
            timestamps = timestamps[lo:hi]
            values = values[lo:hi]

        # Deferred: importing the breath package at module load closes an import
        # cycle through snore.analysis.rx_tracker.
        from snore.services.breath.algorithms import run_starts  # noqa: PLC0415
        from snore.services.breath.dtos import (  # noqa: PLC0415
            CATEGORICAL_WAVEFORM_CHANNELS,
        )

        metadata["categorical"] = waveform_type in CATEGORICAL_WAVEFORM_CHANNELS
        metadata["thinning"] = "none"
        if max_points and len(timestamps) > max_points:
            if metadata["categorical"]:
                timestamps, values = run_starts(
                    timestamps, values, metadata.get("sample_rate") or 0.0
                )
                metadata["thinning"] = "run_starts"
                if len(timestamps) > max_points:
                    # Thinning further would invent a code sequence the device
                    # never produced; the client zooms in instead.
                    timestamps, values = timestamps[:0], values[:0]
                    metadata["thinning"] = "unavailable"
            else:
                timestamps, values = lttb_downsample(timestamps, values, max_points)
                metadata["thinning"] = "lttb"

        return timestamps, values, metadata

    async def _load_analysis_result(self, session_id: int) -> Any:
        """Load the latest AnalysisResult row for a session, returning a validated result object."""
        from snore.analysis.types import AnalysisResult as _AnalysisResult

        analysis_row = await latest_analysis_row(self.db_session, session_id)
        if analysis_row is None:
            return None
        return _AnalysisResult.from_stored_json(analysis_row.programmatic_result_json)

    async def compare_events(
        self,
        session_id: int,
        mode: str = "aasm",
    ) -> EventComparisonResult:
        """
        Compare machine vs programmatic apneas + hypopneas for a session.

        Both sides are pooled and matched one-to-one by start time with the
        batch-validation matcher, so each event is in at most one pair.  RERAs
        join the pool only when the device scored some (as in
        ``EventDetector.validate_against_machine_events``): many ResMed
        configurations never emit RE, and unmatched detections must not count
        as false positives against absent ground truth.

        Args:
            session_id: Database session ID
            mode: Detection mode to compare

        Returns:
            EventComparisonResult with matched count, false negatives and
            false positives

        Raises:
            NotFoundError: If no analysis result found or mode not available
        """
        from snore.analysis.utils import convert_machine_events, convert_machine_reras

        await self._assert_session_owned(session_id)
        result = await self._load_analysis_result(session_id)

        if result is None:
            raise NotFoundError("No analysis results found for this session")

        if mode not in result.mode_results:
            raise NotFoundError(f"Mode '{mode}' not found in analysis results")

        mode_result = result.mode_results[mode]

        machine_apneas, machine_hypopneas = convert_machine_events(
            result.machine_events or []
        )
        all_machine: list[ApneaEvent | HypopneaEvent | RERAEvent] = [
            *machine_apneas,
            *machine_hypopneas,
        ]
        all_prog: list[ApneaEvent | HypopneaEvent | RERAEvent] = [
            *mode_result.apneas,
            *mode_result.hypopneas,
        ]
        machine_reras = convert_machine_reras(result.machine_events or [])
        if machine_reras:
            all_machine.extend(machine_reras)
            all_prog.extend(mode_result.reras)

        matches = match_events_by_start_time(
            sorted(all_prog, key=lambda e: e.start_time),
            sorted(all_machine, key=lambda e: e.start_time),
        )

        return EventComparisonResult(
            session_id=session_id,
            mode=mode,
            machine_event_count=len(all_machine),
            programmatic_event_count=len(all_prog),
            matched_events=len(matches.matched),
            false_negatives=[
                EventComparisonDetail(
                    event_type=_comparison_event_type(event),
                    start_time=event.start_time,
                    duration=event.duration,
                    source="machine",
                    confidence=None,
                    flow_reduction=None,
                )
                for event in matches.false_negatives
            ],
            false_positives_apnea=[
                _programmatic_detail(event)
                for event in matches.false_positives
                if isinstance(event, ApneaEvent)
            ],
            false_positives_hypopnea=[
                _programmatic_detail(event)
                for event in matches.false_positives
                if isinstance(event, HypopneaEvent)
            ],
            false_positives_rera=[
                _programmatic_detail(event)
                for event in matches.false_positives
                if isinstance(event, RERAEvent)
            ],
        )
