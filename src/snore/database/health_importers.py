"""Database importers for Apple Health samples and nightly sleep summaries."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from typing import cast

from sqlalchemy import Float, String, Table, bindparam, delete, func, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.ext.asyncio import AsyncSession

from snore.database.models import (
    HealthNightlySummary,
    HealthSample,
    HealthSampleUuid,
    utc_now,
)
from snore.parsers.apple_health.models import RawHealthRecord
from snore.parsers.apple_health.normalize import SLEEP_TYPE

__all__ = ["HealthSampleImporter"]

# A sample's row by its dedup key, for an executemany over the batch: the
# COALESCE sentinels mirror uq_health_sample_dedup so NULL values match.
_DEDUP_KEY_MATCH = (
    HealthSample.profile_id == bindparam("profile_id"),
    HealthSample.record_type == bindparam("record_type"),
    HealthSample.source_name == bindparam("source_name"),
    HealthSample.start_time == bindparam("start_time"),
    HealthSample.end_time == bindparam("end_time"),
    func.coalesce(HealthSample.value_text, "")
    == func.coalesce(bindparam("value_text", type_=String), ""),
    func.coalesce(HealthSample.value_num, -1.0)
    == func.coalesce(bindparam("value_num", type_=Float), -1.0),
)

# Stage sets for summary computation.
_STAGE_SLEEP = frozenset({"AsleepCore", "AsleepDeep", "AsleepREM"})
_TOTAL_SLEEP_STAGES = frozenset(
    {"AsleepCore", "AsleepDeep", "AsleepREM", "AsleepUnspecified"}
)


class HealthSampleImporter:
    """Bulk-insert Apple Health samples and recompute nightly sleep summaries."""

    async def insert_samples_batch(
        self,
        samples: Sequence[RawHealthRecord],
        profile_id: int,
        db: AsyncSession,
    ) -> tuple[int, int, set[date]]:
        """Insert a batch of records, skipping duplicates via the expression-index dedup.

        Returns (inserted, skipped_duplicates, affected_night_dates).
        affected_night_dates conservatively includes every night in the batch —
        recompute is idempotent so over-recomputing an unaffected night is safe.
        """
        if not samples:
            return 0, 0, set()

        now = utc_now()
        rows = [
            {
                "profile_id": profile_id,
                "record_type": s.record_type,
                "source_name": s.source_name,
                "source_version": s.source_version,
                "device_info": s.device_info,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "value_text": s.value_text,
                "value_num": s.value_num,
                "unit": s.unit,
                "night_date": s.night_date,
                "utc_offset_seconds": s.utc_offset_seconds,
                "ingest_channel": s.ingest_channel,
                "imported_at": now,
            }
            for s in samples
        ]

        # INSERT OR IGNORE — no index_elements because the dedup constraint is an
        # expression index (COALESCE sentinels). A column-list conflict target would
        # not match it; the catch-all form maps to INSERT OR IGNORE in SQLite and
        # ON CONFLICT DO NOTHING in PostgreSQL, both of which work without a target.
        # An executemany on the Core table: the statement compiles once per row
        # shape, where a multi-VALUES statement recompiled all ~28,000 bind
        # parameters on every batch.  (The ORM class would take the bulk path.)
        result = await db.execute(
            insert(cast("Table", HealthSample.__table__)).on_conflict_do_nothing(),
            rows,
        )

        # sqlite3's executemany rowcount sums changes() over the rows, so it
        # counts rows actually inserted, not ignored (see test_health_importers.py).
        rowcount: int = getattr(result, "rowcount", -1)
        inserted = rowcount if rowcount >= 0 else 0
        skipped = len(samples) - inserted
        affected = {s.night_date for s in samples}
        return inserted, skipped, affected

    async def first_new_sample_id(self, db: AsyncSession) -> int:
        """Return the id the next inserted sample row will get, or a lower one.

        Rows inserted later in the same write transaction have ids at least this.
        """
        max_id = await db.scalar(select(func.max(HealthSample.id)))
        return (max_id or 0) + 1

    async def uuid_rows(
        self, uuids: Sequence[str], profile_id: int, db: AsyncSession
    ) -> dict[str, int]:
        """Return ``{uuid: health_sample_id}`` for the mapped ones among ``uuids``."""
        if not uuids:
            return {}
        result = await db.execute(
            select(
                HealthSampleUuid.external_uuid, HealthSampleUuid.health_sample_id
            ).where(
                HealthSampleUuid.profile_id == profile_id,
                HealthSampleUuid.external_uuid.in_(uuids),
            )
        )
        return {u: row_id for u, row_id in result.all()}

    async def map_uuids(
        self,
        samples: Sequence[RawHealthRecord],
        profile_id: int,
        db: AsyncSession,
    ) -> None:
        """Point each sample's UUID at the stored row holding the sample's content.

        Run after ``insert_samples_batch``, so every sample's dedup key has a
        row: its own, an ``export.zip`` row's, or that of another HealthKit
        sample with identical content.  A UUID already mapped elsewhere is moved,
        because the UUID, not the content, identifies the sample.  One
        executemany for the whole batch.
        """
        params = [
            {
                "profile_id": profile_id,
                "external_uuid": s.external_uuid,
                "record_type": s.record_type,
                "source_name": s.source_name,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "value_text": s.value_text,
                "value_num": s.value_num,
            }
            for s in samples
            if s.external_uuid is not None
        ]
        if not params:
            return
        # The Core table, not the ORM class: an ORM insert with a parameter
        # list takes the bulk-insert path, which does not support from_select.
        stmt = insert(cast("Table", HealthSampleUuid.__table__)).from_select(
            ["profile_id", "external_uuid", "health_sample_id"],
            select(
                bindparam("profile_id"),
                bindparam("external_uuid", type_=String),
                HealthSample.id,
            ).where(*_DEDUP_KEY_MATCH),
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=["profile_id", "external_uuid"],
            set_={"health_sample_id": stmt.excluded.health_sample_id},
        )
        await db.execute(stmt, params)

    async def unmap_uuids(
        self, uuids: Sequence[str], profile_id: int, db: AsyncSession
    ) -> set[int]:
        """Remove these UUIDs' mappings; return the row ids they pointed at."""
        if not uuids:
            return set()
        result = await db.execute(
            delete(HealthSampleUuid)
            .where(
                HealthSampleUuid.profile_id == profile_id,
                HealthSampleUuid.external_uuid.in_(uuids),
            )
            .returning(HealthSampleUuid.health_sample_id)
        )
        return set(result.scalars())

    async def delete_unmapped_rows(
        self, row_ids: set[int], db: AsyncSession
    ) -> tuple[int, set[date]]:
        """Delete those of ``row_ids`` that no UUID maps to any longer.

        Pass only rows that had a mapping, so zip rows that no UUID ever matched
        are never deleted.  Returns ``(deleted, night_dates_of_deleted_sleep_rows)``.
        """
        if not row_ids:
            return 0, set()
        still_mapped = (
            select(HealthSampleUuid.health_sample_id)
            .where(HealthSampleUuid.health_sample_id == HealthSample.id)
            .exists()
        )
        result = await db.execute(
            delete(HealthSample)
            .where(HealthSample.id.in_(row_ids), ~still_mapped)
            .returning(HealthSample.record_type, HealthSample.night_date)
        )
        rows = result.all()
        return len(rows), {n for t, n in rows if t == SLEEP_TYPE}

    async def recompute_nightly_summary(
        self,
        profile_id: int,
        night_date: date,
        db: AsyncSession,
    ) -> None:
        """Delete-and-recompute the nightly sleep summary for one profile+night.

        If no sleep samples exist for this night, removes the summary row if present.
        """
        result = await db.execute(
            select(HealthSample).where(
                HealthSample.profile_id == profile_id,
                HealthSample.record_type == SLEEP_TYPE,
                HealthSample.night_date == night_date,
            )
        )
        samples = list(result.scalars().all())

        if not samples:
            await db.execute(
                delete(HealthNightlySummary).where(
                    HealthNightlySummary.profile_id == profile_id,
                    HealthNightlySummary.night_date == night_date,
                )
            )
            return

        # Group by source and choose the preferred one.
        by_source: dict[str, list[HealthSample]] = defaultdict(list)
        for s in samples:
            by_source[s.source_name].append(s)

        preferred = _pick_preferred_source(by_source)

        # Sum interval durations per canonical stage value from the preferred source.
        stage_secs: dict[str, float] = {}
        for s in by_source[preferred]:
            dur = (s.end_time - s.start_time).total_seconds()
            val = s.value_text or ""
            stage_secs[val] = stage_secs.get(val, 0.0) + dur

        total_sleep = sum(stage_secs.get(v, 0.0) for v in _TOTAL_SLEEP_STAGES)
        awake = stage_secs.get("Awake", 0.0)
        core = stage_secs.get("AsleepCore", 0.0)
        deep = stage_secs.get("AsleepDeep", 0.0)
        rem = stage_secs.get("AsleepREM", 0.0)
        unspecified = stage_secs.get("AsleepUnspecified", 0.0)

        time_in_bed = stage_secs.get("InBed", 0.0)
        # watchOS stopped emitting standalone InBed samples around late 2024; when absent,
        # the stage+awake session defines the in-bed period, matching Apple's own semantics.
        if time_in_bed == 0.0 and (total_sleep > 0 or awake > 0):
            time_in_bed = total_sleep + awake

        # None only when the denominator is zero — undefined, not zero efficiency.
        sleep_efficiency = (
            (total_sleep / time_in_bed * 100) if time_in_bed > 0 else None
        )
        stage_coverage = (
            ((core + deep + rem) / total_sleep * 100) if total_sleep > 0 else None
        )

        now = utc_now()

        # Simple select-then-insert-or-update; runs inside the caller's transaction.
        existing = (
            (
                await db.execute(
                    select(HealthNightlySummary).where(
                        HealthNightlySummary.profile_id == profile_id,
                        HealthNightlySummary.night_date == night_date,
                    )
                )
            )
            .scalars()
            .first()
        )

        if existing is not None:
            existing.preferred_source = preferred
            existing.time_in_bed_seconds = time_in_bed
            existing.total_sleep_seconds = total_sleep
            existing.core_seconds = core
            existing.deep_seconds = deep
            existing.rem_seconds = rem
            existing.awake_seconds = awake
            existing.unspecified_seconds = unspecified
            existing.sleep_efficiency_pct = sleep_efficiency
            existing.stage_coverage_pct = stage_coverage
            existing.computed_at = now
        else:
            db.add(
                HealthNightlySummary(
                    profile_id=profile_id,
                    night_date=night_date,
                    preferred_source=preferred,
                    time_in_bed_seconds=time_in_bed,
                    total_sleep_seconds=total_sleep,
                    core_seconds=core,
                    deep_seconds=deep,
                    rem_seconds=rem,
                    awake_seconds=awake,
                    unspecified_seconds=unspecified,
                    sleep_efficiency_pct=sleep_efficiency,
                    stage_coverage_pct=stage_coverage,
                    computed_at=now,
                )
            )


def _pick_preferred_source(by_source: dict[str, list[HealthSample]]) -> str:
    """Choose the preferred source for nightly summary computation.

    Priority:
    1. Source whose lowercased name contains "watch" AND has stage records
       (AsleepCore / AsleepDeep / AsleepREM).
    2. Any source with records.

    Tie-break within each group: most total sleep seconds (TOTAL_SLEEP_STAGES),
    then lexicographic source name (ascending).
    """

    def _total_sleep_secs(records: list[HealthSample]) -> float:
        return sum(
            (r.end_time - r.start_time).total_seconds()
            for r in records
            if (r.value_text or "") in _TOTAL_SLEEP_STAGES
        )

    def _has_stage(records: list[HealthSample]) -> bool:
        return any((r.value_text or "") in _STAGE_SLEEP for r in records)

    watch = sorted(
        [
            n
            for n, recs in by_source.items()
            if "watch" in n.lower() and _has_stage(recs)
        ],
        key=lambda n: (-_total_sleep_secs(by_source[n]), n),
    )
    if watch:
        return watch[0]

    return sorted(
        list(by_source),
        key=lambda n: (-_total_sleep_secs(by_source[n]), n),
    )[0]
