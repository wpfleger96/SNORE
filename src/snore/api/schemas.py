from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal, cast

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NaiveDatetime,
    Strict,
    StringConstraints,
    WithJsonSchema,
    model_validator,
)

from snore.services.schemas import (
    AnalysisSelection,
    DayDetail,
    DayExperimentalMetrics,
    DayListItem,
    DeleteDataResult,
    HealthKitBatchResult,
    HealthNightDetailRead,
    HealthNightSummaryRead,
    HealthSampleRead,
    ImportSource,
    MaskLogEntryResponse,
    NightSearchResult,
    NumberCondition,
    RecomputeDaysResult,
    ResetResult,
    RxAllResponse,
    RxChangesResponse,
    RxComparisonResponse,
    RxPeriodResponse,
    RxSettingChange,
    TextCondition,
)

DISPLAY_NAME_MAX_LEN: int = 150

__all__ = [
    "DISPLAY_NAME_MAX_LEN",
    "MessageResponse",
    "AnalysisMode",
    "PaginatedResponse",
    "WaveformDataResponse",
    "SessionEnabledRequest",
    "SessionDeleteRequest",
    "BulkDeletePreviewRequest",
    "AnalysisRunRequest",
    "AnalysisDeleteRequest",
    "BatchAnalysisRequest",
    "ValidationRequest",
    "DateRangeValidationRequest",
    "FlValidationRequest",
    "BreathTrendsValidationRequest",
    "ReraValidationRequest",
    "EventItem",
    "DayDetail",
    "DayExperimentalMetrics",
    "DayListItem",
    "RxAllResponse",
    "RxPeriodResponse",
    "RxComparisonResponse",
    "RxSettingChange",
    "RxChangesResponse",
    "MaskLogEntryResponse",
    "MaskLogCreateRequest",
    "MaskLogUpdateRequest",
    "DaySearchRequest",
    "NightBookmarkCreateRequest",
    "NightSearchResult",
    "NightBookmarkUpdateRequest",
    "NightJournalUpdateRequest",
    "AnalysisJobStatus",
    "AnalysisJobsListResponse",
    "AnalysisJobEnqueued",
    "RecomputeDaysJobStatus",
    "ResetJobEnqueued",
    "ResetJobStatus",
    "ValidatorType",
    "ValidationRunRequest",
    "ValidationRunStatus",
    "ValidationRunDetail",
    "ValidationRunsListResponse",
    "ImportSourceResultSummary",
    "ImportResultSummary",
    "LinkedAnalysisSummary",
    "HealthImportResultSummary",
    "PipelineJobStatus",
    "PipelineJobsListResponse",
    "DateListResponse",
    # Re-exported Apple Health read schemas
    "HealthNightSummaryRead",
    "HealthNightDetailRead",
    "HealthSampleRead",
    "HealthKitBatchResult",
    "HealthKitQuantitySample",
    "HealthKitSample",
    "HealthKitSleepSample",
    "HealthSamplesBatch",
]


class MessageResponse(BaseModel):
    message: str


class TotpLoginResponse(MessageResponse):
    # Set only when the TOTP step finishes a phone-app Google sign-in.
    app_redirect: str | None = None


class PaginatedResponse[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


WaveformType = Literal[
    "flow",
    "pressure",
    "therapy_pressure",
    "epap",
    "leak",
    "mv",
    "rr",
    "tv",
    "spo2",
    "pulse",
    "fl",
    "snore",
    "ie_ratio",
    "ti",
    "pressure_hr",
    "trigger_cycle",
]


class WaveformDataResponse(BaseModel):
    timestamps: list[float]
    values: list[float] = Field(
        description="Waveform samples (possibly LTTB-downsampled)"
    )
    sample_rate: float = Field(description="Sample rate (Hz)")
    unit: str
    total_samples: int
    downsampled: bool = Field(
        description="Fewer samples returned than the whole channel holds, including "
        "when a window was requested; see thinning for whether LTTB ran"
    )
    returned_samples: int
    thinning: Literal["none", "lttb", "run_starts", "unavailable"] = Field(
        description=(
            "none: every sample in the window; lttb: thinned; run_starts: each "
            "code change kept (exact as steps); unavailable: too many code changes "
            "for max_points, no samples returned"
        )
    )
    categorical: bool = Field(description="Codes: draw as steps with integer ticks")


class SessionEnabledRequest(BaseModel):
    enabled: bool


class SessionDeleteRequest(BaseModel):
    session_ids: list[int]


class BulkDeletePreviewRequest(BaseModel):
    session_ids: list[int] | None = None
    device: str | None = None
    from_date: date | None = None
    to_date: date | None = None
    delete_all: bool = False


AnalysisMode = Literal["aasm", "aasm_relaxed", "resmed"]


class AnalysisRunRequest(BaseModel):
    modes: list[AnalysisMode] = Field(
        default_factory=lambda: cast(list[AnalysisMode], ["aasm"])
    )
    primary_mode: str | None = Field(
        default=None,
        description=(
            "Mode whose recovery markers are persisted. "
            "Must be a member of `modes` when supplied; "
            "defaults to 'aasm' when 'aasm' is in modes, else to the sole mode "
            "when modes has one entry; required otherwise."
        ),
    )
    store_results: bool = True


class AnalysisDeleteRequest(BaseModel):
    session_ids: list[int] = Field(default_factory=list)
    all_versions: bool = False


class EventItem(BaseModel):
    id: int
    event_type: str
    start_time: float
    duration_seconds: float | None = Field(
        default=None,
        description=(
            "Device-recorded event duration (s); null when the device recorded "
            "none, which is always the case for ResMed hypopneas and RERAs"
        ),
    )
    offset_seconds: float
    spo2_drop: float | None = Field(default=None, description="SpO2 drop (%)")
    peak_flow_limitation: float | None = Field(
        default=None, description="Peak flow limitation"
    )


class BatchAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    from_date: date | None = None
    to_date: date | None = None
    only: AnalysisSelection | None = Field(
        default=None,
        description=(
            "Restrict the batch to analyzable sessions (those with a flow waveform): "
            "'missing' selects sessions with no analysis yet; 'stale' selects "
            "sessions whose latest analysis came from an older algorithm version. "
            "Composable with from_date/to_date; when set, from_date and to_date "
            "are optional."
        ),
    )
    modes: list[AnalysisMode] = Field(
        default_factory=lambda: cast(list[AnalysisMode], ["aasm"])
    )
    primary_mode: str | None = Field(
        default=None,
        description=(
            "Mode whose recovery markers are persisted. "
            "Must be a member of `modes` when supplied; "
            "defaults to 'aasm' when 'aasm' is in modes, else to the sole mode "
            "when modes has one entry; required otherwise."
        ),
    )
    store_results: bool = True


class ValidationRequest(BaseModel):
    from_date: date
    to_date: date
    mode: AnalysisMode = "aasm"


class DateRangeValidationRequest(BaseModel):
    """Shared base for signal-validation requests over a ``[from_date, to_date]`` range."""

    from_date: date
    to_date: date

    @model_validator(mode="after")
    def validate_date_order(self) -> DateRangeValidationRequest:
        if self.to_date < self.from_date:
            raise ValueError("to_date must be >= from_date")
        return self


class FlValidationRequest(DateRangeValidationRequest):
    pass


class BreathTrendsValidationRequest(DateRangeValidationRequest):
    pass


class ReraValidationRequest(DateRangeValidationRequest):
    pass


# Apple cross-validation walks its calendar span in 90-night pages in the
# request path, so an unbounded span means thousands of sequential queries.
# One year of nights is far beyond any real Apple Watch export horizon.
_APPLE_CROSS_MAX_SPAN_NIGHTS = 366


class AppleCrossValidationRequest(BaseModel):
    from_date: date
    to_date: date
    device_id: int | None = None

    @model_validator(mode="after")
    def validate_date_order(self) -> AppleCrossValidationRequest:
        if self.to_date < self.from_date:
            raise ValueError("to_date must be >= from_date")
        span_nights = (self.to_date - self.from_date).days + 1
        if span_nights > _APPLE_CROSS_MAX_SPAN_NIGHTS:
            raise ValueError(
                f"Date range spans {span_nights} nights; the maximum is "
                f"{_APPLE_CROSS_MAX_SPAN_NIGHTS}. Narrow the range."
            )
        return self


# Style vocabulary must stay in sync: DB CHECKs (models.py, migrations 008/009), services/mask_epoch_service.py map, ui/src/utils/maskOptions.ts.
MaskStyle = Literal["pillows", "nasal", "full_face"]

_MASK_START_DATE_MIN = date(2000, 1, 1)
_MASK_START_DATE_MAX_FUTURE_DAYS = 366


def _validate_plausible_start_date(value: date) -> date:
    """Reject start dates outside the CPAP-era clinical window."""
    if value < _MASK_START_DATE_MIN:
        raise ValueError("start_date must be on or after 2000-01-01")
    if value > date.today() + timedelta(days=_MASK_START_DATE_MAX_FUTURE_DAYS):
        raise ValueError("start_date must not be more than 366 days in the future")
    return value


PlausibleStartDate = Annotated[date, AfterValidator(_validate_plausible_start_date)]


class _MaskLogFields(BaseModel):
    """Shared optional field set for mask log request bodies."""

    model_config = ConfigDict(extra="forbid")

    brand: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
        ]
        | None
    ) = None
    model: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)
        ]
        | None
    ) = None
    style: MaskStyle | None = None
    start_date: PlausibleStartDate | None = None
    size: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=50)
        ]
        | None
    ) = None
    notes: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
        ]
        | None
    ) = None


class MaskLogCreateRequest(_MaskLogFields):
    """POST body: all fields are optional — an entirely empty create is accepted."""


class MaskLogUpdateRequest(_MaskLogFields):
    """PATCH body: omitted fields are unchanged; explicit null clears any field."""


_JournalNotes = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)
]
_BookmarkNote = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]


class NightJournalUpdateRequest(BaseModel):
    """PATCH body: omitted fields are unchanged; explicit null clears a field."""

    model_config = ConfigDict(extra="forbid")

    notes: _JournalNotes | None = None
    feeling: Annotated[int, Field(ge=0, le=100)] | None = None
    weight_kg: Annotated[float, Field(gt=0, lt=700, allow_inf_nan=False)] | None = None


class DaySearchRequest(BaseModel):
    """Nights must meet every condition; numbers are in metric units."""

    model_config = ConfigDict(extra="forbid")

    conditions: list[
        Annotated[NumberCondition | TextCondition, Field(union_mode="left_to_right")]
    ] = Field(min_length=1, max_length=10)
    from_date: date | None = None
    to_date: date | None = None
    limit: int = Field(default=20, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)


class NightBookmarkCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_time: NaiveDatetime = Field(description="Device wall-clock start")
    end_time: NaiveDatetime = Field(description="Device wall-clock end")
    note: _BookmarkNote | None = None

    @model_validator(mode="after")
    def _ordered(self) -> NightBookmarkCreateRequest:
        if self.end_time < self.start_time:
            raise ValueError("end_time must not be before start_time")
        return self


class NightBookmarkUpdateRequest(BaseModel):
    """PATCH body: omitted fields are unchanged; explicit null clears the note."""

    model_config = ConfigDict(extra="forbid")

    start_time: NaiveDatetime | None = None
    end_time: NaiveDatetime | None = None
    note: _BookmarkNote | None = None


def _normalize_response_timestamp(value: datetime) -> datetime:
    """Normalize an aware response timestamp to UTC."""
    return value.astimezone(UTC)


UTCResponseTimestamp = Annotated[
    AwareDatetime,
    Strict(),
    AfterValidator(_normalize_response_timestamp),
]


class AnalysisJobStatus(BaseModel):
    """Snapshot of one analysis job.

    created_at, started_at, and finished_at are tz-aware UTC datetimes
    serialized as ISO 8601 strings.
    """

    job_id: str
    state: MaintenanceJobStateName
    source: str
    session_count: int
    progress_completed: int
    progress_total: int
    error_message: str | None
    created_at: UTCResponseTimestamp
    started_at: UTCResponseTimestamp | None
    finished_at: UTCResponseTimestamp | None
    owner_user_id: int | None


class AnalysisJobsListResponse(BaseModel):
    jobs: list[AnalysisJobStatus]


class AnalysisJobEnqueued(BaseModel):
    job_id: str
    session_count: int


MaintenanceJobStateName = Literal[
    "queued", "running", "succeeded", "failed", "cancelled"
]


class ResetJobEnqueued(BaseModel):
    job_id: str
    state: MaintenanceJobStateName


class ResetJobStatus(BaseModel):
    """Snapshot of a database reset or data deletion job.

    The job's kind decides which result field can be set; both stay null until
    the job succeeds.
    """

    kind: Literal["reset", "delete_data"]
    state: MaintenanceJobStateName
    error_message: str | None
    reset_result: ResetResult | None
    delete_data_result: DeleteDataResult | None


class RecomputeDaysJobStatus(BaseModel):
    """Snapshot of the admin job that re-derives every Day row."""

    job_id: str
    state: MaintenanceJobStateName
    days_processed: int = Field(description="Days handled so far")
    days_total: int | None = Field(
        description="Days the job will handle; null until it has listed them"
    )
    error_message: str | None
    result: RecomputeDaysResult | None = Field(
        description="Final counts; null until the job succeeds"
    )


# Accepted validator types. events/fl/breaths run today; rera/apple are accepted
# here but rejected with 400 until their sibling validators are registered.
ValidatorType = Literal["events", "fl", "breaths", "rera", "apple"]


class ValidationRunRequest(BaseModel):
    validator_type: ValidatorType
    from_date: date
    to_date: date
    # Query-time knobs (e.g. {"mode": "resmed"} for events); interpreted per
    # validator type. Combined with the engine identity to form the dedup key.
    params: dict[str, object] | None = None
    # Force a fresh run even when a matching succeeded run already exists.
    force: bool = False

    @model_validator(mode="after")
    def validate_date_order(self) -> ValidationRunRequest:
        if self.to_date < self.from_date:
            raise ValueError("to_date must be >= from_date")
        return self


class ValidationRunStatus(BaseModel):
    """Snapshot of one validation run.

    created_at, started_at, and finished_at are tz-aware UTC datetimes
    serialized as ISO 8601 strings.
    """

    run_id: int
    job_id: str | None
    validator_type: str
    date_from: str
    date_to: str
    state: str
    error_message: str | None
    engine_identity: dict[str, object]
    validator_params: dict[str, object]
    owner_user_id: int | None
    created_at: UTCResponseTimestamp
    started_at: UTCResponseTimestamp | None
    finished_at: UTCResponseTimestamp | None
    # True when this run was returned by dedup instead of computed anew.
    reused: bool = False


class ValidationRunDetail(ValidationRunStatus):
    # The whole report blob; None until the run has succeeded.
    report_json: dict[str, object] | None


class ValidationRunsListResponse(BaseModel):
    runs: list[ValidationRunStatus]
    total: int
    limit: int
    offset: int


class ImportSourceResultSummary(BaseModel):
    source: ImportSource
    imported: int
    skipped: int
    failed: int
    warnings: list[str]


class ImportResultSummary(BaseModel):
    """Trimmed ImportResult excluding imported_session_ids (poll-bandwidth)."""

    total_imported: int
    total_skipped: int
    total_failed: int
    warnings: list[str]
    sources: list[ImportSourceResultSummary]


class LinkedAnalysisSummary(BaseModel):
    job_id: str
    state: str
    progress_completed: int
    progress_total: int
    error_message: str | None


class HealthImportResultSummary(BaseModel):
    """Summary of an Apple Health import result attached to a pipeline job."""

    inserted: int
    skipped: int
    nights_recomputed: int


class PipelineJobStatus(BaseModel):
    """Stitched view of one import job and its downstream analysis job.

    created_at, started_at, and finished_at are tz-aware UTC datetimes
    serialized as ISO 8601 strings.
    """

    job_id: str
    job_type: str
    state: str
    stage: str
    file_count: int
    created_at: UTCResponseTimestamp
    started_at: UTCResponseTimestamp | None
    finished_at: UTCResponseTimestamp | None
    progress_message: str | None
    sessions_imported: int | None
    import_result: ImportResultSummary | None
    health_import_result: HealthImportResultSummary | None = None
    error_message: str | None
    analysis_job_id: str | None
    analysis_queued: bool | None
    linked_analysis: LinkedAnalysisSummary | None


class PipelineJobsListResponse(BaseModel):
    jobs: list[PipelineJobStatus]


class DateListResponse(BaseModel):
    dates: list[date]


# ---------------------------------------------------------------------------
# POST /health/samples — HealthKit sync batches
# ---------------------------------------------------------------------------

HEALTH_SYNC_MAX_ITEMS = 2000

HealthKitUuid = Annotated[
    str,
    StringConstraints(
        pattern=r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$",
        to_upper=True,
    ),
]
"""Canonical hyphenated UUID, stored upper-case as HealthKit formats it."""


HEALTH_SYNC_EARLIEST = datetime(1970, 1, 1)
HEALTH_SYNC_LATEST = datetime(2100, 1, 1)
HEALTH_SYNC_MAX_DURATION = timedelta(days=2)


def _local_wall_time(value: datetime) -> datetime:
    if not HEALTH_SYNC_EARLIEST <= value < HEALTH_SYNC_LATEST:
        raise ValueError(
            f"time must be from {HEALTH_SYNC_EARLIEST:%Y-%m-%d} up to, not including,"
            f" {HEALTH_SYNC_LATEST:%Y-%m-%d}"
        )
    # The export.zip import stores whole seconds; match it so the dedup key does.
    return value.replace(microsecond=0)


LocalWallTime = Annotated[
    NaiveDatetime,
    AfterValidator(_local_wall_time),
    # Not ``format: date-time``: that format requires an offset, and these have none.
    WithJsonSchema(
        {
            "type": "string",
            "description": (
                "Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS."
                f" From {HEALTH_SYNC_EARLIEST:%Y-%m-%d} up to, not including,"
                f" {HEALTH_SYNC_LATEST:%Y-%m-%d}. Fractional seconds are truncated."
                f" A sample spans at most {HEALTH_SYNC_MAX_DURATION.days} days."
            ),
            "examples": ["2026-11-27T23:10:00"],
        }
    ),
]


class _HealthKitSampleBase(BaseModel):
    # Forbidding extras is what keeps value_num off sleep samples and
    # value_text off quantity samples.
    model_config = ConfigDict(extra="forbid")

    uuid: HealthKitUuid
    # Provisional until the on-device check of HealthKit data: naive local
    # wall-clock times plus the offset, the same shape the export.zip import stores.
    start_time: LocalWallTime
    end_time: LocalWallTime
    utc_offset_seconds: int = Field(ge=-18 * 3600, le=18 * 3600)
    source_name: str = Field(min_length=1, max_length=200)
    source_version: str | None = Field(default=None, max_length=50)
    device_info: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _duration_in_range(self) -> _HealthKitSampleBase:
        if self.end_time < self.start_time:
            raise ValueError("end_time must not be before start_time")
        if self.end_time - self.start_time > HEALTH_SYNC_MAX_DURATION:
            raise ValueError(
                f"a sample may span at most {HEALTH_SYNC_MAX_DURATION.days} days"
            )
        return self


class HealthKitSleepSample(_HealthKitSampleBase):
    record_type: Literal["HKCategoryTypeIdentifierSleepAnalysis"]
    value_text: Literal[
        "InBed", "AsleepUnspecified", "Awake", "AsleepCore", "AsleepDeep", "AsleepREM"
    ]


class HealthKitQuantitySample(_HealthKitSampleBase):
    record_type: Literal[
        "HKQuantityTypeIdentifierBodyMass",
        "HKQuantityTypeIdentifierHeight",
        "HKQuantityTypeIdentifierOxygenSaturation",
        "HKQuantityTypeIdentifierRespiratoryRate",
        "HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances",
    ]
    value_num: float = Field(allow_inf_nan=False)


HealthKitSample = Annotated[
    HealthKitSleepSample | HealthKitQuantitySample,
    Field(discriminator="record_type"),
]


class HealthSamplesBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_id: int = Field(description="Must equal the device token's sync profile.")
    samples: list[HealthKitSample] = Field(
        default_factory=list, max_length=HEALTH_SYNC_MAX_ITEMS
    )
    deleted_uuids: list[HealthKitUuid] = Field(
        default_factory=list, max_length=HEALTH_SYNC_MAX_ITEMS
    )

    @model_validator(mode="after")
    def _uuids_unique(self) -> HealthSamplesBatch:
        if len({s.uuid for s in self.samples}) != len(self.samples):
            raise ValueError("each sample uuid may appear only once per batch")
        return self
