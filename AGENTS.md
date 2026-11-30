# AGENTS.md

SNORE (Sleep eNvironment Observation & Respiratory Evaluation) is a CLI tool for analyzing CPAP/APAP therapy data with commands for importing, querying, and analyzing sleep therapy sessions.

## Quick Commands

```bash
# Development workflow
just                # Quick check: sync, type-check, lint-check, format-check
just test           # Run all tests
just check-all      # Full quality check + tests
just check          # Full quality check (Python + UI)
just ci             # CI workflow (same as check + test)
just pre-commit     # Pre-commit: sync, type-check, lint, format (Python + UI)
just lint           # Ruff lint with auto-fix
just format         # Ruff format
just sync           # Install dependencies (uv sync)
just dev-api        # Start REST API dev server (with reload)
just dev-ui         # Start Vue UI dev server
just ui-install     # Install UI pnpm dependencies
just ui-build       # Build UI for production

# CLI (local development - always use `uv run snore`)
uv run snore import <path>                     # Import device data
uv run snore session list                      # List sessions
uv run snore session enable/disable <id>       # Toggle session inclusion
uv run snore analysis run --session-id <id>    # Analyze session
uv run snore analysis run --only stale         # Re-analyze sessions with outdated analysis
uv run snore analysis list                     # List sessions with analysis status
uv run snore analysis show --date YYYY-MM-DD   # Show analysis results
uv run snore waveform show --date YYYY-MM-DD --time HH:MM:SS  # Visualize waveform
uv run snore waveform compare --session-id <id> --mode aasm   # Compare detection
uv run snore stats                             # Therapy statistics summary
uv run snore stats --period week --trend       # Period breakdown with trends
uv run snore validate --from YYYY-MM-DD --to YYYY-MM-DD  # Batch validation
uv run snore export raw --from YYYY-MM-DD      # Raw file backup
uv run snore export csv --from YYYY-MM-DD      # CSV export
uv run snore export json --from YYYY-MM-DD --to YYYY-MM-DD  # JSON export
uv run snore serve                             # Start REST API (localhost:8000)
uv run snore rx history                        # Prescription settings history
uv run snore rx current                        # Current prescription settings
uv run snore rx compare                        # Compare prescription periods
uv run snore db drop                           # Drop database (with confirmation)
uv run snore db init                           # Initialize database
uv run snore setup --github                    # Install as uv tool from GitHub
uv run snore upgrade                           # Upgrade to latest version
uv run snore --version                         # Show version and check for updates
uv run snore completions install               # Install shell completions
uv run snore logs show/clear/path              # Log management
```

## Project Structure

```
src/snore/
├── cli/                # CLI commands (Click): groups/, commands/, display/, decorators.py
├── constants.py        # Channel IDs, mappings, flow limitation classes, unit constants
├── completions.py      # Shell completion generation and installation
├── exceptions.py       # Domain exceptions (NotFoundError)
├── metrics.py          # Session metric registry (MetricSpec: day aggregation), export keys, reported_count
├── provenance.py       # experimental_field / is_experimental, EXPERIMENTAL_NOTE, IndexSource
├── logging_config.py   # Logging configuration with rotation
├── types.py            # Shared type definitions
├── analysis/           # Analysis algorithms
│   ├── calculations.py # Metric calculations
│   ├── rx_tracker.py   # Prescription change tracking
│   ├── utils.py        # Analysis utilities
│   ├── service.py      # AnalysisService orchestrator
│   ├── types.py        # AnalysisResult, AnalysisEvent
│   ├── data/
│   │   └── waveform_loader.py  # Database waveform loading
│   ├── shared/         # Core algorithms
│   │   ├── breath_segmenter.py     # Breath segmentation
│   │   ├── feature_extractors.py   # Waveform feature extraction
│   │   ├── flow_limitation.py      # Flow limitation classification
│   │   ├── pattern_detector.py     # CSR, periodic breathing detection
│   │   ├── pulse_detector.py       # Pulse change detection
│   │   └── types.py                # BreathMetrics, ApneaEvent, etc.
│   └── modes/          # Detection modes
│       ├── config.py   # AASM_CONFIG, AASM_RELAXED_CONFIG, RESMED_CONFIG
│       ├── detector.py # EventDetector (detection core)
│       ├── baseline.py # Baseline flow computation
│       ├── postprocess.py # Validate/dedupe/merge + event matching (tolerance)
│       ├── classification.py # Apnea-type classification + confidence
│       └── types.py    # ModeResult, DetectionModeConfig
├── api/                # FastAPI REST API
│   ├── app.py          # FastAPI application factory
│   ├── deps.py         # Dependency injection (get_db)
│   ├── errors.py       # Exception handlers
│   ├── middleware.py    # Auth, CSRF/body-cap, and rate-limit middleware
│   ├── recompute_jobs.py # In-memory background job for /db/recompute-days (admin day recompute)
│   ├── reset_jobs.py   # In-memory background job for /db/reset and /auth/me/delete-data
│   ├── schemas.py      # API request/response schemas
│   └── routers/        # Route handlers
│       ├── auth/       # Auth package: routes_session, routes_invites, routes_google
│       ├── admin.py, me.py, profiles.py, import_data.py
│       ├── analysis.py, days.py, devices.py, events.py
│       ├── rx.py, sessions.py, stats.py, waveforms.py
├── bootstrap/          # Installation and updates
│   ├── core.py         # Shared constants + uv subprocess runner
│   ├── installer.py    # Global uv tool installation
│   ├── updater.py      # Version upgrade logic
│   └── version.py      # Version management
├── database/           # SQLAlchemy ORM layer
│   ├── models.py       # DB models (10 tables)
│   ├── session.py      # session_scope() context manager
│   ├── day_manager.py  # Day splitting and aggregation
│   ├── importers.py    # Session import pipeline
│   ├── types.py        # Database type extensions
│   └── migrations/     # Alembic migration infrastructure
│       └── env.py
├── parsers/            # Device parsers
│   ├── base.py         # DeviceParser abstract class
│   ├── registry.py     # parser_registry singleton
│   ├── register_all.py # register_all_parsers() — call at startup
│   ├── resmed_edf.py   # ResMed EDF+ parser
│   ├── unified.py      # UnifiedSession, WaveformData, RespiratoryEvent
│   ├── event_labels.py # Annotation label → RespiratoryEventType mapping
│   ├── compression.py  # Data compression utilities
│   ├── discovery.py    # Data source discovery
│   ├── oscar_mappings.py # OSCAR channel mappings
│   ├── resmed_file_index.py # ResMed file indexing
│   ├── types.py        # Parser type definitions
│   └── formats/
│       ├── edf.py      # Generic EDF/EDF+ reader
│       └── types.py    # Format type definitions
├── mcp/                # MCP server (third presentation layer, peer of CLI and api/)
│   ├── server.py       # make_server, SNORERuntime protocol, lifespan, tool/resource registration
│   ├── auth.py         # OAuth 2.1 GoogleProvider integration (HTTP transport only)
│   ├── errors.py       # ValidationError (mapped to ToolError at the boundary)
│   ├── profiles.py     # Clinical profile loading (shapes instructions text only)
│   ├── schemas.py      # MCP response Pydantic models (SCHEMA_MODEL_MAP for docs://)
│   ├── validation.py   # parse_date, parse_date_range, validate_* helpers
│   └── tools/
│       ├── _helpers.py         # str_or_none shared helper
│       ├── _scaffold.py        # _scope_and_run, tool_error_boundary, _check_response_size, _with_experimental_disclaimer
│       ├── _service_errors.py  # MAPPED_SERVICE_ERRORS, raise_mapped_service_error
│       ├── _capabilities.py    # build_device_capabilities, get_device_id_for_session
│       ├── _coverage.py        # map_session_coverage
│       ├── overview.py         # get_data_overview tool
│       ├── settings.py         # get_settings_timeline tool
│       ├── changes.py          # get_settings_changes tool
│       ├── summary.py          # get_nightly_summary + experimental_get_nightly_metrics tools
│       ├── night_detail.py     # get_night_detail tool (Day page: DayDetail + session stats + Apple night)
│       ├── apple_health_nights.py # get_apple_health_nights tool (Apple Health page: /health/nights list)
│       ├── apple_sleep_stages.py # get_apple_sleep_stages tool (Apple Health night page: sleep-stage samples)
│       ├── period_stats.py     # get_period_stats tool (Stats page: /stats/periods)
│       ├── records.py          # get_records tool (Stats page Records: /stats/records)
│       ├── events.py           # get_events + experimental_get_event_context tools
│       ├── breath_table.py     # experimental_get_breath_table tool
│       ├── windows.py          # experimental_find_windows tool
│       ├── epochs.py           # compare_epochs + experimental_compare_epochs tools
│       └── waveform.py         # get_waveform + render_window tools
├── services/           # Business logic layer (between CLI/API and database)
│   ├── schemas.py      # Service response schemas (Pydantic)
│   ├── analysis_facade.py   # Analysis orchestration
│   ├── backup_service.py    # Raw file backup
│   ├── channel_stats.py     # Device channel stats pooled from waveform blobs on read; mask-on spans
│   ├── database_service.py  # DB stats + device listing (system/metadata)
│   ├── day_recompute.py     # recompute_all_days: shared by `db recompute-days` and the admin job
│   ├── day_service.py       # Day aggregation
│   ├── event_service.py     # Event queries, device_event_types, reported_counts, apnea_seconds_by_session
│   ├── export_service.py    # Data export (CSV, JSON)
│   ├── leak_redline.py      # Time over the 24 L/min leak redline and OSCAR Large Leak spans, on read
│   ├── lttb.py              # LTTB downsampling algorithm
│   ├── pressure_views.py    # Pressure/EPAP/leak 99.5th and OSCAR Time at Pressure, on read
│   ├── running_ahi.py       # OSCAR running AHI per mask-on segment, from device events
│   ├── session_service.py   # Session management
│   ├── stats_service.py     # Statistics calculations
│   ├── tidal_volume.py      # tidal_volume_ml: stored Statistics.tidal_volume_* (mixed units) to mL
│   └── waveform_service.py  # Waveform data access (single entry point)
├── validation/         # Data validation
│   ├── batch.py        # BatchValidator
│   └── report.py       # ValidationReport
└── waveform/           # Waveform visualization
    ├── inspector.py    # Data loading and inspection
    └── renderer.py     # ASCII/plotext terminal rendering
mobile/                 # Flutter iOS app (see mobile/README.md)
├── lib/features/       # One folder per feature; imports only lib/shared/
├── lib/shared/         # Code shared across features
└── packages/snore_api/ # Generated Dart API client (`just mobile-api`; never hand-edit)
ui/                     # Vue 3 + TypeScript + Tailwind v4 + shadcn-vue frontend
├── src/
│   ├── api/            # API client (createApiEndpoint wrappers, 8 modules)
│   ├── components/     # Reusable UI components (10+)
│   ├── composables/    # useApiLoad and other composition functions
│   ├── utils/          # formatting.ts (shared date/time formatters)
│   ├── views/          # Page views (7 views)
│   ├── router/         # Vue Router configuration
│   └── types/          # index.ts re-exports generated.ts (OpenAPI codegen)
docs/
├── apnea_detection_reference.md  # Algorithm guide with Vancouver-style citations
├── manufacturers/resmed.md        # ResMed-specific documentation
├── mobile-roadmap.md              # Mobile app roadmap
├── roadmap.md                     # Project roadmap
└── references/                    # Research papers, clinical guidelines (9 PDFs)
    ├── README.md                  # Index with full citations
    └── PMC*.pdf                   # Open-access research papers
tests/
├── conftest.py         # Main fixtures
├── fixtures/           # Test data (recorded sessions, device data)
├── helpers/            # synthetic_data.py, validation_helpers.py
├── unit/               # Unit tests (auto-marked)
└── integration/        # Integration tests (auto-marked)
    └── test_api/       # API integration tests
```

## OSCAR Relationship

**OSCAR** (Open Source CPAP Analysis Reporter) is the upstream OSS project (Qt/C++ desktop GUI, 18+ manufacturers).

**Import paths:**
- **Direct (ResMed):** SD Card → SNORE → Database
- **Via OSCAR (all manufacturers):** SD Card → OSCAR → OSCAR Profiles dir → SNORE → Database

**What SNORE borrows from OSCAR:**
- Channel IDs in `constants.py`, mirroring OSCAR's `oscar/SleepLib/schema.cpp` (`RMS9_*`, `RMAS1X_*` and `RMVENT_*` from `loader_plugins/resmed_loader.cpp`)
- Binary format parsers for `.000/.001` session files

**OSCAR parsers:** `parsers/oscar_device.py` (main), `oscar_summary.py`, `oscar_events.py`, `qdatastream.py`

**Golden reference for ResMed STR decoding:** local OSCAR clone at `~/Development/OSCAR-code`,
file `oscar/SleepLib/loader_plugins/resmed_loader.cpp`. Comments in `resmed_edf.py` cite it as
`OSCAR :NNNN` (line numbers in that file). When changing STR decode logic, verify against the OSCAR
source first and keep the citations current.

## Tech Stack

- Python 3.13+ with UV package manager
- SQLAlchemy 2.0 ORM with SQLite (~/.snore/snore.db)
- Click CLI framework
- Pydantic for validation
- FastAPI + uvicorn (REST API)
- Vue 3 + TypeScript + Tailwind CSS v4 + shadcn-vue/reka-ui (frontend)
- uPlot (UI charts)
- Rich (terminal formatting)
- Plotext (terminal charts)
- scipy (signal processing)
- Alembic (database migrations)
- pytest with coverage

## Production Deployment

Production runs as a Docker stack on a homelab host, provisioned from the private [`wpfleger96/homelabconfigs`](https://github.com/wpfleger96/homelabconfigs) repo (Ansible playbook `ansible/playbooks/install_and_configure_snore.yml`, compose file under `ansible/playbooks/files/snore/`). Host details, env templates, and public URL live there, not here.

- **Deploys are automatic.** Merging to `main` triggers `.github/workflows/docker.yml`, which pushes `ghcr.io/wpfleger96/snore:latest`; Watchtower on the host polls every 5 minutes and swaps the container (a pre-update lifecycle hook defers the swap while an import/analysis/reset is in flight). There is no manual deploy step for app code. Env/infra changes deploy via `just config snore` from homelabconfigs.
- **Data layout:** the stack lives in `/opt/snore` on the host; `/opt/snore/data` mounts to `/data` in the container, and `HOME=/data`, so the production DB is `/data/.snore/snore.db`.
- **Running the CLI in production:** SSH to the host, then `docker exec snore /app/.venv/bin/snore <command>` — the venv is not on the container's `PATH`, so the absolute path is required (add `-it` for commands that prompt). Production is multiuser — most commands need `--user <email>` (and `--profile <name>` when the user has several).
- **Re-analysis after algorithm version bumps is manual.** Bumping any `*_ALGO_VERSION` constant (`src/snore/analysis/shared/versioning.py`) marks every stored analysis row `STALE_VERSION` on the next deploy; aggregates null stale sessions rather than serving old numbers, but nothing re-analyzes automatically. Re-run per profile with `snore analysis run --only stale --user <email> --profile <name>`, which re-runs only sessions whose latest analysis is from an older version and stores new version rows (`--from`/`--to` narrow it). The re-run uses the modes you pass (default `aasm` only), not the ones the old rows were run with: pass `-m <mode>` per mode or `--all-modes` to match earlier runs. Optionally drop the superseded rows afterward with `snore analysis delete --all --stale-versions`, then `snore db vacuum`, but only once `--only stale` reports "No sessions with outdated analysis": a session whose re-run failed still has its stale row as its only analysis, and the delete would remove it.
- **Day rows are not recomputed on deploy.** After any change to day aggregation, backfill historical Day rows with `docker exec -it snore /app/.venv/bin/snore db recompute-days`, or as an admin with Recompute Day Aggregates on the web UI's Database page (`POST /api/v1/db/recompute-days`, a background job polled with `GET` on the same path). It re-derives every Day across all users, profiles, and devices from stored session statistics and waveforms (no reparse), so it takes no `--user`/`--profile`, and it is safe to re-run if interrupted. The CLI prompts for confirmation (`--yes` skips it). Migration 018 backfills existing days as derived (old values copied into `*_computed`), and `recompute-days` alone cannot promote them to the device-reported AHI headline: the trust rule needs the per-session `statistics.usage_hours_device` (STR daily mask-on time), which is NULL on sessions imported before 018. Only a forced re-parse fills it: `docker exec -it snore /app/.venv/bin/snore import --force --all --no-backup --user <email> --profile <name> /data/.snore/raw/<profile_id>` (the profile's raw archive). The profile's owner can run the same re-parse without SSH: Re-import from server archive on the web UI's Import page with Force re-parse on (`POST /api/v1/import/rescan` with `force: true`, optionally `from_date`/`to_date` and `analyze: false`). The dates select nights (each session's `Day.date`), so a one-day range covers that night including its after-midnight sessions. An unforced import, upload or rescan skips already-imported sessions; only a forced rescan or `snore import --force` replaces them. `--force` deletes and recreates each session it finds (statistics, events, waveforms, settings, and cascaded analysis/breath rows; post-import analysis re-runs unless `--no-analyze`), keeps disabled sessions disabled (so does any import whose session replaces only disabled overlapping rows; replacing a disabled/enabled mix imports enabled and logs a warning), and re-aggregates the affected days itself, so no `recompute-days` is needed afterwards. Migration 019 corrects stored `events` and `statistics` in place and backfills `days.unclassified_apneas` (no re-parse), but run `recompute-days` once after it deploys to refresh `days.central_apneas`, `*_computed` and the headline `ahi`/`cai` on derived days.
- **OSCAR-binary sessions with `parser_version` below `1.2.0` need a forced re-import.** Below `1.1.0` they were parsed with wrong OSCAR channel IDs; below `1.2.0` they lack bilevel/ASV/iVAPS pressures, ramp time, start pressure and enable, and EPR mode settings. Re-run the same `snore import --force --all --no-backup --user <email> --profile <name> /data/.snore/raw/<profile_id>` on their raw archive, or the forced archive re-import from the web UI, since a plain import skips them.
- **ResMed sessions with `parser_version` below `1.2.1` may need a forced re-import.** On a multi-segment night, a channel first recorded in a later segment (typically SpO2/Pulse when the oximeter starts reading after a mask-off gap) was stored at the night's start instead of that segment's offset, misplacing those samples and the `has_desaturation` flags analysis derives from them. Re-run the same `snore import --force --all --no-backup --user <email> --profile <name> /data/.snore/raw/<profile_id>` on their raw archive, or the forced archive re-import from the web UI.

## Key Patterns

**Parser Plugin Architecture:**
```python
# Inherit DeviceParser, implement 4 methods, register with parser_registry
class MyParser(DeviceParser):
    def get_metadata(self) -> ParserMetadata: ...
    def detect(self, path: Path) -> ParserDetectionResult: ...
    def get_device_info(self, path: Path) -> DeviceInfo: ...
    def parse_sessions(self, path, ...) -> Iterator[UnifiedSession]: ...
parser_registry.register(MyParser)
```

**Database Context Manager:**
```python
with session_scope() as session:
    # Auto-commit on success, rollback on exception
```
In CLI commands, use the combined helper from `cli/decorators.py` instead of
calling `init_db()` + `session_scope()` manually:
```python
with db_session(db) as session:
    ...
```

**Service Layer Pattern:**
Services sit between CLI/API and database. Constructor injection with SQLAlchemy session, typed Pydantic returns:
```python
class StatsService:
    def __init__(self, db_session: Session): ...
    def get_summary(self, days: int | None) -> StatsSummary: ...
```
- Queries use the SQLAlchemy ORM (no raw/f-string SQL).
- Missing resources raise `NotFoundError` (`snore/exceptions.py`); the API maps it
  to 404 via the registered handler — routers should NOT re-check for `None`.

**Crossing schema boundaries:** the unified parser models, services schemas, and ORM
models align by field name — do NOT write field-by-field mappings:
```python
models.Statistics(session_id=sid, **stats.model_dump())  # Pydantic → ORM
SessionStatistics.model_validate(orm_row)  # ORM → Pydantic (from_attributes)
```
`tests/unit/test_schema_alignment.py` enforces the alignment; if you add a field,
add it to both sides.

**API Router Pattern:**
FastAPI routers get services via the `service_dep` factory and dates via
`DateRangeParams` (`api/deps.py`):
```python
router = APIRouter(prefix="/sessions", tags=["sessions"])
SessionServiceDep = Annotated[SessionService, Depends(service_dep(SessionService))]

@router.get("/")
def list_sessions(svc: SessionServiceDep, dates: DateRangeParams = Depends()) -> ...:
    svc.list_sessions(from_date=dates.start_datetime, ...)
```
Routes that need the session directly take `db: DbDep` (or `ImmediateDbDep` for
write-lock-first work), never a bare `Depends(get_db)`: the aliases are
`scope="function"`, so the commit runs before the response is sent.  A
request-scoped use commits after the client has its 2xx.
`test_every_route_uses_function_scoped_db_sessions` enforces this, including
dependencies passed to `include_router`.  Test overrides of `get_db` must declare
the same function scope.

**CLI display:** use the helpers in `cli/display/` (`print_table`, `print_header`,
`print_kv`, ...) instead of hand-rolled f-string alignment. Repeated Click options
get composite decorators in `cli/decorators.py` (e.g. `device_option`).

**Parser helpers:** ResMed EDF signal reading goes through
`ResmedEDFParser._read_waveform` (valid-range masking, unit conversion, stats);
basic min/max/mean via `extract_basic_stats`; unit strings come from the `UNIT_*`
constants in `constants.py`; annotation labels map via `parsers/event_labels.py`.

**ResMed STR settings decoding** (`parsers/resmed_edf.py`, verified against OSCAR — see OSCAR Relationship):
- Series detection is ProductCode-only: `_detect_series11` reads `Identification.json`
  (`ProductCode >= 39000` → Series 11; values can be JSON floats, hence `int(float(str(code)))`)
  with `Identification.tgt` key=value fallback for S9. The model-name regex `_is_eleven_series`
  has no production callers — do not reintroduce model-string series checks.
- Mode decode is two-step: S11 raw → S10 basis via `_S11_MODE_TO_S10`, then the shared `_MODE_MAP`.
  Unknown modes warn + skip the record (S11 raw 0/5; S10 raw 10 "PAC").
- S11 emits enum-valued signals one higher than S10 ("−1 family"): normalize via `_norm()`
  (subtracts 1 on S11; NaN → `None` so booleans read unknown, not False). All downstream lookup
  maps are keyed on the S10 basis — never add an S11-keyed map.
- Signal rosters are per-mode maps merged into `ALL_STR_SIGNAL_MAPS`: APAP `S.A.*`/`S.AFH.*`,
  S11 vAuto `S.VA.*` / S11 bilevel `S.S.*`, S10 bilevel pressures `S.BL.*` with timing/comfort from
  bare `S.*` signals (`S.Cycle`, `S.Trigger`, `S.TiMax`, `S.TiMin`, `S.RiseEnable`, `S.EasyBreathe`),
  ASV `S.AV.*`/`S.AA.*`, iVAPS `S.i.*`. Add new signals to the per-mode map, not the merged map.
- `STR.edf` pre-allocates ~a year of daily record slots (unused days are all-NaN rows), and the
  device periodically rolls it into `STR_Backup/STR-YYYYMMDD.edf` snapshots (~183-day cadence
  observed). `_load_str_caches` merges primary + backups longer-file-wins per start-date, probing
  EDF headers before full loads (`_preload_str_file`) and falling back to the next candidate when
  a winner is corrupt.

**Device channel statistics** (min, median, 95th, 99.5th, max of the FL, snore, `rr`, `tv` (mL on
every import source), `mv`, `ti`, `ie_ratio` and `pulse` waveforms; FL and snore have no summary
columns, and ResMed stamps one STR value per day on every session's respiratory columns):
`services/channel_stats.py` computes them on read from `Waveform.data_blob`, reducing each session
to a value histogram (`CHANNEL_RANGES`: zeros count except on pulse; pulse, `rr`, `tv`, `ti` and
`ie_ratio` keep only the valid range the ResMed parser applies to session statistics, shared through
`PULSE_VALID_RANGE` and the `*_VALID_RANGE*` constants in `constants.py`; `channel_series_histogram`
also drops the first `COMPUTED_LEAD_IN_SECONDS` of each recording run of the `COMPUTED_CHANNELS`,
the zeros before the device scores a breath, as OSCAR does). Pool every enabled session
in scope; never average per-session percentiles. They are on detail models, where session and day
detail pass all eight channels (`REPORTED_CHANNELS`) to `load_channel_histograms` (in MCP,
`get_night_detail`'s `device.channel_stats`), and `/stats/periods` and `get_period_stats` carry
only the FL and snore 95ths, so the period path passes `("fl", "snore")`; keep it that narrow.
`channels` has no default, so every caller names what it decodes. They are not on trends, so list
endpoints and `/stats/trends` stay blob-free; callers that do not show them pass
`include_channel_stats=False`.
`get_nightly_summary`'s `rr_mean_bpm`, `tv_mean_ml`, `mv_mean_lpm`, `ti_median_s` and
`ie_ratio_median` come from `BreathService.get_nightly_device_summary` (`_night_respiratory` in
`services/breath/nightly.py`): the stored Statistics value when every enabled session of the night
stores the same one (TV compared in mL), otherwise the night's pooled waveform median, computed by
`pooled_channel_statistics`, the code behind the day's `DeviceChannelStats`. A session
with no Statistics row forces the fallback. Stored values are read first, so blobs are decoded
only for the nights and channels that fall back, and a corrupt fallback blob nulls the night's
value (`channel_corrupt`). Each value has a source field (`rr_mean_source`, `tv_mean_source`,
`mv_mean_source`, `ti_median_source`, `ie_ratio_source`: `device` for the stored value, `derived`
for the waveform median). `ti_median_reason` and `ie_ratio_reason` are `sessions_disagree` (stored
values exist but disagree or a session has none, and there is no waveform), `channel_absent`,
`channel_corrupt` or `no_sessions`; rr, tv and mv have no reason fields.
The MCP nightly summary and `compare_epochs` share the loader (`decode_channel_blobs`), and they
also reduce each session to a histogram and read percentiles from the pooled histogram
(`pool_histograms` returns a `PooledHistogram`, read with `value_at_rank`, `pooled_distribution`
and `pooled_share_above`). Never pass a reducer that keeps the samples as Python lists.
Day-level pressure, EPAP and leak median and 95th (`DayAgg.POOLED_PERCENTILE` in `metrics.py`) are a
second, deliberately different pooled path: `DayManager.aggregate_day_statistics` computes them at
write time with linear `np.percentile` over the day's raw waveform samples, the same method as
session-level `finalize_statistics`, so a one-session day equals its session value; do not move
them onto nearest-rank histograms. When a contributing session has no usable stored waveform, the
day falls back to a usage-weighted mean of the session values.
`tests/integration/test_device_channel_stats.py` pins these values equal. The leak redline views
(`services/leak_redline.py`, `LEAK_REDLINE_LPM`) sit beside the channel statistics on session and
day detail only, as `leak_redline` (`LeakRedlineStats`, so MCP `get_night_detail` carries it):
`leak_above_24_pct` comes from `leak_redline_pct`, the same function as `get_nightly_summary`'s
value (`tests/integration/test_leak_redline.py` pins them equal); `large_leak_spans` follow OSCAR's
`flagLargeLeaks` and need sample times and the sample rate, so the loader uses
`decode_channel_series`, the timestamped form of `decode_channel_blobs`; a recording gap is
`recording_gaps` (`database/waveform_blobs.py`), shared with `_run_starts`. A response lists at most
`MAX_LARGE_LEAK_SPANS` spans (the longest), while `large_leak_pct` and `large_leak_span_count` cover
all of them. Callers passing `include_channel_stats=False` skip it, and list, trend and period paths
never decode leak. The nightly summary decodes
only the nights on the requested page, while compliance still covers the whole range. Each
`compare_epochs` call decodes the union of its epochs' sessions once. Both epoch tools cap an epoch
at `MAX_EPOCH_NIGHTS` (`services/breath/dtos.py`), in the service and at the MCP boundary.

The pressure, EPAP and leak 99.5th and Time at Pressure (`services/pressure_views.py`) sit beside
the leak redline views on session and day detail, also skipped with `include_channel_stats=False`.
They read each session's `SUMMARY_CHANNELS` choice (`summary_channel_choices` in
`database/day_manager.py`) over the sessions the stored median and 95th cover
(`contributing_prefixes`), with the stored values' linear `np.percentile`, so they match those
columns without new ones; `tests/integration/test_pressure_views.py` pins the 99.5th's sessions to
the stored 95th's.
`running_ahi` (`services/running_ahi.py`) reads events and mask-on segments only. Time at Pressure
and `running_ahi` both use `ahi_event_flags` (`services/event_service.py`) for event flag times.

`experimental_compare_epochs` and `experimental_get_nightly_metrics` (with `GET /days/{date}/experimental`,
which shares its code) read breaths through `stream_run_reductions` (`services/breath/breath_stream.py`):
one streamed pass in which each fetch becomes numpy columns at once, each run reduced on a worker
thread, and the stream closed on every exit. Per-epoch distributions and per-night summaries also run
on worker threads, and the RERA proxy uses `count_fl_run_reras_arrays`, which
`tests/unit/test_rera_proxy_arrays.py` pins equal to `_count_fl_run_reras`;
`tests/unit/test_nightly_breath_arrays.py` pins the nightly array reduction equal to the row-based one. Keep `Row` objects from living across an `await`: when they survive several
young-generation collections they trigger full collections, which stall the shared event loop for
over 100 ms each.

**Compliance** (`days_compliant`, `compliance_pct` on `TherapySummary` and `PeriodStatistics`)
reads Day rows only: `COMPLIANCE_THRESHOLD_HOURS` with `is_compliant_night` and `compliance_pct` in
`therapy_hours.py`, and `therapy_date_range` in `analysis/calculations.py` for the calendar days
both count (first to last day with therapy hours). The MCP nightly summary's `compliance` block
shares the threshold and percent but keeps its own denominator (every calendar night requested).

**Event matching tolerance** is single-sourced:
`EVENT_MATCH_TOLERANCE_SECONDS` in `analysis/modes/postprocess.py`. Never hardcode 5.0.

**Provenance tagging:** a response field is either tagged experimental or untagged
(`snore/provenance.py`). Untagged fields are device data or deterministic math on device data.
Experimental means SNORE's own detection/classification heuristics and invented measures or
judgements: FL classes, RERA proxy, breath segmentation features, MV slope and stability,
programmatic event detection, SNORE-vs-device agreement scores, the therapy effectiveness band, AHI
trend direction. Anything built on an experimental input is experimental, and so is any field nested
under an experimental field.

`experimental_field("...")` (or `experimental_computed_field("...")`) tags a field: it adds the
`x-provenance: experimental` JSON-schema key and the `[EXPERIMENTAL] ` description prefix. Every
other field uses a plain Pydantic `Field(description=...)`. No test forces the tag onto a new field:
one that reports a SNORE heuristic or judgement must use `experimental_field` and live on an
`experimental_*` MCP tool or an `experimental`-tagged REST operation. The schemas are the single
source of the tag: read it back with `is_experimental(<Model>, "<field>")`, from the response model
that carries the value. `EXPERIMENTAL_NOTE` is the one-line definition that MCP disclaimers and the
CLI legend read.

Source-dependent values say their source in data, not in a tag. Day-level `ahi/oai/cai/hi` (`Day`
rows, `DayListItem`/`DayDetail`, MCP `NightlyRow`) are the device-reported daily value when trusted,
otherwise SNORE's recount; the sibling `index_source` field (`IndexSource.DEVICE`/`DERIVED`) says
which, and the recount, when computable, is in `*_computed` (`DayListItem` carries only
`ahi_computed`; `DayDetail` and MCP `NightlyRow` carry all four). Aggregates over these headlines
(period, Rx, trends, records) can mix device-reported and recounted days. MCP `NightlyRow`'s
`rr_mean_bpm`, `tv_mean_ml`, `mv_mean_lpm`, `ti_median_s` and `ie_ratio_median` each have their own
`*_source` field (`rr_mean_source` etc.) the same way. A new source-dependent value adds a sibling
`IndexSource` field and names it in its description. Session `Statistics` columns with a preferred
source and a fallback have no source field; their descriptions, in `SessionStatistics`
(`services/schemas.py`, the canonical model for the Statistics columns), name both:
pressure/EPAP/leak percentiles are recomputed from the waveform when present
(`finalize_statistics()` overwrites the STR values) and `spo2_max` prefers the oximeter waveform,
each falling back to the device's summary value; `respiratory_rate_mean/max` and tidal volume /
minute ventilation mean/max prefer the device STR value and fall back to the OSCAR session summary,
and on ResMed the `*_mean` columns hold the STR median.

Absent, not zero: a device's zero count of UA, MA, RE or FL means it never scored that type unless
the device has at least one such event, across all its sessions including disabled ones. Reported
counts then go out as null (`reported_count` in `metrics.py`, `device_event_types` in
`services/event_service.py`); non-zero values are never hidden, and OA, CA and H are always reported.
Exports are the exception: they keep the raw zeros. `Event.duration_seconds` is
null when the device recorded no duration, which is always the case for ResMed hypopneas and RERAs,
and such an event keeps the annotation time instead of a shifted start.

MCP flags only experimental data: `experimental_*` tool responses carry a top-level
`"experimental": true`, default tool responses carry no provenance key, and `docs://schemas`
(`model_to_schema`) shows each experimental field's `x-provenance` key and `[EXPERIMENTAL]` prefix.
Unflagged MCP fields are device data or computed from it; `index_source` and the `*_source` fields
say which values SNORE computed rather than read from the device.
`tests/unit/test_provenance_tags.py` checks that tags are well-formed (`x-provenance` is only ever
`experimental`, and the `[EXPERIMENTAL]` prefix appears exactly on tagged fields), that a model
held by an experimental field is never also held by an untagged field
(`test_model_held_by_experimental_field_is_never_held_untagged`), the REST gating rule below, and
the pinned list of untyped REST routes (`_UNTYPED_METRIC_ROUTES`), which have no schema for that
gate to walk.

**MCP gating rule:** no experimental-tagged field may appear in any default MCP response.
Experimental data lives in `experimental_*` tools, and calling one is the opt-in. Default paths must
not read breath rows, so their device data does not depend on analysis having run (the
`analysis_run` and `has_analysis` bookkeeping flags read `analysis_results`, not breaths).
`tests/unit/test_mcp_provenance.py` enforces the field rule through `DEFAULT_TOOLS`, which maps each
default tool to its response model: a new tool must be added to that map or take the `experimental_`
prefix. `tests/integration/test_mcp_device_waveform_aggregates.py` enforces the no-breath-rows rule by
running every `DEFAULT_TOOLS` entry with SQL capture.

**REST gating rule:** no default REST operation may return an experimental-tagged field. Experimental
operations keep their URLs and carry the FastAPI `experimental` tag: at `include_router` for the
analysis and validation routers, per operation elsewhere (`GET /days/{date}/experimental`,
`GET /stats/experimental`, `/sessions/{id}/waveforms/compare`).
`GET /days/{date}` does not touch analysis tables. `tests/unit/test_provenance_tags.py` enforces the
rule by walking every untagged operation's response schemas, and `EXPERIMENTAL_OPERATIONS` there, read
from `ui/src/tests/experimentalOperations.json`, pins the tagged list, so tagging a route to escape the
check fails until that list is edited too. `ui/src/tests/experimentalBoundary.test.ts` reads the same
file: every listed operation needs a wrapper in `ui/src/api/`, and default pages may not import those
wrappers, the experimental views or the other modules on its allowlist, or call an experimental path
through the raw API client. HTML reports have no response schema: `tests/unit/test_report_service.py` checks that the models a report
fetches carry no experimental field.

CLI entry points (`cli/display`): `mark_experimental(label)` appends the `*` marker;
`mark_field(label, Model, "field")` appends it when that schema field is experimental. A label
backed by an experimental schema field must go through `mark_field`, so the schema stays the
single source of the tag; `mark_experimental` is for section or table titles with no single
backing field and for CLI-only judgements with no schema field (such as the `snore stats` leak
verdict, which cannot become a field on a default REST model like `TherapySummary` without
breaking the REST gating rule). Keys and headers are marked by passing the marked label, e.g.
`print_kv(mark_experimental("Assessment"), ...)`. The legend
line (`* experimental: ` plus `EXPERIMENTAL_NOTE`) prints automatically only for commands wrapped in
`profile_scoped_command` (`cli/decorators.py`), including when the command exits with an error
after printing markers; elsewhere markers appear with no legend. The CLI is marked, not separated:
experimental values stay on ordinary commands with the `*` marker, because running a local command
is already an explicit request. JSON and CSV exports contain no experimental column, and
`tests/unit/test_provenance_tags.py` enforces it.

The web UI does not mark individual fields. A section or card whose content is an experimental
metric gets one `<ExperimentalBanner>` (pass a short `body` on small cards; `ValidationPanelShell`
takes `experimental`/`experimental-note`); everything else stays unflagged. Day-level AHI
names its source (`index_source`) in text: device-reported or SNORE recount.

**UI:** API types are generated — run `just ui-generate-types` and `just mobile-api`
(Docker required; regenerates the Dart client in `mobile/packages/snore_api`) after changing API
schemas (`ui/src/types/generated.ts`; `types/index.ts` re-exports them). New API
wrappers use `createApiEndpoint` in `ui/src/api/client.ts`; plain view loaders use
the `useApiLoad` composable; date/time formatting comes from `ui/src/utils/formatting.ts`.

**Analysis Architecture:** Direct orchestration in `service.py`:
- BreathSegmenter → feature extraction → FlowLimitationClassifier → ComplexPatternDetector → PulseChangeDetector → EventDetector
- Event detection via modes with `DetectionModeConfig`:
  - `aasm` - AASM Scoring Manual v2.6 compliant (default, time-based baseline 120s, AASM_3PCT hypopneas with 3% SpO2 drop, RERA enabled, flow-only fallback)
  - `aasm_relaxed` - AASM with relaxed thresholds for machine matching (breath-based baseline 30 breaths, 85% validation, AASM_3PCT hypopneas, RERA enabled)
  - `resmed` - ResMed device algorithm matching (time-based baseline 120s, gap + low-flow detection, 50% apnea threshold, FLOW_ONLY hypopneas at 20% threshold, RERA enabled)
- Detected events: Obstructive Apnea (OA), Central Apnea (CA), Mixed Apnea (MA), Hypopnea (mode-dependent), RERA (flow-based without EEG)
- All apneas include `classification_confidence` (OA/CA/MA from flow-only is approximation)
- RDI calculation includes RERAs (AHI + RERAs/hour)
- All types use Pydantic models (validation, serialization)

**Unified Data Model:** All device data converts to `UnifiedSession` → `WaveformData` → `RespiratoryEvent`

## Code Style

- Type hints: `str | None` (not Optional), `list[str]` (not List), avoid `Any` types
- Imports: stdlib, third-party, then `snore.` absolute imports
- Naming: snake_case functions, PascalCase classes, UPPER_SNAKE constants
- All data types use Pydantic models (no dataclasses). One exception: display-only value tuples in
  `cli/display` (e.g. `Column`) may be `NamedTuple`.

## Testing

**Standard workflow:**
```bash
just test                # All tests (standard pytest invocation)
just check-all           # Quality checks + tests
```

**Advanced pytest options (when needed):**
```bash
# Specific test subsets
uv run pytest tests/unit/                    # Unit only
uv run pytest tests/integration/             # Integration only
uv run pytest tests/integration/test_api/    # API integration tests
uv run pytest -m recorded                    # Tests using real device data
uv run pytest tests/unit/test_file.py -v    # Single file verbose
uv run pytest tests/ --cov=snore             # With coverage
```

Markers: `unit`, `integration`, `parser`, `recorded`, `real_data`, `slow`

Key fixtures: `db_session`, `test_device`, `test_session_factory`, `recorded_session("YYYYMMDD")`

## PR Screenshots

PR screenshots are **ad hoc**: capture only what demonstrates THIS PR's UI changes — one
focused shot per change, each with a caption. Never post the regression battery
(`ui/screenshot.spec.ts` via `pnpm run test:screenshot`) to a PR; that suite is for local
regression eyeballing only.

**Capture:** the UI renders against a route-mocked API (no backend needed). Write a
throwaway Playwright spec patterned on `ui/screenshot.spec.ts` — import the fixtures
from `ui/tests/fixtures/api-fixtures`, spread-and-override them inline so every new
field/state in your diff is exercised, and use `locator.screenshot()` to crop to the
relevant section when a full page would bury the change. Gotcha:
`ui/playwright.config.ts` pins `testMatch: 'screenshot.spec.ts'`, so pair your spec
with a throwaway config (same `webServer`/`baseURL`/viewport, `testMatch` pointing at
your spec):

```bash
just web-build
cd ui && pnpm exec playwright test --config=pr-shots.config.ts
```

Delete the throwaway spec/config before committing. Dark mode: click the sidebar
toggle (`page.getByText('Dark Mode').click()`); include dark variants only where the
change is theme-sensitive. Name files with numeric prefixes to control order
(`01-devices-overview.png`).

**Post:** `scripts/post-screenshots.sh` hosts PNGs on a per-developer branch
(`agent-screenshots/<github-username>`) and comments on the PR with immutable
commit-SHA image URLs:

```bash
bash scripts/post-screenshots.sh <pr-number> <png-dir> body.md
```

`body.md` uses `{{filename}}` placeholders (without `.png`); images not referenced by
a placeholder are appended at the end. One section per change:

```markdown
## Screenshots

### Settings history
Consecutive-session diff; added keys show "(new)", removed keys "(removed)".

{{03-settings-history}}
```

**Re-posting:** the script appends a new comment — it never edits or deletes old ones.
After re-posting, delete the superseded comment so reviewers only see the current set:

```bash
gh pr view <pr> --json comments --jq '.comments[] | select(.body | test("pr-<pr>--")) | {id, url}'
gh api -X DELETE repos/<owner>/<repo>/issues/comments/<stale-comment-id>
```

## Common Gotchas

1. **OSCAR day-splitting logic:** Sessions before noon belong to previous day (e.g., 01:50 AM Dec 8 = Dec 7's sleep). Use `Day.date` for display/queries, not `session.start_time.date()`. See `DayManager.get_day_for_session()` in `src/snore/database/day_manager.py` and the `session.day.date` fallback in `src/snore/services/analysis_facade.py`
2. **Refresh after relationship changes:** `db_session.refresh(session)` after adding statistics
3. **Integration test isolation:** Use `reset_database_state()` autouse fixture pattern
4. **WAL cleanup:** Temp databases need `-wal` and `-shm` file cleanup
5. **Profile management removed:** Profiles are now optional (device-centric model). Days link directly to devices via `device_id`, not `profile_id`
6. **Type safety:** Use proper types (`list[BreathMetrics]` not `list[Any]`) - mypy strict mode enabled
7. **Pydantic validation:** Use `model_construct()` to bypass validation when testing invalid data
8. **Local development vs installed tool** - **CRITICAL**: Always use `uv run snore` when developing locally:
   - **Local dev (from repo)**: `uv run snore <command>` → runs YOUR local code changes directly
   - **Installed tool (any directory)**: `snore <command>` → runs installed version from `~/.local/share/uv/tools/`
   - Running `snore` without `uv run` will NOT reflect your local changes
   - **NEVER use editable install** (`uv pip install -e .`) - risks conflicts with installed version, unnecessary complexity
9. **RERA confidence capped at 0.7:** Flow-based RERA detection without EEG cannot exceed 0.7 confidence (true RERAs require EEG arousal). Detection uses ≥2 flow-limited breaths + recovery breath ≥50% amplitude increase.
10. **Apnea classification confidence:** OA vs CA vs MA classification from flow-only data is approximation (true classification needs thoracic/abdominal effort bands). All apneas include `classification_confidence` field (0-1) based on effort score distinctiveness.
11. **SpO2 stays on its own timeline:** oximetry is ~1 Hz and flow ~25 Hz, so SpO2 is never indexed with flow samples. `AnalysisService.prepare_inputs()` keeps only valid readings (`SPO2_VALID_RANGE`, which drops ResMed's -1 "no oximeter" value) in `AnalysisInputs.spo2_timestamps`/`spo2_values`, or None with fewer than two; `detect_events(spo2_data=(timestamps, values))` slices each hypopnea's readings by time with `np.searchsorted`.
12. **Documentation citations:** Use Vancouver-style numbered citations [1], [2] in `docs/apnea_detection_reference.md`. Add PDF to `docs/references/` and update both inline citation and References section. See existing format: author list, journal, year, volume, pages, DOI, PMCID, local path, URL.
13. **Parser parity verification:** import real data into a scratch DB via the global `--db` option (`uv run snore import --all --no-backup --db <path> "<folder>"`), dump `RxTracker().get_changes()` rows, and diff against a known-good baseline before/after parser changes. Put large scratch DBs on real disk — `/tmp` is a 16G tmpfs.
14. **Never add unlayered global CSS resets in `App.vue`** (e.g. a bare `* { margin: 0 }`): unlayered styles outrank every Tailwind v4 layered utility and silently break component styling. The same rule cuts the other way: a Tailwind utility (`max-md:*`, `md:*`, `w-*`, `h-*`) can NEVER override a property that a Vue scoped `<style>` block or `layout.css` already sets — scoped styles compile to unlayered CSS and always win. Mobile overrides of scoped-set properties must live in a `@media (max-width: 767.98px)` block inside the same scoped style. shadcn `data-[...]:` variant utilities also out-specify plain utilities.
15. **Fresh worktree setup:** run `uv sync` and `just web-install` once per new worktree — the managed pre-commit hook (`.hooks/pre-commit` → `just pre-commit`) auto-fixes and re-stages lint/format issues including the web legs, and `just check-all` runs the check-mode web variants.
16. **Two-phase import / background worker location:** `POST /import` accepts uploads and returns a `job_id` immediately; the actual import runs in a background thread driven by the persistent worker in `api/import_worker.py` (not inside the router). The worker emits a non-terminal `phase_complete` SSE event after the import commits, then enqueues a downstream `AnalysisJob`, then terminates the import job. Every terminal payload carries `import_committed=True` and the full import result if the import phase committed to the DB — this durability guarantee applies to success, analysis-failure, and cancellation payloads alike. The worker is passed to `start_import_worker()` during app lifespan startup (`app.py`); tests import it from `snore.api.import_worker`.
17. **Mobile responsiveness conventions:** single breakpoint — mobile is `< 768px` (`@media (max-width: 767.98px)` in CSS, matching Tailwind's `max-md`; the JS side is the `useIsMobile()` singleton in `ui/src/composables/useIsMobile.ts`). Use CSS for styling differences; use `useIsMobile` + `v-if`/`v-else` only when the rendered structure or props must differ (e.g. table ↔ card list). Wide tables get a mobile card branch built from the shared unlayered classes in `layout.css` (`.card-list`, `.data-card`, `.data-card-header`, `.data-card-row`, `.data-card-label`, `.data-card-value`, `.data-card-actions`) — do not invent per-view header/action classes; extract a per-view card child component (see `SessionCard.vue`, `UserCard.vue`) when the branch grows interactive state. Touch targets use `var(--tap-target)` (44px) from `layout.css`, never a hardcoded size. In unit tests, jsdom's `matchMedia` mock (`ui/src/tests/matchMedia.ts`) defaults to desktop; flip a test to the mobile branch with `setMediaMatches(true)`.
18. **FL confidence gate and the RERA fallback:** FL classifications carry a confidence gate. Fallback flatness-triage guesses sit at exactly `FL_DEFAULT_CONFIDENCE` and are excluded from `experimental_get_nightly_metrics`' `fl_class_ge4_pct` and from `experimental_compare_epochs`' `flow_class_distribution` (they land in `flow_class_distribution_fallback` instead), but the RERA proxy's FL-run scan deliberately includes them — removing them zeroes the proxy (probed 2026-08-23). FL/RERA metrics are experimental relative-trend instruments, not validated absolute measurements; read `docs/fl-rera-validation.md` before touching these paths.
19. **`Waveform` columns after `data_blob`:** SQLite stores columns in order, so selecting `sample_count` (or any column added by migration, since `ADD COLUMN` appends) walks the blob's whole overflow chain even when the blob isn't returned. Keep metadata queries to columns stored before it. Bare `length(data_blob)` is safe; wrapping it in `cast` or `coalesce` loads the blob.
20. **Reset and delete-data run as a background job:** `POST /db/reset` and `POST /auth/me/delete-data` return 202 with a `job_id`, and `api/reset_jobs.py` does the delete and VACUUM (a job that deleted nothing skips the VACUUM), because `secure_delete` stays on deliberately (never add `PRAGMA secure_delete=OFF`), so a production reset takes minutes and outlasts Cloudflare's 120 s limit. Only one job runs at a time; both routes share the slot and return 409 while a job is queued or running. Clients poll `GET /db/reset-jobs/status` with the `X-Reset-Job-Token` header. That route is unauthenticated on purpose, because a factory reset deletes the caller's session mid-job, and the `job_id` is a bearer token that reads the one-time admin invite URL: never log it, and never put it in a URL. Job failures expose only fixed messages through `error_message`, never exception text. After the commit nothing may fail the job, so a factory reset always delivers its invite. State is in memory for `JOB_TTL_SECONDS` after the job ends, and a restart loses it. Reset/delete-data, the admin day recompute (`api/recompute_jobs.py`) and `POST /db/vacuum` never run at the same time, in any direction: each registers with the maintenance registry in `api/jobs/core.py` (`register_maintenance_job`) and admits under `admit_maintenance`, which refuses while any other registered activity is active, and all of them return 409 with the one `MAINTENANCE_CONFLICT_DETAIL`. A new maintenance operation must register and admit the same way.
21. **`trigger_cycle` holds codes, not magnitudes:** it is never downsampled with LTTB. `CATEGORICAL_WAVEFORM_CHANNELS` (`services/breath/dtos.py`) lists such channels; with `max_points`, `compute_waveform_window` keeps each run start, both edges of each recording gap (a step wider than 1.5 sample periods, i.e. mask-off time in a multi-segment night) and the final sample, and may return more than `max_points`. The REST path (`WaveformService.get_waveform_data`) does not apply this yet and still runs LTTB on it.
22. **`shadcn-vue` is installed only for its stylesheet:** `ui/src/assets/tailwind.css` imports `shadcn-vue/tailwind.css` for its `data-*` custom variants (e.g. `data-open:`, `data-closed:`, `data-disabled:`, `data-vertical:`); `ui/src/components/ui/` is owned source. Its CLI dependencies have advisories (`zod`, `@modelcontextprotocol/sdk` → `@hono/node-server`, `deepmerge`, `vue-metamorph` → `stylus` → `decode-uri-component`), so `ui/pnpm-workspace.yaml` strips them with `"shadcn-vue>…": "-"` overrides, plus `zod-to-json-schema`, whose `zod` peer reinstalls `zod`; the `glob`/`minimatch` range overrides force patched majors onto build and dev tooling (`eslint`, `js-beautify`, `ts-morph`). After editing overrides, run `pnpm install && pnpm audit` in `ui/`; regenerate from scratch (`rm -rf node_modules pnpm-lock.yaml && pnpm install`) only if the audit still reports a stripped package, as that bumps every in-range dependency. Renovate auto-merges `shadcn-vue` bumps, so a new vulnerable CLI dependency appears as a Dependabot alert on `ui/pnpm-lock.yaml`; fix it with another `"shadcn-vue>pkg": "-"` line. The stripping breaks the CLI under `ui/`, even via `pnpm dlx`, which applies workspace overrides (`Cannot find package 'zod'`); add components from the repo root with `pnpm --config.dlx-cache-max-age=0 dlx shadcn-vue@<version> add <component> --cwd ui`, at the version in `ui/pnpm-lock.yaml` (currently 2.9.0); the cache flag skips a broken install from an earlier dlx run in `ui/`.

## MCP Development

### Adding or modifying an MCP tool

Each tool lives in `src/snore/mcp/tools/<name>.py` and follows a two-part structure:

1. A module-level async function that accepts an `AsyncSession` and returns a Pydantic model — this is what tests call directly.
2. A `register(mcp: FastMCP) -> None` function at the bottom of the module that defines the `@mcp.tool()` closure and wires it to the common scaffold.

The common scaffold for the 16 standard-pattern tools (all 18 except the waveform pair) lives in `_scope_and_run` (`tools/_scaffold.py`, re-exported from `server.py`): open scope → `await impl(db, profile_id=..., **kwargs)` → `model_dump(mode="json")` → add `"experimental": true` for `experimental_*` tools → `_check_response_size`. Tools with non-standard return paths (`get_waveform`, `render_window`) handle the scope themselves inside their `register` closures.

A tool closure's docstring may contain only an `Args:` section: FastMCP sends the leading prose as the tool description and `Args:` as parameter descriptions, and silently drops every other section (`Returns:`, `Raises:`, any `Title:` block). Put refusal codes and limits in the leading prose, and per-field reason codes in the response field descriptions in `mcp/schemas.py` via `_reason()`. Every description character is paid in every MCP session, so state each fact once. Pin new codes and limits in `PINNED_TOKENS` in `tests/unit/test_mcp_tool_descriptions.py`, which also fails on any section header other than `Args:`. The same file caps the total `list_tools` size; raise that cap only deliberately, after cutting what you can.

Experimental metrics never go on a default tool, behind a parameter or otherwise. Each gets a separate tool with the `experimental_` prefix and `_with_experimental_disclaimer` (`tools/_scaffold.py`) applied below `@mcp.tool()`, registered in the same module as its default sibling (`summary.py`, `events.py`, `epochs.py`). `breath_table.py` and `windows.py` have no default sibling: they set the tool name with `@mcp.tool(name=...)` and keep the impl names `get_breath_table` and `find_windows`. See the MCP gating rule under Provenance tagging.

There is deliberately no per-event-type tool: device-channel context (e.g. delivered PS at the event) belongs in `get_events`' per-event context block, MV slope and stability before an event belong in `experimental_get_event_context` rows, and experimental night-level metrics (e.g. `periodic_breathing_pct`) belong in `experimental_get_nightly_metrics` rows.

### Service error mapping seam

`tools/_service_errors.py` maps `BreathService` exceptions to `ValidationError` (which the server's `tool_error_boundary` converts to `ToolError`):

- `DeviceNotOwnedError` → "device_id=X is not available in this session"
- `DeviceAmbiguityError` → "Multiple devices have sessions on DATE: ... Devices: device_id=X (serial=Y), ..."
- `MultiSessionAmbiguityError` → "Multiple sessions on DATE for device_id=X: ..."
- `NoSessionsInRangeError` → "No therapy data found for date/range ..."
- `OperationalError("no such table")` → "A required table is missing from this database ..."
- Any other `OperationalError` → "A database error occurred. ..."

Any tool that calls `BreathService` should use `except MAPPED_SERVICE_ERRORS as exc: raise_mapped_service_error(exc)`. Do not write per-tool except branches for these exceptions.

### `tool_error_boundary` contract

`tool_error_boundary` in `tools/_scaffold.py` (re-exported from `server.py`) wraps every registered tool closure. It converts:
- `ToolError` → passes through unchanged
- `PydanticValidationError` → `ToolError` with cleaned field-path messages
- `ValidationError` or `ValueError` → `ToolError(str(exc))`
- HTTP errors (upstream `response.status_code`) → `ToolError("HTTP N from upstream service")`
- All other exceptions → logged + `ToolError("An unexpected error occurred.")`

Internal detail never reaches the client. Never raise `ToolError` with raw exception text that might include profile IDs, file paths, or SQL fragments.

### Running MCP tests

```bash
# Unit tests (in-memory, fast — run while iterating)
uv run pytest tests/unit/test_mcp_server.py tests/unit/test_mcp_tools_roundtrip.py tests/unit/test_mcp_validation.py

# Per-tool unit tests
uv run pytest tests/unit/test_mcp_breath_table.py tests/unit/test_mcp_compare_epochs.py tests/unit/test_mcp_find_windows.py

# Integration tests (real SQLite in-memory DB)
uv run pytest tests/integration/ -k mcp
```

Integration test seed helpers (`_make_profile`, `_make_device`, `_make_day_session`, `_make_analysis_result`) live in `tests/integration/conftest.py` as plain functions — import them from there, do not copy them into new test files.

## Key Files by Task

| Task | Files |
|------|-------|
| Add MCP tool | `src/snore/mcp/tools/<name>.py` (impl + register); `src/snore/mcp/schemas.py` (response schema); `DEFAULT_TOOLS` in `tests/unit/test_mcp_provenance.py` (default tools; experimental tools take the `experimental_` prefix instead); `tests/unit/test_mcp_<name>.py` + `tests/integration/test_mcp_<name>.py` |
| Add CLI command | `src/snore/cli/groups/` (subcommand group) or `cli/commands/` (standalone); helpers in `cli/decorators.py`, `cli/display/` |
| Add device parser | `src/snore/parsers/base.py`, `src/snore/parsers/register_all.py`, create new parser file |
| Modify ResMed STR settings decoding | `src/snore/parsers/resmed_edf.py` (per-mode signal maps, `_parse_str_settings`), `tests/unit/test_resmed_str_converter.py`, `tests/unit/test_resmed_str_backup.py` |
| Prescription (rx) history | `src/snore/analysis/rx_tracker.py`, `src/snore/cli/groups/rx.py`, UI labels in `ui/src/utils/deviceSettings.ts` |
| Add analysis algorithm | `src/snore/analysis/shared/` (breath/feature algorithms) or `modes/` (event detection) |
| Add detection mode | `src/snore/analysis/modes/config.py` (add `DetectionModeConfig`), update `detector.py` |
| Modify event detection | `src/snore/analysis/modes/detector.py` (detection core); `baseline.py`/`postprocess.py`/`classification.py` (supporting algorithms) |
| Add event type | `src/snore/analysis/shared/types.py` (event models), update `detector.py`, add to `EventTimeline` |
| Tune detection thresholds | `src/snore/analysis/modes/config.py` (DetectionModeConfig fields), validate with `validate_against_machine_events()` |
| Modify data models | `src/snore/parsers/unified.py` (data), `database/models.py` (ORM), use Pydantic; keep `test_schema_alignment.py` passing |
| Add waveform visualization | `src/snore/waveform/renderer.py` (ASCII/plotext), `inspector.py` (data loading) |
| Add API endpoint | `src/snore/api/routers/`, `api/schemas.py`, `api/deps.py`; `ui/src/tests/experimentalOperations.json` if it carries the `experimental` tag; then `just ui-generate-types` and `just mobile-api` (needs Docker) |
| Add/modify service | `src/snore/services/`, `services/schemas.py` |
| Frontend development | `ui/src/views/`, `ui/src/components/`, `ui/src/api/`, `ui/src/composables/`, `ui/src/utils/` |
| Add shadcn-vue UI component | `ui/src/components/ui/`; from the repo root, `pnpm --config.dlx-cache-max-age=0 dlx shadcn-vue@<version> add <component> --cwd ui` (see gotcha "`shadcn-vue` is installed only for its stylesheet") |
| Regenerate API types | `just ui-generate-types` (`scripts/export_openapi.py` → `ui/src/types/generated.ts`) and `just mobile-api` (→ `mobile/packages/snore_api`, needs Docker) |
| Export functionality | `src/snore/services/export_service.py`, `services/backup_service.py` |
| Data validation | `src/snore/validation/batch.py`, `validation/report.py` |
| Add test fixture | `tests/conftest.py`, `tests/helpers/` |
| Modify channel IDs | `src/snore/constants.py` (must align with OSCAR's `schema.cpp`; `RMS9_*`, `RMAS1X_*` and `RMVENT_*` with `resmed_loader.cpp`) |
| Update algorithm documentation | `docs/apnea_detection_reference.md` (add inline citations [#]) |
| Add research reference | `docs/references/` (add PDF + update README.md index) |
