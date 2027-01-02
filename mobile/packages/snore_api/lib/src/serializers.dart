//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_import

import 'package:one_of_serializer/any_of_serializer.dart';
import 'package:one_of_serializer/one_of_serializer.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/serializer.dart';
import 'package:built_value/standard_json_plugin.dart';
import 'package:built_value/iso_8601_date_time_serializer.dart';
import 'package:snore_api/src/date_serializer.dart';
import 'package:snore_api/src/model/date.dart';

import 'package:snore_api/src/model/active_profile_request.dart';
import 'package:snore_api/src/model/aggregate_metrics.dart';
import 'package:snore_api/src/model/analysis_delete_preview.dart';
import 'package:snore_api/src/model/analysis_delete_request.dart';
import 'package:snore_api/src/model/analysis_event.dart';
import 'package:snore_api/src/model/analysis_job_enqueued.dart';
import 'package:snore_api/src/model/analysis_job_status.dart';
import 'package:snore_api/src/model/analysis_jobs_list_response.dart';
import 'package:snore_api/src/model/analysis_list_item.dart';
import 'package:snore_api/src/model/analysis_result.dart';
import 'package:snore_api/src/model/analysis_run_request.dart';
import 'package:snore_api/src/model/analysis_session_detail.dart';
import 'package:snore_api/src/model/apnea_event.dart';
import 'package:snore_api/src/model/apnea_event_type.dart';
import 'package:snore_api/src/model/apple_cross_aggregate.dart';
import 'package:snore_api/src/model/apple_cross_night_record.dart';
import 'package:snore_api/src/model/apple_cross_validation_report.dart';
import 'package:snore_api/src/model/apple_cross_validation_request.dart';
import 'package:snore_api/src/model/auth_status_response.dart';
import 'package:snore_api/src/model/batch_analysis_request.dart';
import 'package:snore_api/src/model/breath_trends_aggregate_metrics.dart';
import 'package:snore_api/src/model/breath_trends_session_validation.dart';
import 'package:snore_api/src/model/breath_trends_validation_report.dart';
import 'package:snore_api/src/model/breath_trends_validation_request.dart';
import 'package:snore_api/src/model/bulk_delete_preview_request.dart';
import 'package:snore_api/src/model/channel_aggregate_metrics.dart';
import 'package:snore_api/src/model/channel_comparison.dart';
import 'package:snore_api/src/model/connect_ticket_response.dart';
import 'package:snore_api/src/model/create_device_token_request.dart';
import 'package:snore_api/src/model/create_device_token_response.dart';
import 'package:snore_api/src/model/create_invite_request.dart';
import 'package:snore_api/src/model/create_profile_request.dart';
import 'package:snore_api/src/model/data_range.dart';
import 'package:snore_api/src/model/database_stats_public.dart';
import 'package:snore_api/src/model/date_list_response.dart';
import 'package:snore_api/src/model/day_detail.dart';
import 'package:snore_api/src/model/day_experimental_metrics.dart';
import 'package:snore_api/src/model/day_list_item.dart';
import 'package:snore_api/src/model/day_search_request.dart';
import 'package:snore_api/src/model/day_search_request_conditions_inner.dart';
import 'package:snore_api/src/model/delete_data_result.dart';
import 'package:snore_api/src/model/delete_preview.dart';
import 'package:snore_api/src/model/device_channel_stats.dart';
import 'package:snore_api/src/model/device_detail.dart';
import 'package:snore_api/src/model/device_info.dart';
import 'package:snore_api/src/model/device_token_info.dart';
import 'package:snore_api/src/model/device_usage_summary.dart';
import 'package:snore_api/src/model/display_name_request.dart';
import 'package:snore_api/src/model/event_comparison_detail.dart';
import 'package:snore_api/src/model/event_comparison_result.dart';
import 'package:snore_api/src/model/event_item.dart';
import 'package:snore_api/src/model/event_lane.dart';
import 'package:snore_api/src/model/event_type_count.dart';
import 'package:snore_api/src/model/exchange_request.dart';
import 'package:snore_api/src/model/exchange_response.dart';
import 'package:snore_api/src/model/experimental_stats.dart';
import 'package:snore_api/src/model/fl_aggregate_metrics.dart';
import 'package:snore_api/src/model/fl_session_validation.dart';
import 'package:snore_api/src/model/fl_validation_report.dart';
import 'package:snore_api/src/model/fl_validation_request.dart';
import 'package:snore_api/src/model/flow_pattern.dart';
import 'package:snore_api/src/model/flow_severity.dart';
import 'package:snore_api/src/model/google_binding_item.dart';
import 'package:snore_api/src/model/google_invite_init_request.dart';
import 'package:snore_api/src/model/http_validation_error.dart';
import 'package:snore_api/src/model/health_import_result_summary.dart';
import 'package:snore_api/src/model/health_kit_batch_result.dart';
import 'package:snore_api/src/model/health_kit_quantity_sample.dart';
import 'package:snore_api/src/model/health_kit_sleep_sample.dart';
import 'package:snore_api/src/model/health_night_detail_read.dart';
import 'package:snore_api/src/model/health_night_summary_read.dart';
import 'package:snore_api/src/model/health_sample_read.dart';
import 'package:snore_api/src/model/health_samples_batch.dart';
import 'package:snore_api/src/model/health_samples_batch_samples_inner.dart';
import 'package:snore_api/src/model/hypopnea_event.dart';
import 'package:snore_api/src/model/import_result_summary.dart';
import 'package:snore_api/src/model/import_source.dart';
import 'package:snore_api/src/model/import_source_result_summary.dart';
import 'package:snore_api/src/model/index_source.dart';
import 'package:snore_api/src/model/invite_created_response.dart';
import 'package:snore_api/src/model/invite_info_response.dart';
import 'package:snore_api/src/model/invite_item.dart';
import 'package:snore_api/src/model/invite_lookup_request.dart';
import 'package:snore_api/src/model/invite_redeem_request.dart';
import 'package:snore_api/src/model/job_response.dart';
import 'package:snore_api/src/model/journal_weight.dart';
import 'package:snore_api/src/model/lane_completeness.dart';
import 'package:snore_api/src/model/lane_marker.dart';
import 'package:snore_api/src/model/large_leak_span.dart';
import 'package:snore_api/src/model/leak_redline_stats.dart';
import 'package:snore_api/src/model/linked_analysis_summary.dart';
import 'package:snore_api/src/model/login_request.dart';
import 'package:snore_api/src/model/login_response.dart';
import 'package:snore_api/src/model/mask_epoch_response.dart';
import 'package:snore_api/src/model/mask_log_create_request.dart';
import 'package:snore_api/src/model/mask_log_entry_response.dart';
import 'package:snore_api/src/model/mask_log_update_request.dart';
import 'package:snore_api/src/model/mask_on_span.dart';
import 'package:snore_api/src/model/mcp_status.dart';
import 'package:snore_api/src/model/me_response.dart';
import 'package:snore_api/src/model/message_response.dart';
import 'package:snore_api/src/model/mode_result.dart';
import 'package:snore_api/src/model/night_bookmark_create_request.dart';
import 'package:snore_api/src/model/night_bookmark_read.dart';
import 'package:snore_api/src/model/night_bookmark_update_request.dart';
import 'package:snore_api/src/model/night_channel.dart';
import 'package:snore_api/src/model/night_journal_read.dart';
import 'package:snore_api/src/model/night_journal_update_request.dart';
import 'package:snore_api/src/model/night_overlap.dart';
import 'package:snore_api/src/model/night_search_result.dart';
import 'package:snore_api/src/model/night_segment.dart';
import 'package:snore_api/src/model/night_session.dart';
import 'package:snore_api/src/model/night_span.dart';
import 'package:snore_api/src/model/night_timeline.dart';
import 'package:snore_api/src/model/number_condition.dart';
import 'package:snore_api/src/model/paginated_response_analysis_list_item.dart';
import 'package:snore_api/src/model/paginated_response_day_list_item.dart';
import 'package:snore_api/src/model/paginated_response_health_night_summary_read.dart';
import 'package:snore_api/src/model/paginated_response_night_search_result.dart';
import 'package:snore_api/src/model/paginated_response_session_list_item.dart';
import 'package:snore_api/src/model/pair_correlation.dart';
import 'package:snore_api/src/model/password_change_request.dart';
import 'package:snore_api/src/model/patch_user_request.dart';
import 'package:snore_api/src/model/period_statistics.dart';
import 'package:snore_api/src/model/pipeline_job_status.dart';
import 'package:snore_api/src/model/pipeline_jobs_list_response.dart';
import 'package:snore_api/src/model/precheck_file_entry.dart';
import 'package:snore_api/src/model/precheck_request.dart';
import 'package:snore_api/src/model/precheck_response.dart';
import 'package:snore_api/src/model/profile_height.dart';
import 'package:snore_api/src/model/profile_info.dart';
import 'package:snore_api/src/model/profile_response.dart';
import 'package:snore_api/src/model/rera_event.dart';
import 'package:snore_api/src/model/recompute_days_job_status.dart';
import 'package:snore_api/src/model/recompute_days_result.dart';
import 'package:snore_api/src/model/record_extremes.dart';
import 'package:snore_api/src/model/records_response.dart';
import 'package:snore_api/src/model/recovery_codes_response.dart';
import 'package:snore_api/src/model/rename_profile_request.dart';
import 'package:snore_api/src/model/rera_aggregate_metrics.dart';
import 'package:snore_api/src/model/rera_session_validation.dart';
import 'package:snore_api/src/model/rera_validation_report.dart';
import 'package:snore_api/src/model/rera_validation_request.dart';
import 'package:snore_api/src/model/rescan_request.dart';
import 'package:snore_api/src/model/reset_all_bindings_response.dart';
import 'package:snore_api/src/model/reset_job_enqueued.dart';
import 'package:snore_api/src/model/reset_job_status.dart';
import 'package:snore_api/src/model/reset_request.dart';
import 'package:snore_api/src/model/reset_result.dart';
import 'package:snore_api/src/model/running_ahi_segment.dart';
import 'package:snore_api/src/model/rx_all_response.dart';
import 'package:snore_api/src/model/rx_changes_response.dart';
import 'package:snore_api/src/model/rx_comparison_response.dart';
import 'package:snore_api/src/model/rx_period_response.dart';
import 'package:snore_api/src/model/rx_setting_change.dart';
import 'package:snore_api/src/model/session_delete_request.dart';
import 'package:snore_api/src/model/session_detail.dart';
import 'package:snore_api/src/model/session_enabled_request.dart';
import 'package:snore_api/src/model/session_flow_analysis.dart';
import 'package:snore_api/src/model/session_list_item.dart';
import 'package:snore_api/src/model/session_setting.dart';
import 'package:snore_api/src/model/session_statistics.dart';
import 'package:snore_api/src/model/session_validation.dart';
import 'package:snore_api/src/model/setting_change_entry.dart';
import 'package:snore_api/src/model/settings_change.dart';
import 'package:snore_api/src/model/sync_profile_request.dart';
import 'package:snore_api/src/model/text_condition.dart';
import 'package:snore_api/src/model/therapy_summary.dart';
import 'package:snore_api/src/model/time_at_pressure.dart';
import 'package:snore_api/src/model/totp_challenge_request.dart';
import 'package:snore_api/src/model/totp_confirm_request.dart';
import 'package:snore_api/src/model/totp_disable_request.dart';
import 'package:snore_api/src/model/totp_login_response.dart';
import 'package:snore_api/src/model/totp_regenerate_request.dart';
import 'package:snore_api/src/model/totp_reset_request.dart';
import 'package:snore_api/src/model/totp_setup_response.dart';
import 'package:snore_api/src/model/totp_status_response.dart';
import 'package:snore_api/src/model/trends_response.dart';
import 'package:snore_api/src/model/user_info.dart';
import 'package:snore_api/src/model/user_item.dart';
import 'package:snore_api/src/model/user_preferences.dart';
import 'package:snore_api/src/model/user_preferences_update.dart';
import 'package:snore_api/src/model/vacuum_result.dart';
import 'package:snore_api/src/model/validation_error.dart';
import 'package:snore_api/src/model/validation_error_loc_inner.dart';
import 'package:snore_api/src/model/validation_report.dart';
import 'package:snore_api/src/model/validation_request.dart';
import 'package:snore_api/src/model/validation_run_detail.dart';
import 'package:snore_api/src/model/validation_run_request.dart';
import 'package:snore_api/src/model/validation_run_status.dart';
import 'package:snore_api/src/model/validation_runs_list_response.dart';
import 'package:snore_api/src/model/waveform_data_response.dart';
import 'package:snore_api/src/model/waveform_info.dart';
import 'package:snore_api/src/model/weigh_in_request.dart';

part 'serializers.g.dart';

@SerializersFor([
  ActiveProfileRequest,
  AggregateMetrics,
  AnalysisDeletePreview,
  AnalysisDeleteRequest,
  AnalysisEvent,
  AnalysisJobEnqueued,
  AnalysisJobStatus,
  AnalysisJobsListResponse,
  AnalysisListItem,
  AnalysisResult,
  AnalysisRunRequest,
  AnalysisSessionDetail,
  ApneaEvent,
  ApneaEventType,
  AppleCrossAggregate,
  AppleCrossNightRecord,
  AppleCrossValidationReport,
  AppleCrossValidationRequest,
  AuthStatusResponse,
  BatchAnalysisRequest,
  BreathTrendsAggregateMetrics,
  BreathTrendsSessionValidation,
  BreathTrendsValidationReport,
  BreathTrendsValidationRequest,
  BulkDeletePreviewRequest,
  ChannelAggregateMetrics,
  ChannelComparison,
  ConnectTicketResponse,
  CreateDeviceTokenRequest,
  CreateDeviceTokenResponse,
  CreateInviteRequest,
  CreateProfileRequest,
  DataRange,
  DatabaseStatsPublic,
  DateListResponse,
  DayDetail,
  DayExperimentalMetrics,
  DayListItem,
  DaySearchRequest,
  DaySearchRequestConditionsInner,
  DeleteDataResult,
  DeletePreview,
  DeviceChannelStats,
  DeviceDetail,
  DeviceInfo,
  DeviceTokenInfo,
  DeviceUsageSummary,
  DisplayNameRequest,
  EventComparisonDetail,
  EventComparisonResult,
  EventItem,
  EventLane,
  EventTypeCount,
  ExchangeRequest,
  ExchangeResponse,
  ExperimentalStats,
  FlAggregateMetrics,
  FlSessionValidation,
  FlValidationReport,
  FlValidationRequest,
  FlowPattern,
  FlowSeverity,
  GoogleBindingItem,
  GoogleInviteInitRequest,
  HTTPValidationError,
  HealthImportResultSummary,
  HealthKitBatchResult,
  HealthKitQuantitySample,
  HealthKitSleepSample,
  HealthNightDetailRead,
  HealthNightSummaryRead,
  HealthSampleRead,
  HealthSamplesBatch,
  HealthSamplesBatchSamplesInner,
  HypopneaEvent,
  ImportResultSummary,
  ImportSource,
  ImportSourceResultSummary,
  IndexSource,
  InviteCreatedResponse,
  InviteInfoResponse,
  InviteItem,
  InviteLookupRequest,
  InviteRedeemRequest,
  JobResponse,
  JournalWeight,
  LaneCompleteness,
  LaneMarker,
  LargeLeakSpan,
  LeakRedlineStats,
  LinkedAnalysisSummary,
  LoginRequest,
  LoginResponse,
  MaskEpochResponse,
  MaskLogCreateRequest,
  MaskLogEntryResponse,
  MaskLogUpdateRequest,
  MaskOnSpan,
  McpStatus,
  MeResponse,
  MessageResponse,
  ModeResult,
  NightBookmarkCreateRequest,
  NightBookmarkRead,
  NightBookmarkUpdateRequest,
  NightChannel,
  NightJournalRead,
  NightJournalUpdateRequest,
  NightOverlap,
  NightSearchResult,
  NightSegment,
  NightSession,
  NightSpan,
  NightTimeline,
  NumberCondition,
  PaginatedResponseAnalysisListItem,
  PaginatedResponseDayListItem,
  PaginatedResponseHealthNightSummaryRead,
  PaginatedResponseNightSearchResult,
  PaginatedResponseSessionListItem,
  PairCorrelation,
  PasswordChangeRequest,
  PatchUserRequest,
  PeriodStatistics,
  PipelineJobStatus,
  PipelineJobsListResponse,
  PrecheckFileEntry,
  PrecheckRequest,
  PrecheckResponse,
  ProfileHeight,
  ProfileInfo,
  ProfileResponse,
  RERAEvent,
  RecomputeDaysJobStatus,
  RecomputeDaysResult,
  RecordExtremes,
  RecordsResponse,
  RecoveryCodesResponse,
  RenameProfileRequest,
  ReraAggregateMetrics,
  ReraSessionValidation,
  ReraValidationReport,
  ReraValidationRequest,
  RescanRequest,
  ResetAllBindingsResponse,
  ResetJobEnqueued,
  ResetJobStatus,
  ResetRequest,
  ResetResult,
  RunningAhiSegment,
  RxAllResponse,
  RxChangesResponse,
  RxComparisonResponse,
  RxPeriodResponse,
  RxSettingChange,
  SessionDeleteRequest,
  SessionDetail,
  SessionEnabledRequest,
  SessionFlowAnalysis,
  SessionListItem,
  SessionSetting,
  SessionStatistics,
  SessionValidation,
  SettingChangeEntry,
  SettingsChange,
  SyncProfileRequest,
  TextCondition,
  TherapySummary,
  TimeAtPressure,
  TotpChallengeRequest,
  TotpConfirmRequest,
  TotpDisableRequest,
  TotpLoginResponse,
  TotpRegenerateRequest,
  TotpResetRequest,
  TotpSetupResponse,
  TotpStatusResponse,
  TrendsResponse,
  UserInfo,
  UserItem,
  UserPreferences,
  UserPreferencesUpdate,
  VacuumResult,
  ValidationError,
  ValidationErrorLocInner,
  ValidationReport,
  ValidationRequest,
  ValidationRunDetail,
  ValidationRunRequest,
  ValidationRunStatus,
  ValidationRunsListResponse,
  WaveformDataResponse,
  WaveformInfo,
  WeighInRequest,
])
Serializers serializers = (_$serializers.toBuilder()
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(ProfileResponse)]),
        () => ListBuilder<ProfileResponse>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(GoogleBindingItem)]),
        () => ListBuilder<GoogleBindingItem>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(MaskEpochResponse)]),
        () => ListBuilder<MaskEpochResponse>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(DeviceTokenInfo)]),
        () => ListBuilder<DeviceTokenInfo>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(DeviceInfo)]),
        () => ListBuilder<DeviceInfo>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(InviteItem)]),
        () => ListBuilder<InviteItem>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(UserItem)]),
        () => ListBuilder<UserItem>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(MaskLogEntryResponse)]),
        () => ListBuilder<MaskLogEntryResponse>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(EventItem)]),
        () => ListBuilder<EventItem>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(HealthSampleRead)]),
        () => ListBuilder<HealthSampleRead>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(WaveformInfo)]),
        () => ListBuilder<WaveformInfo>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(PeriodStatistics)]),
        () => ListBuilder<PeriodStatistics>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(int)]),
        () => ListBuilder<int>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltMap, [FullType(String), FullType(int)]),
        () => MapBuilder<String, int>(),
      )
      ..addBuilderFactory(
        const FullType(BuiltList, [FullType(RxPeriodResponse)]),
        () => ListBuilder<RxPeriodResponse>(),
      )
      ..add(const OneOfSerializer())
      ..add(const AnyOfSerializer())
      ..add(const DateSerializer())
      ..add(Iso8601DateTimeSerializer()))
    .build();

Serializers standardSerializers =
    (serializers.toBuilder()..addPlugin(StandardJsonPlugin())).build();
