// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'serializers.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

Serializers _$serializers = (Serializers().toBuilder()
      ..add(ActiveProfileRequest.serializer)
      ..add(AggregateMetrics.serializer)
      ..add(AnalysisDeletePreview.serializer)
      ..add(AnalysisDeleteRequest.serializer)
      ..add(AnalysisEvent.serializer)
      ..add(AnalysisJobEnqueued.serializer)
      ..add(AnalysisJobStatus.serializer)
      ..add(AnalysisJobStatusStateEnum.serializer)
      ..add(AnalysisJobsListResponse.serializer)
      ..add(AnalysisListItem.serializer)
      ..add(AnalysisResult.serializer)
      ..add(AnalysisRunRequest.serializer)
      ..add(AnalysisRunRequestModesEnum.serializer)
      ..add(AnalysisSessionDetail.serializer)
      ..add(ApneaEvent.serializer)
      ..add(ApneaEventType.serializer)
      ..add(AppleCrossAggregate.serializer)
      ..add(AppleCrossNightRecord.serializer)
      ..add(AppleCrossValidationReport.serializer)
      ..add(AppleCrossValidationRequest.serializer)
      ..add(AuthStatusResponse.serializer)
      ..add(BatchAnalysisRequest.serializer)
      ..add(BatchAnalysisRequestModesEnum.serializer)
      ..add(BatchAnalysisRequestOnlyEnum.serializer)
      ..add(BreathTrendsAggregateMetrics.serializer)
      ..add(BreathTrendsSessionValidation.serializer)
      ..add(BreathTrendsValidationReport.serializer)
      ..add(BreathTrendsValidationRequest.serializer)
      ..add(BulkDeletePreviewRequest.serializer)
      ..add(ChannelAggregateMetrics.serializer)
      ..add(ChannelComparison.serializer)
      ..add(ConnectTicketResponse.serializer)
      ..add(CreateDeviceTokenRequest.serializer)
      ..add(CreateDeviceTokenResponse.serializer)
      ..add(CreateInviteRequest.serializer)
      ..add(CreateInviteRequestRoleEnum.serializer)
      ..add(CreateProfileRequest.serializer)
      ..add(DataRange.serializer)
      ..add(DatabaseStatsPublic.serializer)
      ..add(DateListResponse.serializer)
      ..add(DayDetail.serializer)
      ..add(DayExperimentalMetrics.serializer)
      ..add(DayListItem.serializer)
      ..add(DaySearchRequest.serializer)
      ..add(DaySearchRequestConditionsInner.serializer)
      ..add(DeleteDataResult.serializer)
      ..add(DeletePreview.serializer)
      ..add(DeviceChannelStats.serializer)
      ..add(DeviceDetail.serializer)
      ..add(DeviceInfo.serializer)
      ..add(DeviceTokenInfo.serializer)
      ..add(DeviceUsageSummary.serializer)
      ..add(DisplayNameRequest.serializer)
      ..add(EventComparisonDetail.serializer)
      ..add(EventComparisonDetailSource_Enum.serializer)
      ..add(EventComparisonResult.serializer)
      ..add(EventItem.serializer)
      ..add(EventLane.serializer)
      ..add(EventLaneKindEnum.serializer)
      ..add(EventTypeCount.serializer)
      ..add(ExchangeRequest.serializer)
      ..add(ExchangeResponse.serializer)
      ..add(ExperimentalStats.serializer)
      ..add(ExperimentalStatsAhiTrendDirectionEnum.serializer)
      ..add(ExperimentalStatsEffectivenessEnum.serializer)
      ..add(FlAggregateMetrics.serializer)
      ..add(FlSessionValidation.serializer)
      ..add(FlValidationReport.serializer)
      ..add(FlValidationRequest.serializer)
      ..add(FlowPattern.serializer)
      ..add(FlowSeverity.serializer)
      ..add(GoogleBindingItem.serializer)
      ..add(GoogleInviteInitRequest.serializer)
      ..add(HTTPValidationError.serializer)
      ..add(HealthImportResultSummary.serializer)
      ..add(HealthKitBatchResult.serializer)
      ..add(HealthKitQuantitySample.serializer)
      ..add(HealthKitQuantitySampleRecordTypeEnum.serializer)
      ..add(HealthKitSleepSample.serializer)
      ..add(HealthKitSleepSampleRecordTypeEnum.serializer)
      ..add(HealthKitSleepSampleValueTextEnum.serializer)
      ..add(HealthNightDetailRead.serializer)
      ..add(HealthNightSummaryRead.serializer)
      ..add(HealthSampleRead.serializer)
      ..add(HealthSamplesBatch.serializer)
      ..add(HealthSamplesBatchSamplesInner.serializer)
      ..add(HypopneaEvent.serializer)
      ..add(ImportResultSummary.serializer)
      ..add(ImportSource.serializer)
      ..add(ImportSourceResultSummary.serializer)
      ..add(IndexSource.serializer)
      ..add(InviteCreatedResponse.serializer)
      ..add(InviteInfoResponse.serializer)
      ..add(InviteItem.serializer)
      ..add(InviteLookupRequest.serializer)
      ..add(InviteRedeemRequest.serializer)
      ..add(JobResponse.serializer)
      ..add(JournalWeight.serializer)
      ..add(JournalWeightSource_Enum.serializer)
      ..add(LaneCompleteness.serializer)
      ..add(LaneMarker.serializer)
      ..add(LaneMarkerKindEnum.serializer)
      ..add(LaneMarkerSource_Enum.serializer)
      ..add(LargeLeakSpan.serializer)
      ..add(LeakRedlineStats.serializer)
      ..add(LinkedAnalysisSummary.serializer)
      ..add(LoginRequest.serializer)
      ..add(LoginResponse.serializer)
      ..add(MaskEpochResponse.serializer)
      ..add(MaskLogCreateRequest.serializer)
      ..add(MaskLogCreateRequestStyleEnum.serializer)
      ..add(MaskLogEntryResponse.serializer)
      ..add(MaskLogUpdateRequest.serializer)
      ..add(MaskLogUpdateRequestStyleEnum.serializer)
      ..add(MaskOnSpan.serializer)
      ..add(McpStatus.serializer)
      ..add(MeResponse.serializer)
      ..add(MessageResponse.serializer)
      ..add(ModeResult.serializer)
      ..add(NightBookmarkCreateRequest.serializer)
      ..add(NightBookmarkRead.serializer)
      ..add(NightBookmarkUpdateRequest.serializer)
      ..add(NightChannel.serializer)
      ..add(NightChannelThinningEnum.serializer)
      ..add(NightJournalRead.serializer)
      ..add(NightJournalUpdateRequest.serializer)
      ..add(NightOverlap.serializer)
      ..add(NightSearchResult.serializer)
      ..add(NightSegment.serializer)
      ..add(NightSession.serializer)
      ..add(NightSpan.serializer)
      ..add(NightTimeline.serializer)
      ..add(NumberCondition.serializer)
      ..add(NumberConditionFieldEnum.serializer)
      ..add(NumberConditionOpEnum.serializer)
      ..add(PaginatedResponseAnalysisListItem.serializer)
      ..add(PaginatedResponseDayListItem.serializer)
      ..add(PaginatedResponseHealthNightSummaryRead.serializer)
      ..add(PaginatedResponseNightSearchResult.serializer)
      ..add(PaginatedResponseSessionListItem.serializer)
      ..add(PairCorrelation.serializer)
      ..add(PasswordChangeRequest.serializer)
      ..add(PatchUserRequest.serializer)
      ..add(PatchUserRequestRoleEnum.serializer)
      ..add(PeriodStatistics.serializer)
      ..add(PipelineJobStatus.serializer)
      ..add(PipelineJobsListResponse.serializer)
      ..add(PrecheckFileEntry.serializer)
      ..add(PrecheckRequest.serializer)
      ..add(PrecheckResponse.serializer)
      ..add(ProfileHeight.serializer)
      ..add(ProfileHeightSource_Enum.serializer)
      ..add(ProfileInfo.serializer)
      ..add(ProfileResponse.serializer)
      ..add(RERAEvent.serializer)
      ..add(RecomputeDaysJobStatus.serializer)
      ..add(RecomputeDaysJobStatusStateEnum.serializer)
      ..add(RecomputeDaysResult.serializer)
      ..add(RecordExtremes.serializer)
      ..add(RecordsResponse.serializer)
      ..add(RecoveryCodesResponse.serializer)
      ..add(RenameProfileRequest.serializer)
      ..add(ReraAggregateMetrics.serializer)
      ..add(ReraSessionValidation.serializer)
      ..add(ReraValidationReport.serializer)
      ..add(ReraValidationRequest.serializer)
      ..add(RescanRequest.serializer)
      ..add(ResetAllBindingsResponse.serializer)
      ..add(ResetJobEnqueued.serializer)
      ..add(ResetJobEnqueuedStateEnum.serializer)
      ..add(ResetJobStatus.serializer)
      ..add(ResetJobStatusKindEnum.serializer)
      ..add(ResetJobStatusStateEnum.serializer)
      ..add(ResetRequest.serializer)
      ..add(ResetResult.serializer)
      ..add(RunningAhiSegment.serializer)
      ..add(RxAllResponse.serializer)
      ..add(RxChangesResponse.serializer)
      ..add(RxComparisonResponse.serializer)
      ..add(RxPeriodResponse.serializer)
      ..add(RxSettingChange.serializer)
      ..add(SessionDeleteRequest.serializer)
      ..add(SessionDetail.serializer)
      ..add(SessionEnabledRequest.serializer)
      ..add(SessionFlowAnalysis.serializer)
      ..add(SessionListItem.serializer)
      ..add(SessionSetting.serializer)
      ..add(SessionStatistics.serializer)
      ..add(SessionValidation.serializer)
      ..add(SettingChangeEntry.serializer)
      ..add(SettingsChange.serializer)
      ..add(SyncProfileRequest.serializer)
      ..add(TextCondition.serializer)
      ..add(TextConditionFieldEnum.serializer)
      ..add(TextConditionOpEnum.serializer)
      ..add(TherapySummary.serializer)
      ..add(TimeAtPressure.serializer)
      ..add(TotpChallengeRequest.serializer)
      ..add(TotpConfirmRequest.serializer)
      ..add(TotpDisableRequest.serializer)
      ..add(TotpLoginResponse.serializer)
      ..add(TotpRegenerateRequest.serializer)
      ..add(TotpResetRequest.serializer)
      ..add(TotpSetupResponse.serializer)
      ..add(TotpStatusResponse.serializer)
      ..add(TrendsResponse.serializer)
      ..add(UserInfo.serializer)
      ..add(UserItem.serializer)
      ..add(UserPreferences.serializer)
      ..add(UserPreferencesDateFormatEnum.serializer)
      ..add(UserPreferencesHeightUnitEnum.serializer)
      ..add(UserPreferencesLandingPageEnum.serializer)
      ..add(UserPreferencesUpdate.serializer)
      ..add(UserPreferencesUpdateDateFormatEnum.serializer)
      ..add(UserPreferencesUpdateHeightUnitEnum.serializer)
      ..add(UserPreferencesUpdateLandingPageEnum.serializer)
      ..add(UserPreferencesUpdateWeightUnitEnum.serializer)
      ..add(UserPreferencesWeightUnitEnum.serializer)
      ..add(VacuumResult.serializer)
      ..add(ValidationError.serializer)
      ..add(ValidationErrorLocInner.serializer)
      ..add(ValidationReport.serializer)
      ..add(ValidationRequest.serializer)
      ..add(ValidationRequestModeEnum.serializer)
      ..add(ValidationRunDetail.serializer)
      ..add(ValidationRunRequest.serializer)
      ..add(ValidationRunRequestValidatorTypeEnum.serializer)
      ..add(ValidationRunStatus.serializer)
      ..add(ValidationRunsListResponse.serializer)
      ..add(WaveformDataResponse.serializer)
      ..add(WaveformDataResponseThinningEnum.serializer)
      ..add(WaveformInfo.serializer)
      ..add(WeighInRequest.serializer)
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(AnalysisJobStatus)]),
          () => ListBuilder<AnalysisJobStatus>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(AnalysisListItem)]),
          () => ListBuilder<AnalysisListItem>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(AnalysisRunRequestModesEnum)]),
          () => ListBuilder<AnalysisRunRequestModesEnum>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(AnalysisSessionDetail)]),
          () => ListBuilder<AnalysisSessionDetail>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(ApneaEvent)]),
          () => ListBuilder<ApneaEvent>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(HypopneaEvent)]),
          () => ListBuilder<HypopneaEvent>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RERAEvent)]),
          () => ListBuilder<RERAEvent>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(AppleCrossNightRecord)]),
          () => ListBuilder<AppleCrossNightRecord>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(BatchAnalysisRequestModesEnum)]),
          () => ListBuilder<BatchAnalysisRequestModesEnum>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(BreathTrendsSessionValidation)]),
          () => ListBuilder<BreathTrendsSessionValidation>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [
            const FullType(
                BuiltList, const [const FullType.nullable(JsonObject)])
          ]),
          () => ListBuilder<BuiltList<JsonObject?>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(Date)]),
          () => ListBuilder<Date>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(Date)]),
          () => ListBuilder<Date>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(DayListItem)]),
          () => ListBuilder<DayListItem>())
      ..addBuilderFactory(
          const FullType(BuiltList,
              const [const FullType(DaySearchRequestConditionsInner)]),
          () => ListBuilder<DaySearchRequestConditionsInner>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(EventComparisonDetail)]),
          () => ListBuilder<EventComparisonDetail>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(EventComparisonDetail)]),
          () => ListBuilder<EventComparisonDetail>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(EventComparisonDetail)]),
          () => ListBuilder<EventComparisonDetail>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(EventComparisonDetail)]),
          () => ListBuilder<EventComparisonDetail>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(EventTypeCount)]),
          () => ListBuilder<EventTypeCount>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(FlSessionValidation)]),
          () => ListBuilder<FlSessionValidation>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(HealthNightSummaryRead)]),
          () => ListBuilder<HealthNightSummaryRead>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(ImportSourceResultSummary)]),
          () => ListBuilder<ImportSourceResultSummary>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(LaneMarker)]),
          () => ListBuilder<LaneMarker>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(LargeLeakSpan)]),
          () => ListBuilder<LargeLeakSpan>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(MaskOnSpan)]),
          () => ListBuilder<MaskOnSpan>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RunningAhiSegment)]),
          () => ListBuilder<RunningAhiSegment>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightBookmarkRead)]),
          () => ListBuilder<NightBookmarkRead>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightSearchResult)]),
          () => ListBuilder<NightSearchResult>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightSegment)]),
          () => ListBuilder<NightSegment>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(PipelineJobStatus)]),
          () => ListBuilder<PipelineJobStatus>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(PrecheckFileEntry)]),
          () => ListBuilder<PrecheckFileEntry>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(ProfileInfo)]),
          () => ListBuilder<ProfileInfo>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(ReraSessionValidation)]),
          () => ListBuilder<ReraSessionValidation>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RxPeriodResponse)]),
          () => ListBuilder<RxPeriodResponse>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RxPeriodResponse)]),
          () => ListBuilder<RxPeriodResponse>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RxSettingChange)]),
          () => ListBuilder<RxSettingChange>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SessionListItem)]),
          () => ListBuilder<SessionListItem>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SessionListItem)]),
          () => ListBuilder<SessionListItem>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SessionValidation)]),
          () => ListBuilder<SessionValidation>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SettingChangeEntry)]),
          () => ListBuilder<SettingChangeEntry>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(EventLane)]),
          () => ListBuilder<EventLane>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightSpan)]),
          () => ListBuilder<NightSpan>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightOverlap)]),
          () => ListBuilder<NightOverlap>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(NightSession)]),
          () => ListBuilder<NightSession>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList,
              const [const FullType(HealthSamplesBatchSamplesInner)]),
          () => ListBuilder<HealthSamplesBatchSamplesInner>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(MaskOnSpan)]),
          () => ListBuilder<MaskOnSpan>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(RunningAhiSegment)]),
          () => ListBuilder<RunningAhiSegment>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SessionSetting)]),
          () => ListBuilder<SessionSetting>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(String)]),
          () => ListBuilder<String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(ValidationError)]),
          () => ListBuilder<ValidationError>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(ValidationErrorLocInner)]),
          () => ListBuilder<ValidationErrorLocInner>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType(ValidationRunStatus)]),
          () => ListBuilder<ValidationRunStatus>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(int)]),
          () => ListBuilder<int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType.nullable(num)]),
          () => ListBuilder<num?>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(BuiltMap, const [
            const FullType(String),
            const FullType(BuiltList, const [const FullType(int)])
          ]),
          () => MapBuilder<String, BuiltList<int>>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(num)]),
          () => ListBuilder<num>())
      ..addBuilderFactory(
          const FullType(
              BuiltList, const [const FullType.nullable(JsonObject)]),
          () => ListBuilder<JsonObject?>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(AnalysisEvent)]),
          () => ListBuilder<AnalysisEvent>())
      ..addBuilderFactory(
          const FullType(BuiltMap,
              const [const FullType(String), const FullType(ModeResult)]),
          () => MapBuilder<String, ModeResult>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(JsonObject)]),
          () => ListBuilder<JsonObject>())
      ..addBuilderFactory(
          const FullType(BuiltMap, const [
            const FullType(String),
            const FullType(ChannelComparison)
          ]),
          () => MapBuilder<String, ChannelComparison>())
      ..addBuilderFactory(
          const FullType(
              BuiltMap, const [const FullType(String), const FullType(String)]),
          () => MapBuilder<String, String>())
      ..addBuilderFactory(
          const FullType(
              BuiltMap, const [const FullType(String), const FullType(String)]),
          () => MapBuilder<String, String>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(SettingsChange)]),
          () => ListBuilder<SettingsChange>())
      ..addBuilderFactory(
          const FullType(
              BuiltMap, const [const FullType(String), const FullType(int)]),
          () => MapBuilder<String, int>())
      ..addBuilderFactory(
          const FullType(
              BuiltMap, const [const FullType(String), const FullType(int)]),
          () => MapBuilder<String, int>())
      ..addBuilderFactory(
          const FullType(BuiltList, const [const FullType(FlowPattern)]),
          () => ListBuilder<FlowPattern>()))
    .build();

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
