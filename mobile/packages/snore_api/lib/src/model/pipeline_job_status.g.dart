// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'pipeline_job_status.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PipelineJobStatus extends PipelineJobStatus {
  @override
  final String? analysisJobId;
  @override
  final bool? analysisQueued;
  @override
  final DateTime createdAt;
  @override
  final String? errorMessage;
  @override
  final int fileCount;
  @override
  final DateTime? finishedAt;
  @override
  final HealthImportResultSummary? healthImportResult;
  @override
  final ImportResultSummary? importResult;
  @override
  final String jobId;
  @override
  final String jobType;
  @override
  final LinkedAnalysisSummary? linkedAnalysis;
  @override
  final String? progressMessage;
  @override
  final int? sessionsImported;
  @override
  final String stage;
  @override
  final DateTime? startedAt;
  @override
  final String state;

  factory _$PipelineJobStatus(
          [void Function(PipelineJobStatusBuilder)? updates]) =>
      (PipelineJobStatusBuilder()..update(updates))._build();

  _$PipelineJobStatus._(
      {this.analysisJobId,
      this.analysisQueued,
      required this.createdAt,
      this.errorMessage,
      required this.fileCount,
      this.finishedAt,
      this.healthImportResult,
      this.importResult,
      required this.jobId,
      required this.jobType,
      this.linkedAnalysis,
      this.progressMessage,
      this.sessionsImported,
      required this.stage,
      this.startedAt,
      required this.state})
      : super._();
  @override
  PipelineJobStatus rebuild(void Function(PipelineJobStatusBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PipelineJobStatusBuilder toBuilder() =>
      PipelineJobStatusBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PipelineJobStatus &&
        analysisJobId == other.analysisJobId &&
        analysisQueued == other.analysisQueued &&
        createdAt == other.createdAt &&
        errorMessage == other.errorMessage &&
        fileCount == other.fileCount &&
        finishedAt == other.finishedAt &&
        healthImportResult == other.healthImportResult &&
        importResult == other.importResult &&
        jobId == other.jobId &&
        jobType == other.jobType &&
        linkedAnalysis == other.linkedAnalysis &&
        progressMessage == other.progressMessage &&
        sessionsImported == other.sessionsImported &&
        stage == other.stage &&
        startedAt == other.startedAt &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, analysisJobId.hashCode);
    _$hash = $jc(_$hash, analysisQueued.hashCode);
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, fileCount.hashCode);
    _$hash = $jc(_$hash, finishedAt.hashCode);
    _$hash = $jc(_$hash, healthImportResult.hashCode);
    _$hash = $jc(_$hash, importResult.hashCode);
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, jobType.hashCode);
    _$hash = $jc(_$hash, linkedAnalysis.hashCode);
    _$hash = $jc(_$hash, progressMessage.hashCode);
    _$hash = $jc(_$hash, sessionsImported.hashCode);
    _$hash = $jc(_$hash, stage.hashCode);
    _$hash = $jc(_$hash, startedAt.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PipelineJobStatus')
          ..add('analysisJobId', analysisJobId)
          ..add('analysisQueued', analysisQueued)
          ..add('createdAt', createdAt)
          ..add('errorMessage', errorMessage)
          ..add('fileCount', fileCount)
          ..add('finishedAt', finishedAt)
          ..add('healthImportResult', healthImportResult)
          ..add('importResult', importResult)
          ..add('jobId', jobId)
          ..add('jobType', jobType)
          ..add('linkedAnalysis', linkedAnalysis)
          ..add('progressMessage', progressMessage)
          ..add('sessionsImported', sessionsImported)
          ..add('stage', stage)
          ..add('startedAt', startedAt)
          ..add('state', state))
        .toString();
  }
}

class PipelineJobStatusBuilder
    implements Builder<PipelineJobStatus, PipelineJobStatusBuilder> {
  _$PipelineJobStatus? _$v;

  String? _analysisJobId;
  String? get analysisJobId => _$this._analysisJobId;
  set analysisJobId(String? analysisJobId) =>
      _$this._analysisJobId = analysisJobId;

  bool? _analysisQueued;
  bool? get analysisQueued => _$this._analysisQueued;
  set analysisQueued(bool? analysisQueued) =>
      _$this._analysisQueued = analysisQueued;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  int? _fileCount;
  int? get fileCount => _$this._fileCount;
  set fileCount(int? fileCount) => _$this._fileCount = fileCount;

  DateTime? _finishedAt;
  DateTime? get finishedAt => _$this._finishedAt;
  set finishedAt(DateTime? finishedAt) => _$this._finishedAt = finishedAt;

  HealthImportResultSummaryBuilder? _healthImportResult;
  HealthImportResultSummaryBuilder get healthImportResult =>
      _$this._healthImportResult ??= HealthImportResultSummaryBuilder();
  set healthImportResult(
          HealthImportResultSummaryBuilder? healthImportResult) =>
      _$this._healthImportResult = healthImportResult;

  ImportResultSummaryBuilder? _importResult;
  ImportResultSummaryBuilder get importResult =>
      _$this._importResult ??= ImportResultSummaryBuilder();
  set importResult(ImportResultSummaryBuilder? importResult) =>
      _$this._importResult = importResult;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  String? _jobType;
  String? get jobType => _$this._jobType;
  set jobType(String? jobType) => _$this._jobType = jobType;

  LinkedAnalysisSummaryBuilder? _linkedAnalysis;
  LinkedAnalysisSummaryBuilder get linkedAnalysis =>
      _$this._linkedAnalysis ??= LinkedAnalysisSummaryBuilder();
  set linkedAnalysis(LinkedAnalysisSummaryBuilder? linkedAnalysis) =>
      _$this._linkedAnalysis = linkedAnalysis;

  String? _progressMessage;
  String? get progressMessage => _$this._progressMessage;
  set progressMessage(String? progressMessage) =>
      _$this._progressMessage = progressMessage;

  int? _sessionsImported;
  int? get sessionsImported => _$this._sessionsImported;
  set sessionsImported(int? sessionsImported) =>
      _$this._sessionsImported = sessionsImported;

  String? _stage;
  String? get stage => _$this._stage;
  set stage(String? stage) => _$this._stage = stage;

  DateTime? _startedAt;
  DateTime? get startedAt => _$this._startedAt;
  set startedAt(DateTime? startedAt) => _$this._startedAt = startedAt;

  String? _state;
  String? get state => _$this._state;
  set state(String? state) => _$this._state = state;

  PipelineJobStatusBuilder() {
    PipelineJobStatus._defaults(this);
  }

  PipelineJobStatusBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _analysisJobId = $v.analysisJobId;
      _analysisQueued = $v.analysisQueued;
      _createdAt = $v.createdAt;
      _errorMessage = $v.errorMessage;
      _fileCount = $v.fileCount;
      _finishedAt = $v.finishedAt;
      _healthImportResult = $v.healthImportResult?.toBuilder();
      _importResult = $v.importResult?.toBuilder();
      _jobId = $v.jobId;
      _jobType = $v.jobType;
      _linkedAnalysis = $v.linkedAnalysis?.toBuilder();
      _progressMessage = $v.progressMessage;
      _sessionsImported = $v.sessionsImported;
      _stage = $v.stage;
      _startedAt = $v.startedAt;
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PipelineJobStatus other) {
    _$v = other as _$PipelineJobStatus;
  }

  @override
  void update(void Function(PipelineJobStatusBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PipelineJobStatus build() => _build();

  _$PipelineJobStatus _build() {
    _$PipelineJobStatus _$result;
    try {
      _$result = _$v ??
          _$PipelineJobStatus._(
            analysisJobId: analysisJobId,
            analysisQueued: analysisQueued,
            createdAt: BuiltValueNullFieldError.checkNotNull(
                createdAt, r'PipelineJobStatus', 'createdAt'),
            errorMessage: errorMessage,
            fileCount: BuiltValueNullFieldError.checkNotNull(
                fileCount, r'PipelineJobStatus', 'fileCount'),
            finishedAt: finishedAt,
            healthImportResult: _healthImportResult?.build(),
            importResult: _importResult?.build(),
            jobId: BuiltValueNullFieldError.checkNotNull(
                jobId, r'PipelineJobStatus', 'jobId'),
            jobType: BuiltValueNullFieldError.checkNotNull(
                jobType, r'PipelineJobStatus', 'jobType'),
            linkedAnalysis: _linkedAnalysis?.build(),
            progressMessage: progressMessage,
            sessionsImported: sessionsImported,
            stage: BuiltValueNullFieldError.checkNotNull(
                stage, r'PipelineJobStatus', 'stage'),
            startedAt: startedAt,
            state: BuiltValueNullFieldError.checkNotNull(
                state, r'PipelineJobStatus', 'state'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'healthImportResult';
        _healthImportResult?.build();
        _$failedField = 'importResult';
        _importResult?.build();

        _$failedField = 'linkedAnalysis';
        _linkedAnalysis?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PipelineJobStatus', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
