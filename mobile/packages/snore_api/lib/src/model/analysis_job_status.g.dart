// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_job_status.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const AnalysisJobStatusStateEnum _$analysisJobStatusStateEnum_queued =
    const AnalysisJobStatusStateEnum._('queued');
const AnalysisJobStatusStateEnum _$analysisJobStatusStateEnum_running =
    const AnalysisJobStatusStateEnum._('running');
const AnalysisJobStatusStateEnum _$analysisJobStatusStateEnum_succeeded =
    const AnalysisJobStatusStateEnum._('succeeded');
const AnalysisJobStatusStateEnum _$analysisJobStatusStateEnum_failed =
    const AnalysisJobStatusStateEnum._('failed');
const AnalysisJobStatusStateEnum _$analysisJobStatusStateEnum_cancelled =
    const AnalysisJobStatusStateEnum._('cancelled');

AnalysisJobStatusStateEnum _$analysisJobStatusStateEnumValueOf(String name) {
  switch (name) {
    case 'queued':
      return _$analysisJobStatusStateEnum_queued;
    case 'running':
      return _$analysisJobStatusStateEnum_running;
    case 'succeeded':
      return _$analysisJobStatusStateEnum_succeeded;
    case 'failed':
      return _$analysisJobStatusStateEnum_failed;
    case 'cancelled':
      return _$analysisJobStatusStateEnum_cancelled;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<AnalysisJobStatusStateEnum> _$analysisJobStatusStateEnumValues =
    BuiltSet<AnalysisJobStatusStateEnum>(const <AnalysisJobStatusStateEnum>[
  _$analysisJobStatusStateEnum_queued,
  _$analysisJobStatusStateEnum_running,
  _$analysisJobStatusStateEnum_succeeded,
  _$analysisJobStatusStateEnum_failed,
  _$analysisJobStatusStateEnum_cancelled,
]);

Serializer<AnalysisJobStatusStateEnum> _$analysisJobStatusStateEnumSerializer =
    _$AnalysisJobStatusStateEnumSerializer();

class _$AnalysisJobStatusStateEnumSerializer
    implements PrimitiveSerializer<AnalysisJobStatusStateEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'queued': 'queued',
    'running': 'running',
    'succeeded': 'succeeded',
    'failed': 'failed',
    'cancelled': 'cancelled',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'queued': 'queued',
    'running': 'running',
    'succeeded': 'succeeded',
    'failed': 'failed',
    'cancelled': 'cancelled',
  };

  @override
  final Iterable<Type> types = const <Type>[AnalysisJobStatusStateEnum];
  @override
  final String wireName = 'AnalysisJobStatusStateEnum';

  @override
  Object serialize(Serializers serializers, AnalysisJobStatusStateEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  AnalysisJobStatusStateEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      AnalysisJobStatusStateEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$AnalysisJobStatus extends AnalysisJobStatus {
  @override
  final DateTime createdAt;
  @override
  final String? errorMessage;
  @override
  final DateTime? finishedAt;
  @override
  final String jobId;
  @override
  final int? ownerUserId;
  @override
  final int progressCompleted;
  @override
  final int progressTotal;
  @override
  final int sessionCount;
  @override
  final String source_;
  @override
  final DateTime? startedAt;
  @override
  final AnalysisJobStatusStateEnum state;

  factory _$AnalysisJobStatus(
          [void Function(AnalysisJobStatusBuilder)? updates]) =>
      (AnalysisJobStatusBuilder()..update(updates))._build();

  _$AnalysisJobStatus._(
      {required this.createdAt,
      this.errorMessage,
      this.finishedAt,
      required this.jobId,
      this.ownerUserId,
      required this.progressCompleted,
      required this.progressTotal,
      required this.sessionCount,
      required this.source_,
      this.startedAt,
      required this.state})
      : super._();
  @override
  AnalysisJobStatus rebuild(void Function(AnalysisJobStatusBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisJobStatusBuilder toBuilder() =>
      AnalysisJobStatusBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisJobStatus &&
        createdAt == other.createdAt &&
        errorMessage == other.errorMessage &&
        finishedAt == other.finishedAt &&
        jobId == other.jobId &&
        ownerUserId == other.ownerUserId &&
        progressCompleted == other.progressCompleted &&
        progressTotal == other.progressTotal &&
        sessionCount == other.sessionCount &&
        source_ == other.source_ &&
        startedAt == other.startedAt &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, finishedAt.hashCode);
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, ownerUserId.hashCode);
    _$hash = $jc(_$hash, progressCompleted.hashCode);
    _$hash = $jc(_$hash, progressTotal.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jc(_$hash, startedAt.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisJobStatus')
          ..add('createdAt', createdAt)
          ..add('errorMessage', errorMessage)
          ..add('finishedAt', finishedAt)
          ..add('jobId', jobId)
          ..add('ownerUserId', ownerUserId)
          ..add('progressCompleted', progressCompleted)
          ..add('progressTotal', progressTotal)
          ..add('sessionCount', sessionCount)
          ..add('source_', source_)
          ..add('startedAt', startedAt)
          ..add('state', state))
        .toString();
  }
}

class AnalysisJobStatusBuilder
    implements Builder<AnalysisJobStatus, AnalysisJobStatusBuilder> {
  _$AnalysisJobStatus? _$v;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  DateTime? _finishedAt;
  DateTime? get finishedAt => _$this._finishedAt;
  set finishedAt(DateTime? finishedAt) => _$this._finishedAt = finishedAt;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  int? _ownerUserId;
  int? get ownerUserId => _$this._ownerUserId;
  set ownerUserId(int? ownerUserId) => _$this._ownerUserId = ownerUserId;

  int? _progressCompleted;
  int? get progressCompleted => _$this._progressCompleted;
  set progressCompleted(int? progressCompleted) =>
      _$this._progressCompleted = progressCompleted;

  int? _progressTotal;
  int? get progressTotal => _$this._progressTotal;
  set progressTotal(int? progressTotal) =>
      _$this._progressTotal = progressTotal;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  String? _source_;
  String? get source_ => _$this._source_;
  set source_(String? source_) => _$this._source_ = source_;

  DateTime? _startedAt;
  DateTime? get startedAt => _$this._startedAt;
  set startedAt(DateTime? startedAt) => _$this._startedAt = startedAt;

  AnalysisJobStatusStateEnum? _state;
  AnalysisJobStatusStateEnum? get state => _$this._state;
  set state(AnalysisJobStatusStateEnum? state) => _$this._state = state;

  AnalysisJobStatusBuilder() {
    AnalysisJobStatus._defaults(this);
  }

  AnalysisJobStatusBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _createdAt = $v.createdAt;
      _errorMessage = $v.errorMessage;
      _finishedAt = $v.finishedAt;
      _jobId = $v.jobId;
      _ownerUserId = $v.ownerUserId;
      _progressCompleted = $v.progressCompleted;
      _progressTotal = $v.progressTotal;
      _sessionCount = $v.sessionCount;
      _source_ = $v.source_;
      _startedAt = $v.startedAt;
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisJobStatus other) {
    _$v = other as _$AnalysisJobStatus;
  }

  @override
  void update(void Function(AnalysisJobStatusBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisJobStatus build() => _build();

  _$AnalysisJobStatus _build() {
    final _$result = _$v ??
        _$AnalysisJobStatus._(
          createdAt: BuiltValueNullFieldError.checkNotNull(
              createdAt, r'AnalysisJobStatus', 'createdAt'),
          errorMessage: errorMessage,
          finishedAt: finishedAt,
          jobId: BuiltValueNullFieldError.checkNotNull(
              jobId, r'AnalysisJobStatus', 'jobId'),
          ownerUserId: ownerUserId,
          progressCompleted: BuiltValueNullFieldError.checkNotNull(
              progressCompleted, r'AnalysisJobStatus', 'progressCompleted'),
          progressTotal: BuiltValueNullFieldError.checkNotNull(
              progressTotal, r'AnalysisJobStatus', 'progressTotal'),
          sessionCount: BuiltValueNullFieldError.checkNotNull(
              sessionCount, r'AnalysisJobStatus', 'sessionCount'),
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'AnalysisJobStatus', 'source_'),
          startedAt: startedAt,
          state: BuiltValueNullFieldError.checkNotNull(
              state, r'AnalysisJobStatus', 'state'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
