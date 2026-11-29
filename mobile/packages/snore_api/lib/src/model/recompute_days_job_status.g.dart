// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'recompute_days_job_status.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const RecomputeDaysJobStatusStateEnum _$recomputeDaysJobStatusStateEnum_queued =
    const RecomputeDaysJobStatusStateEnum._('queued');
const RecomputeDaysJobStatusStateEnum
    _$recomputeDaysJobStatusStateEnum_running =
    const RecomputeDaysJobStatusStateEnum._('running');
const RecomputeDaysJobStatusStateEnum
    _$recomputeDaysJobStatusStateEnum_succeeded =
    const RecomputeDaysJobStatusStateEnum._('succeeded');
const RecomputeDaysJobStatusStateEnum _$recomputeDaysJobStatusStateEnum_failed =
    const RecomputeDaysJobStatusStateEnum._('failed');
const RecomputeDaysJobStatusStateEnum
    _$recomputeDaysJobStatusStateEnum_cancelled =
    const RecomputeDaysJobStatusStateEnum._('cancelled');

RecomputeDaysJobStatusStateEnum _$recomputeDaysJobStatusStateEnumValueOf(
    String name) {
  switch (name) {
    case 'queued':
      return _$recomputeDaysJobStatusStateEnum_queued;
    case 'running':
      return _$recomputeDaysJobStatusStateEnum_running;
    case 'succeeded':
      return _$recomputeDaysJobStatusStateEnum_succeeded;
    case 'failed':
      return _$recomputeDaysJobStatusStateEnum_failed;
    case 'cancelled':
      return _$recomputeDaysJobStatusStateEnum_cancelled;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<RecomputeDaysJobStatusStateEnum>
    _$recomputeDaysJobStatusStateEnumValues = BuiltSet<
        RecomputeDaysJobStatusStateEnum>(const <RecomputeDaysJobStatusStateEnum>[
  _$recomputeDaysJobStatusStateEnum_queued,
  _$recomputeDaysJobStatusStateEnum_running,
  _$recomputeDaysJobStatusStateEnum_succeeded,
  _$recomputeDaysJobStatusStateEnum_failed,
  _$recomputeDaysJobStatusStateEnum_cancelled,
]);

Serializer<RecomputeDaysJobStatusStateEnum>
    _$recomputeDaysJobStatusStateEnumSerializer =
    _$RecomputeDaysJobStatusStateEnumSerializer();

class _$RecomputeDaysJobStatusStateEnumSerializer
    implements PrimitiveSerializer<RecomputeDaysJobStatusStateEnum> {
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
  final Iterable<Type> types = const <Type>[RecomputeDaysJobStatusStateEnum];
  @override
  final String wireName = 'RecomputeDaysJobStatusStateEnum';

  @override
  Object serialize(
          Serializers serializers, RecomputeDaysJobStatusStateEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  RecomputeDaysJobStatusStateEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      RecomputeDaysJobStatusStateEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$RecomputeDaysJobStatus extends RecomputeDaysJobStatus {
  @override
  final int daysProcessed;
  @override
  final int? daysTotal;
  @override
  final String? errorMessage;
  @override
  final String jobId;
  @override
  final RecomputeDaysResult? result;
  @override
  final RecomputeDaysJobStatusStateEnum state;

  factory _$RecomputeDaysJobStatus(
          [void Function(RecomputeDaysJobStatusBuilder)? updates]) =>
      (RecomputeDaysJobStatusBuilder()..update(updates))._build();

  _$RecomputeDaysJobStatus._(
      {required this.daysProcessed,
      this.daysTotal,
      this.errorMessage,
      required this.jobId,
      this.result,
      required this.state})
      : super._();
  @override
  RecomputeDaysJobStatus rebuild(
          void Function(RecomputeDaysJobStatusBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RecomputeDaysJobStatusBuilder toBuilder() =>
      RecomputeDaysJobStatusBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RecomputeDaysJobStatus &&
        daysProcessed == other.daysProcessed &&
        daysTotal == other.daysTotal &&
        errorMessage == other.errorMessage &&
        jobId == other.jobId &&
        result == other.result &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, daysProcessed.hashCode);
    _$hash = $jc(_$hash, daysTotal.hashCode);
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, result.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RecomputeDaysJobStatus')
          ..add('daysProcessed', daysProcessed)
          ..add('daysTotal', daysTotal)
          ..add('errorMessage', errorMessage)
          ..add('jobId', jobId)
          ..add('result', result)
          ..add('state', state))
        .toString();
  }
}

class RecomputeDaysJobStatusBuilder
    implements Builder<RecomputeDaysJobStatus, RecomputeDaysJobStatusBuilder> {
  _$RecomputeDaysJobStatus? _$v;

  int? _daysProcessed;
  int? get daysProcessed => _$this._daysProcessed;
  set daysProcessed(int? daysProcessed) =>
      _$this._daysProcessed = daysProcessed;

  int? _daysTotal;
  int? get daysTotal => _$this._daysTotal;
  set daysTotal(int? daysTotal) => _$this._daysTotal = daysTotal;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  RecomputeDaysResultBuilder? _result;
  RecomputeDaysResultBuilder get result =>
      _$this._result ??= RecomputeDaysResultBuilder();
  set result(RecomputeDaysResultBuilder? result) => _$this._result = result;

  RecomputeDaysJobStatusStateEnum? _state;
  RecomputeDaysJobStatusStateEnum? get state => _$this._state;
  set state(RecomputeDaysJobStatusStateEnum? state) => _$this._state = state;

  RecomputeDaysJobStatusBuilder() {
    RecomputeDaysJobStatus._defaults(this);
  }

  RecomputeDaysJobStatusBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _daysProcessed = $v.daysProcessed;
      _daysTotal = $v.daysTotal;
      _errorMessage = $v.errorMessage;
      _jobId = $v.jobId;
      _result = $v.result?.toBuilder();
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RecomputeDaysJobStatus other) {
    _$v = other as _$RecomputeDaysJobStatus;
  }

  @override
  void update(void Function(RecomputeDaysJobStatusBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RecomputeDaysJobStatus build() => _build();

  _$RecomputeDaysJobStatus _build() {
    _$RecomputeDaysJobStatus _$result;
    try {
      _$result = _$v ??
          _$RecomputeDaysJobStatus._(
            daysProcessed: BuiltValueNullFieldError.checkNotNull(
                daysProcessed, r'RecomputeDaysJobStatus', 'daysProcessed'),
            daysTotal: daysTotal,
            errorMessage: errorMessage,
            jobId: BuiltValueNullFieldError.checkNotNull(
                jobId, r'RecomputeDaysJobStatus', 'jobId'),
            result: _result?.build(),
            state: BuiltValueNullFieldError.checkNotNull(
                state, r'RecomputeDaysJobStatus', 'state'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'result';
        _result?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RecomputeDaysJobStatus', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
