// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'reset_job_enqueued.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnum_queued =
    const ResetJobEnqueuedStateEnum._('queued');
const ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnum_running =
    const ResetJobEnqueuedStateEnum._('running');
const ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnum_succeeded =
    const ResetJobEnqueuedStateEnum._('succeeded');
const ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnum_failed =
    const ResetJobEnqueuedStateEnum._('failed');
const ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnum_cancelled =
    const ResetJobEnqueuedStateEnum._('cancelled');

ResetJobEnqueuedStateEnum _$resetJobEnqueuedStateEnumValueOf(String name) {
  switch (name) {
    case 'queued':
      return _$resetJobEnqueuedStateEnum_queued;
    case 'running':
      return _$resetJobEnqueuedStateEnum_running;
    case 'succeeded':
      return _$resetJobEnqueuedStateEnum_succeeded;
    case 'failed':
      return _$resetJobEnqueuedStateEnum_failed;
    case 'cancelled':
      return _$resetJobEnqueuedStateEnum_cancelled;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ResetJobEnqueuedStateEnum> _$resetJobEnqueuedStateEnumValues =
    BuiltSet<ResetJobEnqueuedStateEnum>(const <ResetJobEnqueuedStateEnum>[
  _$resetJobEnqueuedStateEnum_queued,
  _$resetJobEnqueuedStateEnum_running,
  _$resetJobEnqueuedStateEnum_succeeded,
  _$resetJobEnqueuedStateEnum_failed,
  _$resetJobEnqueuedStateEnum_cancelled,
]);

Serializer<ResetJobEnqueuedStateEnum> _$resetJobEnqueuedStateEnumSerializer =
    _$ResetJobEnqueuedStateEnumSerializer();

class _$ResetJobEnqueuedStateEnumSerializer
    implements PrimitiveSerializer<ResetJobEnqueuedStateEnum> {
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
  final Iterable<Type> types = const <Type>[ResetJobEnqueuedStateEnum];
  @override
  final String wireName = 'ResetJobEnqueuedStateEnum';

  @override
  Object serialize(Serializers serializers, ResetJobEnqueuedStateEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ResetJobEnqueuedStateEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ResetJobEnqueuedStateEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ResetJobEnqueued extends ResetJobEnqueued {
  @override
  final String jobId;
  @override
  final ResetJobEnqueuedStateEnum state;

  factory _$ResetJobEnqueued(
          [void Function(ResetJobEnqueuedBuilder)? updates]) =>
      (ResetJobEnqueuedBuilder()..update(updates))._build();

  _$ResetJobEnqueued._({required this.jobId, required this.state}) : super._();
  @override
  ResetJobEnqueued rebuild(void Function(ResetJobEnqueuedBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ResetJobEnqueuedBuilder toBuilder() =>
      ResetJobEnqueuedBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ResetJobEnqueued &&
        jobId == other.jobId &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ResetJobEnqueued')
          ..add('jobId', jobId)
          ..add('state', state))
        .toString();
  }
}

class ResetJobEnqueuedBuilder
    implements Builder<ResetJobEnqueued, ResetJobEnqueuedBuilder> {
  _$ResetJobEnqueued? _$v;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  ResetJobEnqueuedStateEnum? _state;
  ResetJobEnqueuedStateEnum? get state => _$this._state;
  set state(ResetJobEnqueuedStateEnum? state) => _$this._state = state;

  ResetJobEnqueuedBuilder() {
    ResetJobEnqueued._defaults(this);
  }

  ResetJobEnqueuedBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _jobId = $v.jobId;
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ResetJobEnqueued other) {
    _$v = other as _$ResetJobEnqueued;
  }

  @override
  void update(void Function(ResetJobEnqueuedBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ResetJobEnqueued build() => _build();

  _$ResetJobEnqueued _build() {
    final _$result = _$v ??
        _$ResetJobEnqueued._(
          jobId: BuiltValueNullFieldError.checkNotNull(
              jobId, r'ResetJobEnqueued', 'jobId'),
          state: BuiltValueNullFieldError.checkNotNull(
              state, r'ResetJobEnqueued', 'state'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
