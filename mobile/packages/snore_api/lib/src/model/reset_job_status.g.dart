// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'reset_job_status.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ResetJobStatusKindEnum _$resetJobStatusKindEnum_reset =
    const ResetJobStatusKindEnum._('reset');
const ResetJobStatusKindEnum _$resetJobStatusKindEnum_deleteData =
    const ResetJobStatusKindEnum._('deleteData');

ResetJobStatusKindEnum _$resetJobStatusKindEnumValueOf(String name) {
  switch (name) {
    case 'reset':
      return _$resetJobStatusKindEnum_reset;
    case 'deleteData':
      return _$resetJobStatusKindEnum_deleteData;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ResetJobStatusKindEnum> _$resetJobStatusKindEnumValues =
    BuiltSet<ResetJobStatusKindEnum>(const <ResetJobStatusKindEnum>[
  _$resetJobStatusKindEnum_reset,
  _$resetJobStatusKindEnum_deleteData,
]);

const ResetJobStatusStateEnum _$resetJobStatusStateEnum_queued =
    const ResetJobStatusStateEnum._('queued');
const ResetJobStatusStateEnum _$resetJobStatusStateEnum_running =
    const ResetJobStatusStateEnum._('running');
const ResetJobStatusStateEnum _$resetJobStatusStateEnum_succeeded =
    const ResetJobStatusStateEnum._('succeeded');
const ResetJobStatusStateEnum _$resetJobStatusStateEnum_failed =
    const ResetJobStatusStateEnum._('failed');
const ResetJobStatusStateEnum _$resetJobStatusStateEnum_cancelled =
    const ResetJobStatusStateEnum._('cancelled');

ResetJobStatusStateEnum _$resetJobStatusStateEnumValueOf(String name) {
  switch (name) {
    case 'queued':
      return _$resetJobStatusStateEnum_queued;
    case 'running':
      return _$resetJobStatusStateEnum_running;
    case 'succeeded':
      return _$resetJobStatusStateEnum_succeeded;
    case 'failed':
      return _$resetJobStatusStateEnum_failed;
    case 'cancelled':
      return _$resetJobStatusStateEnum_cancelled;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ResetJobStatusStateEnum> _$resetJobStatusStateEnumValues =
    BuiltSet<ResetJobStatusStateEnum>(const <ResetJobStatusStateEnum>[
  _$resetJobStatusStateEnum_queued,
  _$resetJobStatusStateEnum_running,
  _$resetJobStatusStateEnum_succeeded,
  _$resetJobStatusStateEnum_failed,
  _$resetJobStatusStateEnum_cancelled,
]);

Serializer<ResetJobStatusKindEnum> _$resetJobStatusKindEnumSerializer =
    _$ResetJobStatusKindEnumSerializer();
Serializer<ResetJobStatusStateEnum> _$resetJobStatusStateEnumSerializer =
    _$ResetJobStatusStateEnumSerializer();

class _$ResetJobStatusKindEnumSerializer
    implements PrimitiveSerializer<ResetJobStatusKindEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'reset': 'reset',
    'deleteData': 'delete_data',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'reset': 'reset',
    'delete_data': 'deleteData',
  };

  @override
  final Iterable<Type> types = const <Type>[ResetJobStatusKindEnum];
  @override
  final String wireName = 'ResetJobStatusKindEnum';

  @override
  Object serialize(Serializers serializers, ResetJobStatusKindEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ResetJobStatusKindEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ResetJobStatusKindEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ResetJobStatusStateEnumSerializer
    implements PrimitiveSerializer<ResetJobStatusStateEnum> {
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
  final Iterable<Type> types = const <Type>[ResetJobStatusStateEnum];
  @override
  final String wireName = 'ResetJobStatusStateEnum';

  @override
  Object serialize(Serializers serializers, ResetJobStatusStateEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ResetJobStatusStateEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ResetJobStatusStateEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ResetJobStatus extends ResetJobStatus {
  @override
  final DeleteDataResult? deleteDataResult;
  @override
  final String? errorMessage;
  @override
  final ResetJobStatusKindEnum kind;
  @override
  final ResetResult? resetResult;
  @override
  final ResetJobStatusStateEnum state;

  factory _$ResetJobStatus([void Function(ResetJobStatusBuilder)? updates]) =>
      (ResetJobStatusBuilder()..update(updates))._build();

  _$ResetJobStatus._(
      {this.deleteDataResult,
      this.errorMessage,
      required this.kind,
      this.resetResult,
      required this.state})
      : super._();
  @override
  ResetJobStatus rebuild(void Function(ResetJobStatusBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ResetJobStatusBuilder toBuilder() => ResetJobStatusBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ResetJobStatus &&
        deleteDataResult == other.deleteDataResult &&
        errorMessage == other.errorMessage &&
        kind == other.kind &&
        resetResult == other.resetResult &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, deleteDataResult.hashCode);
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, kind.hashCode);
    _$hash = $jc(_$hash, resetResult.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ResetJobStatus')
          ..add('deleteDataResult', deleteDataResult)
          ..add('errorMessage', errorMessage)
          ..add('kind', kind)
          ..add('resetResult', resetResult)
          ..add('state', state))
        .toString();
  }
}

class ResetJobStatusBuilder
    implements Builder<ResetJobStatus, ResetJobStatusBuilder> {
  _$ResetJobStatus? _$v;

  DeleteDataResultBuilder? _deleteDataResult;
  DeleteDataResultBuilder get deleteDataResult =>
      _$this._deleteDataResult ??= DeleteDataResultBuilder();
  set deleteDataResult(DeleteDataResultBuilder? deleteDataResult) =>
      _$this._deleteDataResult = deleteDataResult;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  ResetJobStatusKindEnum? _kind;
  ResetJobStatusKindEnum? get kind => _$this._kind;
  set kind(ResetJobStatusKindEnum? kind) => _$this._kind = kind;

  ResetResultBuilder? _resetResult;
  ResetResultBuilder get resetResult =>
      _$this._resetResult ??= ResetResultBuilder();
  set resetResult(ResetResultBuilder? resetResult) =>
      _$this._resetResult = resetResult;

  ResetJobStatusStateEnum? _state;
  ResetJobStatusStateEnum? get state => _$this._state;
  set state(ResetJobStatusStateEnum? state) => _$this._state = state;

  ResetJobStatusBuilder() {
    ResetJobStatus._defaults(this);
  }

  ResetJobStatusBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _deleteDataResult = $v.deleteDataResult?.toBuilder();
      _errorMessage = $v.errorMessage;
      _kind = $v.kind;
      _resetResult = $v.resetResult?.toBuilder();
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ResetJobStatus other) {
    _$v = other as _$ResetJobStatus;
  }

  @override
  void update(void Function(ResetJobStatusBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ResetJobStatus build() => _build();

  _$ResetJobStatus _build() {
    _$ResetJobStatus _$result;
    try {
      _$result = _$v ??
          _$ResetJobStatus._(
            deleteDataResult: _deleteDataResult?.build(),
            errorMessage: errorMessage,
            kind: BuiltValueNullFieldError.checkNotNull(
                kind, r'ResetJobStatus', 'kind'),
            resetResult: _resetResult?.build(),
            state: BuiltValueNullFieldError.checkNotNull(
                state, r'ResetJobStatus', 'state'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'deleteDataResult';
        _deleteDataResult?.build();

        _$failedField = 'resetResult';
        _resetResult?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ResetJobStatus', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
