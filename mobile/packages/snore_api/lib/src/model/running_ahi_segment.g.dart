// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'running_ahi_segment.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RunningAhiSegment extends RunningAhiSegment {
  @override
  final int sessionId;
  @override
  final DateTime start;
  @override
  final BuiltList<int> values;

  factory _$RunningAhiSegment(
          [void Function(RunningAhiSegmentBuilder)? updates]) =>
      (RunningAhiSegmentBuilder()..update(updates))._build();

  _$RunningAhiSegment._(
      {required this.sessionId, required this.start, required this.values})
      : super._();
  @override
  RunningAhiSegment rebuild(void Function(RunningAhiSegmentBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RunningAhiSegmentBuilder toBuilder() =>
      RunningAhiSegmentBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RunningAhiSegment &&
        sessionId == other.sessionId &&
        start == other.start &&
        values == other.values;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, start.hashCode);
    _$hash = $jc(_$hash, values.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RunningAhiSegment')
          ..add('sessionId', sessionId)
          ..add('start', start)
          ..add('values', values))
        .toString();
  }
}

class RunningAhiSegmentBuilder
    implements Builder<RunningAhiSegment, RunningAhiSegmentBuilder> {
  _$RunningAhiSegment? _$v;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  DateTime? _start;
  DateTime? get start => _$this._start;
  set start(DateTime? start) => _$this._start = start;

  ListBuilder<int>? _values;
  ListBuilder<int> get values => _$this._values ??= ListBuilder<int>();
  set values(ListBuilder<int>? values) => _$this._values = values;

  RunningAhiSegmentBuilder() {
    RunningAhiSegment._defaults(this);
  }

  RunningAhiSegmentBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _sessionId = $v.sessionId;
      _start = $v.start;
      _values = $v.values.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RunningAhiSegment other) {
    _$v = other as _$RunningAhiSegment;
  }

  @override
  void update(void Function(RunningAhiSegmentBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RunningAhiSegment build() => _build();

  _$RunningAhiSegment _build() {
    _$RunningAhiSegment _$result;
    try {
      _$result = _$v ??
          _$RunningAhiSegment._(
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'RunningAhiSegment', 'sessionId'),
            start: BuiltValueNullFieldError.checkNotNull(
                start, r'RunningAhiSegment', 'start'),
            values: values.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'values';
        values.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RunningAhiSegment', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
