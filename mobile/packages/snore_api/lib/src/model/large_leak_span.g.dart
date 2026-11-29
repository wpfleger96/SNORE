// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'large_leak_span.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$LargeLeakSpan extends LargeLeakSpan {
  @override
  final num durationSeconds;
  @override
  final DateTime end;
  @override
  final num offsetSeconds;
  @override
  final int sessionId;
  @override
  final DateTime start;

  factory _$LargeLeakSpan([void Function(LargeLeakSpanBuilder)? updates]) =>
      (LargeLeakSpanBuilder()..update(updates))._build();

  _$LargeLeakSpan._(
      {required this.durationSeconds,
      required this.end,
      required this.offsetSeconds,
      required this.sessionId,
      required this.start})
      : super._();
  @override
  LargeLeakSpan rebuild(void Function(LargeLeakSpanBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  LargeLeakSpanBuilder toBuilder() => LargeLeakSpanBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is LargeLeakSpan &&
        durationSeconds == other.durationSeconds &&
        end == other.end &&
        offsetSeconds == other.offsetSeconds &&
        sessionId == other.sessionId &&
        start == other.start;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, end.hashCode);
    _$hash = $jc(_$hash, offsetSeconds.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, start.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'LargeLeakSpan')
          ..add('durationSeconds', durationSeconds)
          ..add('end', end)
          ..add('offsetSeconds', offsetSeconds)
          ..add('sessionId', sessionId)
          ..add('start', start))
        .toString();
  }
}

class LargeLeakSpanBuilder
    implements Builder<LargeLeakSpan, LargeLeakSpanBuilder> {
  _$LargeLeakSpan? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  DateTime? _end;
  DateTime? get end => _$this._end;
  set end(DateTime? end) => _$this._end = end;

  num? _offsetSeconds;
  num? get offsetSeconds => _$this._offsetSeconds;
  set offsetSeconds(num? offsetSeconds) =>
      _$this._offsetSeconds = offsetSeconds;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  DateTime? _start;
  DateTime? get start => _$this._start;
  set start(DateTime? start) => _$this._start = start;

  LargeLeakSpanBuilder() {
    LargeLeakSpan._defaults(this);
  }

  LargeLeakSpanBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _end = $v.end;
      _offsetSeconds = $v.offsetSeconds;
      _sessionId = $v.sessionId;
      _start = $v.start;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(LargeLeakSpan other) {
    _$v = other as _$LargeLeakSpan;
  }

  @override
  void update(void Function(LargeLeakSpanBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  LargeLeakSpan build() => _build();

  _$LargeLeakSpan _build() {
    final _$result = _$v ??
        _$LargeLeakSpan._(
          durationSeconds: BuiltValueNullFieldError.checkNotNull(
              durationSeconds, r'LargeLeakSpan', 'durationSeconds'),
          end: BuiltValueNullFieldError.checkNotNull(
              end, r'LargeLeakSpan', 'end'),
          offsetSeconds: BuiltValueNullFieldError.checkNotNull(
              offsetSeconds, r'LargeLeakSpan', 'offsetSeconds'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'LargeLeakSpan', 'sessionId'),
          start: BuiltValueNullFieldError.checkNotNull(
              start, r'LargeLeakSpan', 'start'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
