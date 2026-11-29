// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mask_on_span.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$MaskOnSpan extends MaskOnSpan {
  @override
  final num durationSeconds;
  @override
  final DateTime end;
  @override
  final int sessionId;
  @override
  final DateTime start;

  factory _$MaskOnSpan([void Function(MaskOnSpanBuilder)? updates]) =>
      (MaskOnSpanBuilder()..update(updates))._build();

  _$MaskOnSpan._(
      {required this.durationSeconds,
      required this.end,
      required this.sessionId,
      required this.start})
      : super._();
  @override
  MaskOnSpan rebuild(void Function(MaskOnSpanBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MaskOnSpanBuilder toBuilder() => MaskOnSpanBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MaskOnSpan &&
        durationSeconds == other.durationSeconds &&
        end == other.end &&
        sessionId == other.sessionId &&
        start == other.start;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, end.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, start.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'MaskOnSpan')
          ..add('durationSeconds', durationSeconds)
          ..add('end', end)
          ..add('sessionId', sessionId)
          ..add('start', start))
        .toString();
  }
}

class MaskOnSpanBuilder implements Builder<MaskOnSpan, MaskOnSpanBuilder> {
  _$MaskOnSpan? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  DateTime? _end;
  DateTime? get end => _$this._end;
  set end(DateTime? end) => _$this._end = end;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  DateTime? _start;
  DateTime? get start => _$this._start;
  set start(DateTime? start) => _$this._start = start;

  MaskOnSpanBuilder() {
    MaskOnSpan._defaults(this);
  }

  MaskOnSpanBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _end = $v.end;
      _sessionId = $v.sessionId;
      _start = $v.start;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(MaskOnSpan other) {
    _$v = other as _$MaskOnSpan;
  }

  @override
  void update(void Function(MaskOnSpanBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MaskOnSpan build() => _build();

  _$MaskOnSpan _build() {
    final _$result = _$v ??
        _$MaskOnSpan._(
          durationSeconds: BuiltValueNullFieldError.checkNotNull(
              durationSeconds, r'MaskOnSpan', 'durationSeconds'),
          end: BuiltValueNullFieldError.checkNotNull(end, r'MaskOnSpan', 'end'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'MaskOnSpan', 'sessionId'),
          start: BuiltValueNullFieldError.checkNotNull(
              start, r'MaskOnSpan', 'start'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
