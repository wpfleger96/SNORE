// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_span.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightSpan extends NightSpan {
  @override
  final num durationSeconds;
  @override
  final num offsetSeconds;
  @override
  final int sessionId;

  factory _$NightSpan([void Function(NightSpanBuilder)? updates]) =>
      (NightSpanBuilder()..update(updates))._build();

  _$NightSpan._(
      {required this.durationSeconds,
      required this.offsetSeconds,
      required this.sessionId})
      : super._();
  @override
  NightSpan rebuild(void Function(NightSpanBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightSpanBuilder toBuilder() => NightSpanBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightSpan &&
        durationSeconds == other.durationSeconds &&
        offsetSeconds == other.offsetSeconds &&
        sessionId == other.sessionId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, offsetSeconds.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightSpan')
          ..add('durationSeconds', durationSeconds)
          ..add('offsetSeconds', offsetSeconds)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class NightSpanBuilder implements Builder<NightSpan, NightSpanBuilder> {
  _$NightSpan? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  num? _offsetSeconds;
  num? get offsetSeconds => _$this._offsetSeconds;
  set offsetSeconds(num? offsetSeconds) =>
      _$this._offsetSeconds = offsetSeconds;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  NightSpanBuilder() {
    NightSpan._defaults(this);
  }

  NightSpanBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _offsetSeconds = $v.offsetSeconds;
      _sessionId = $v.sessionId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightSpan other) {
    _$v = other as _$NightSpan;
  }

  @override
  void update(void Function(NightSpanBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightSpan build() => _build();

  _$NightSpan _build() {
    final _$result = _$v ??
        _$NightSpan._(
          durationSeconds: BuiltValueNullFieldError.checkNotNull(
              durationSeconds, r'NightSpan', 'durationSeconds'),
          offsetSeconds: BuiltValueNullFieldError.checkNotNull(
              offsetSeconds, r'NightSpan', 'offsetSeconds'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'NightSpan', 'sessionId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
