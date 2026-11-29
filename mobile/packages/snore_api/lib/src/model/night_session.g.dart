// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_session.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightSession extends NightSession {
  @override
  final num durationSeconds;
  @override
  final num offsetSeconds;
  @override
  final int sessionId;

  factory _$NightSession([void Function(NightSessionBuilder)? updates]) =>
      (NightSessionBuilder()..update(updates))._build();

  _$NightSession._(
      {required this.durationSeconds,
      required this.offsetSeconds,
      required this.sessionId})
      : super._();
  @override
  NightSession rebuild(void Function(NightSessionBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightSessionBuilder toBuilder() => NightSessionBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightSession &&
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
    return (newBuiltValueToStringHelper(r'NightSession')
          ..add('durationSeconds', durationSeconds)
          ..add('offsetSeconds', offsetSeconds)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class NightSessionBuilder
    implements Builder<NightSession, NightSessionBuilder> {
  _$NightSession? _$v;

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

  NightSessionBuilder() {
    NightSession._defaults(this);
  }

  NightSessionBuilder get _$this {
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
  void replace(NightSession other) {
    _$v = other as _$NightSession;
  }

  @override
  void update(void Function(NightSessionBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightSession build() => _build();

  _$NightSession _build() {
    final _$result = _$v ??
        _$NightSession._(
          durationSeconds: BuiltValueNullFieldError.checkNotNull(
              durationSeconds, r'NightSession', 'durationSeconds'),
          offsetSeconds: BuiltValueNullFieldError.checkNotNull(
              offsetSeconds, r'NightSession', 'offsetSeconds'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'NightSession', 'sessionId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
