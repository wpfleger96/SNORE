// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_overlap.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightOverlap extends NightOverlap {
  @override
  final num durationSeconds;
  @override
  final num offsetSeconds;
  @override
  final BuiltList<int> sessionIds;

  factory _$NightOverlap([void Function(NightOverlapBuilder)? updates]) =>
      (NightOverlapBuilder()..update(updates))._build();

  _$NightOverlap._(
      {required this.durationSeconds,
      required this.offsetSeconds,
      required this.sessionIds})
      : super._();
  @override
  NightOverlap rebuild(void Function(NightOverlapBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightOverlapBuilder toBuilder() => NightOverlapBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightOverlap &&
        durationSeconds == other.durationSeconds &&
        offsetSeconds == other.offsetSeconds &&
        sessionIds == other.sessionIds;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, offsetSeconds.hashCode);
    _$hash = $jc(_$hash, sessionIds.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightOverlap')
          ..add('durationSeconds', durationSeconds)
          ..add('offsetSeconds', offsetSeconds)
          ..add('sessionIds', sessionIds))
        .toString();
  }
}

class NightOverlapBuilder
    implements Builder<NightOverlap, NightOverlapBuilder> {
  _$NightOverlap? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  num? _offsetSeconds;
  num? get offsetSeconds => _$this._offsetSeconds;
  set offsetSeconds(num? offsetSeconds) =>
      _$this._offsetSeconds = offsetSeconds;

  ListBuilder<int>? _sessionIds;
  ListBuilder<int> get sessionIds => _$this._sessionIds ??= ListBuilder<int>();
  set sessionIds(ListBuilder<int>? sessionIds) =>
      _$this._sessionIds = sessionIds;

  NightOverlapBuilder() {
    NightOverlap._defaults(this);
  }

  NightOverlapBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _offsetSeconds = $v.offsetSeconds;
      _sessionIds = $v.sessionIds.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightOverlap other) {
    _$v = other as _$NightOverlap;
  }

  @override
  void update(void Function(NightOverlapBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightOverlap build() => _build();

  _$NightOverlap _build() {
    _$NightOverlap _$result;
    try {
      _$result = _$v ??
          _$NightOverlap._(
            durationSeconds: BuiltValueNullFieldError.checkNotNull(
                durationSeconds, r'NightOverlap', 'durationSeconds'),
            offsetSeconds: BuiltValueNullFieldError.checkNotNull(
                offsetSeconds, r'NightOverlap', 'offsetSeconds'),
            sessionIds: sessionIds.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessionIds';
        sessionIds.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'NightOverlap', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
