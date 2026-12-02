// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_segment.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightSegment extends NightSegment {
  @override
  final int sessionId;
  @override
  final BuiltList<num> timestamps;
  @override
  final BuiltList<num?> values;

  factory _$NightSegment([void Function(NightSegmentBuilder)? updates]) =>
      (NightSegmentBuilder()..update(updates))._build();

  _$NightSegment._(
      {required this.sessionId, required this.timestamps, required this.values})
      : super._();
  @override
  NightSegment rebuild(void Function(NightSegmentBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightSegmentBuilder toBuilder() => NightSegmentBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightSegment &&
        sessionId == other.sessionId &&
        timestamps == other.timestamps &&
        values == other.values;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, timestamps.hashCode);
    _$hash = $jc(_$hash, values.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightSegment')
          ..add('sessionId', sessionId)
          ..add('timestamps', timestamps)
          ..add('values', values))
        .toString();
  }
}

class NightSegmentBuilder
    implements Builder<NightSegment, NightSegmentBuilder> {
  _$NightSegment? _$v;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  ListBuilder<num>? _timestamps;
  ListBuilder<num> get timestamps => _$this._timestamps ??= ListBuilder<num>();
  set timestamps(ListBuilder<num>? timestamps) =>
      _$this._timestamps = timestamps;

  ListBuilder<num?>? _values;
  ListBuilder<num?> get values => _$this._values ??= ListBuilder<num?>();
  set values(ListBuilder<num?>? values) => _$this._values = values;

  NightSegmentBuilder() {
    NightSegment._defaults(this);
  }

  NightSegmentBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _sessionId = $v.sessionId;
      _timestamps = $v.timestamps.toBuilder();
      _values = $v.values.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightSegment other) {
    _$v = other as _$NightSegment;
  }

  @override
  void update(void Function(NightSegmentBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightSegment build() => _build();

  _$NightSegment _build() {
    _$NightSegment _$result;
    try {
      _$result = _$v ??
          _$NightSegment._(
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'NightSegment', 'sessionId'),
            timestamps: timestamps.build(),
            values: values.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'timestamps';
        timestamps.build();
        _$failedField = 'values';
        values.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'NightSegment', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
