// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'time_at_pressure.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TimeAtPressure extends TimeAtPressure {
  @override
  final BuiltList<num>? epapSeconds;
  @override
  final BuiltMap<String, BuiltList<int>> eventCounts;
  @override
  final BuiltList<num> pressureSeconds;
  @override
  final BuiltList<num> pressures;

  factory _$TimeAtPressure([void Function(TimeAtPressureBuilder)? updates]) =>
      (TimeAtPressureBuilder()..update(updates))._build();

  _$TimeAtPressure._(
      {this.epapSeconds,
      required this.eventCounts,
      required this.pressureSeconds,
      required this.pressures})
      : super._();
  @override
  TimeAtPressure rebuild(void Function(TimeAtPressureBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TimeAtPressureBuilder toBuilder() => TimeAtPressureBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TimeAtPressure &&
        epapSeconds == other.epapSeconds &&
        eventCounts == other.eventCounts &&
        pressureSeconds == other.pressureSeconds &&
        pressures == other.pressures;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, epapSeconds.hashCode);
    _$hash = $jc(_$hash, eventCounts.hashCode);
    _$hash = $jc(_$hash, pressureSeconds.hashCode);
    _$hash = $jc(_$hash, pressures.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TimeAtPressure')
          ..add('epapSeconds', epapSeconds)
          ..add('eventCounts', eventCounts)
          ..add('pressureSeconds', pressureSeconds)
          ..add('pressures', pressures))
        .toString();
  }
}

class TimeAtPressureBuilder
    implements Builder<TimeAtPressure, TimeAtPressureBuilder> {
  _$TimeAtPressure? _$v;

  ListBuilder<num>? _epapSeconds;
  ListBuilder<num> get epapSeconds =>
      _$this._epapSeconds ??= ListBuilder<num>();
  set epapSeconds(ListBuilder<num>? epapSeconds) =>
      _$this._epapSeconds = epapSeconds;

  MapBuilder<String, BuiltList<int>>? _eventCounts;
  MapBuilder<String, BuiltList<int>> get eventCounts =>
      _$this._eventCounts ??= MapBuilder<String, BuiltList<int>>();
  set eventCounts(MapBuilder<String, BuiltList<int>>? eventCounts) =>
      _$this._eventCounts = eventCounts;

  ListBuilder<num>? _pressureSeconds;
  ListBuilder<num> get pressureSeconds =>
      _$this._pressureSeconds ??= ListBuilder<num>();
  set pressureSeconds(ListBuilder<num>? pressureSeconds) =>
      _$this._pressureSeconds = pressureSeconds;

  ListBuilder<num>? _pressures;
  ListBuilder<num> get pressures => _$this._pressures ??= ListBuilder<num>();
  set pressures(ListBuilder<num>? pressures) => _$this._pressures = pressures;

  TimeAtPressureBuilder() {
    TimeAtPressure._defaults(this);
  }

  TimeAtPressureBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _epapSeconds = $v.epapSeconds?.toBuilder();
      _eventCounts = $v.eventCounts.toBuilder();
      _pressureSeconds = $v.pressureSeconds.toBuilder();
      _pressures = $v.pressures.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TimeAtPressure other) {
    _$v = other as _$TimeAtPressure;
  }

  @override
  void update(void Function(TimeAtPressureBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TimeAtPressure build() => _build();

  _$TimeAtPressure _build() {
    _$TimeAtPressure _$result;
    try {
      _$result = _$v ??
          _$TimeAtPressure._(
            epapSeconds: _epapSeconds?.build(),
            eventCounts: eventCounts.build(),
            pressureSeconds: pressureSeconds.build(),
            pressures: pressures.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'epapSeconds';
        _epapSeconds?.build();
        _$failedField = 'eventCounts';
        eventCounts.build();
        _$failedField = 'pressureSeconds';
        pressureSeconds.build();
        _$failedField = 'pressures';
        pressures.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'TimeAtPressure', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
