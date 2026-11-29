// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'device_usage_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeviceUsageSummary extends DeviceUsageSummary {
  @override
  final Date? firstSessionDate;
  @override
  final Date? lastSessionDate;
  @override
  final int sessionCount;
  @override
  final BuiltList<String> therapyModes;
  @override
  final num totalTherapyHours;

  factory _$DeviceUsageSummary(
          [void Function(DeviceUsageSummaryBuilder)? updates]) =>
      (DeviceUsageSummaryBuilder()..update(updates))._build();

  _$DeviceUsageSummary._(
      {this.firstSessionDate,
      this.lastSessionDate,
      required this.sessionCount,
      required this.therapyModes,
      required this.totalTherapyHours})
      : super._();
  @override
  DeviceUsageSummary rebuild(
          void Function(DeviceUsageSummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeviceUsageSummaryBuilder toBuilder() =>
      DeviceUsageSummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeviceUsageSummary &&
        firstSessionDate == other.firstSessionDate &&
        lastSessionDate == other.lastSessionDate &&
        sessionCount == other.sessionCount &&
        therapyModes == other.therapyModes &&
        totalTherapyHours == other.totalTherapyHours;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, firstSessionDate.hashCode);
    _$hash = $jc(_$hash, lastSessionDate.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, therapyModes.hashCode);
    _$hash = $jc(_$hash, totalTherapyHours.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeviceUsageSummary')
          ..add('firstSessionDate', firstSessionDate)
          ..add('lastSessionDate', lastSessionDate)
          ..add('sessionCount', sessionCount)
          ..add('therapyModes', therapyModes)
          ..add('totalTherapyHours', totalTherapyHours))
        .toString();
  }
}

class DeviceUsageSummaryBuilder
    implements Builder<DeviceUsageSummary, DeviceUsageSummaryBuilder> {
  _$DeviceUsageSummary? _$v;

  Date? _firstSessionDate;
  Date? get firstSessionDate => _$this._firstSessionDate;
  set firstSessionDate(Date? firstSessionDate) =>
      _$this._firstSessionDate = firstSessionDate;

  Date? _lastSessionDate;
  Date? get lastSessionDate => _$this._lastSessionDate;
  set lastSessionDate(Date? lastSessionDate) =>
      _$this._lastSessionDate = lastSessionDate;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  ListBuilder<String>? _therapyModes;
  ListBuilder<String> get therapyModes =>
      _$this._therapyModes ??= ListBuilder<String>();
  set therapyModes(ListBuilder<String>? therapyModes) =>
      _$this._therapyModes = therapyModes;

  num? _totalTherapyHours;
  num? get totalTherapyHours => _$this._totalTherapyHours;
  set totalTherapyHours(num? totalTherapyHours) =>
      _$this._totalTherapyHours = totalTherapyHours;

  DeviceUsageSummaryBuilder() {
    DeviceUsageSummary._defaults(this);
  }

  DeviceUsageSummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _firstSessionDate = $v.firstSessionDate;
      _lastSessionDate = $v.lastSessionDate;
      _sessionCount = $v.sessionCount;
      _therapyModes = $v.therapyModes.toBuilder();
      _totalTherapyHours = $v.totalTherapyHours;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeviceUsageSummary other) {
    _$v = other as _$DeviceUsageSummary;
  }

  @override
  void update(void Function(DeviceUsageSummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeviceUsageSummary build() => _build();

  _$DeviceUsageSummary _build() {
    _$DeviceUsageSummary _$result;
    try {
      _$result = _$v ??
          _$DeviceUsageSummary._(
            firstSessionDate: firstSessionDate,
            lastSessionDate: lastSessionDate,
            sessionCount: BuiltValueNullFieldError.checkNotNull(
                sessionCount, r'DeviceUsageSummary', 'sessionCount'),
            therapyModes: therapyModes.build(),
            totalTherapyHours: BuiltValueNullFieldError.checkNotNull(
                totalTherapyHours, r'DeviceUsageSummary', 'totalTherapyHours'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'therapyModes';
        therapyModes.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DeviceUsageSummary', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
