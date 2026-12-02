// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rx_period_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RxPeriodResponse extends RxPeriodResponse {
  @override
  final num? avgAhi;
  @override
  final num? avgHours;
  @override
  final num? avgLeak;
  @override
  final int daysCount;
  @override
  final int? deviceId;
  @override
  final String? deviceName;
  @override
  final Date endDate;
  @override
  final num? medianAhi;
  @override
  final BuiltMap<String, String> settings;
  @override
  final Date startDate;
  @override
  final num? totalHours;

  factory _$RxPeriodResponse(
          [void Function(RxPeriodResponseBuilder)? updates]) =>
      (RxPeriodResponseBuilder()..update(updates))._build();

  _$RxPeriodResponse._(
      {this.avgAhi,
      this.avgHours,
      this.avgLeak,
      required this.daysCount,
      this.deviceId,
      this.deviceName,
      required this.endDate,
      this.medianAhi,
      required this.settings,
      required this.startDate,
      this.totalHours})
      : super._();
  @override
  RxPeriodResponse rebuild(void Function(RxPeriodResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RxPeriodResponseBuilder toBuilder() =>
      RxPeriodResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RxPeriodResponse &&
        avgAhi == other.avgAhi &&
        avgHours == other.avgHours &&
        avgLeak == other.avgLeak &&
        daysCount == other.daysCount &&
        deviceId == other.deviceId &&
        deviceName == other.deviceName &&
        endDate == other.endDate &&
        medianAhi == other.medianAhi &&
        settings == other.settings &&
        startDate == other.startDate &&
        totalHours == other.totalHours;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, avgAhi.hashCode);
    _$hash = $jc(_$hash, avgHours.hashCode);
    _$hash = $jc(_$hash, avgLeak.hashCode);
    _$hash = $jc(_$hash, daysCount.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, deviceName.hashCode);
    _$hash = $jc(_$hash, endDate.hashCode);
    _$hash = $jc(_$hash, medianAhi.hashCode);
    _$hash = $jc(_$hash, settings.hashCode);
    _$hash = $jc(_$hash, startDate.hashCode);
    _$hash = $jc(_$hash, totalHours.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RxPeriodResponse')
          ..add('avgAhi', avgAhi)
          ..add('avgHours', avgHours)
          ..add('avgLeak', avgLeak)
          ..add('daysCount', daysCount)
          ..add('deviceId', deviceId)
          ..add('deviceName', deviceName)
          ..add('endDate', endDate)
          ..add('medianAhi', medianAhi)
          ..add('settings', settings)
          ..add('startDate', startDate)
          ..add('totalHours', totalHours))
        .toString();
  }
}

class RxPeriodResponseBuilder
    implements Builder<RxPeriodResponse, RxPeriodResponseBuilder> {
  _$RxPeriodResponse? _$v;

  num? _avgAhi;
  num? get avgAhi => _$this._avgAhi;
  set avgAhi(num? avgAhi) => _$this._avgAhi = avgAhi;

  num? _avgHours;
  num? get avgHours => _$this._avgHours;
  set avgHours(num? avgHours) => _$this._avgHours = avgHours;

  num? _avgLeak;
  num? get avgLeak => _$this._avgLeak;
  set avgLeak(num? avgLeak) => _$this._avgLeak = avgLeak;

  int? _daysCount;
  int? get daysCount => _$this._daysCount;
  set daysCount(int? daysCount) => _$this._daysCount = daysCount;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  String? _deviceName;
  String? get deviceName => _$this._deviceName;
  set deviceName(String? deviceName) => _$this._deviceName = deviceName;

  Date? _endDate;
  Date? get endDate => _$this._endDate;
  set endDate(Date? endDate) => _$this._endDate = endDate;

  num? _medianAhi;
  num? get medianAhi => _$this._medianAhi;
  set medianAhi(num? medianAhi) => _$this._medianAhi = medianAhi;

  MapBuilder<String, String>? _settings;
  MapBuilder<String, String> get settings =>
      _$this._settings ??= MapBuilder<String, String>();
  set settings(MapBuilder<String, String>? settings) =>
      _$this._settings = settings;

  Date? _startDate;
  Date? get startDate => _$this._startDate;
  set startDate(Date? startDate) => _$this._startDate = startDate;

  num? _totalHours;
  num? get totalHours => _$this._totalHours;
  set totalHours(num? totalHours) => _$this._totalHours = totalHours;

  RxPeriodResponseBuilder() {
    RxPeriodResponse._defaults(this);
  }

  RxPeriodResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _avgAhi = $v.avgAhi;
      _avgHours = $v.avgHours;
      _avgLeak = $v.avgLeak;
      _daysCount = $v.daysCount;
      _deviceId = $v.deviceId;
      _deviceName = $v.deviceName;
      _endDate = $v.endDate;
      _medianAhi = $v.medianAhi;
      _settings = $v.settings.toBuilder();
      _startDate = $v.startDate;
      _totalHours = $v.totalHours;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RxPeriodResponse other) {
    _$v = other as _$RxPeriodResponse;
  }

  @override
  void update(void Function(RxPeriodResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RxPeriodResponse build() => _build();

  _$RxPeriodResponse _build() {
    _$RxPeriodResponse _$result;
    try {
      _$result = _$v ??
          _$RxPeriodResponse._(
            avgAhi: avgAhi,
            avgHours: avgHours,
            avgLeak: avgLeak,
            daysCount: BuiltValueNullFieldError.checkNotNull(
                daysCount, r'RxPeriodResponse', 'daysCount'),
            deviceId: deviceId,
            deviceName: deviceName,
            endDate: BuiltValueNullFieldError.checkNotNull(
                endDate, r'RxPeriodResponse', 'endDate'),
            medianAhi: medianAhi,
            settings: settings.build(),
            startDate: BuiltValueNullFieldError.checkNotNull(
                startDate, r'RxPeriodResponse', 'startDate'),
            totalHours: totalHours,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'settings';
        settings.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RxPeriodResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
