// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_night_detail_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthNightDetailRead extends HealthNightDetailRead {
  @override
  final num? avgRr;
  @override
  final num? avgSpo2Pct;
  @override
  final num? awakeSeconds;
  @override
  final num? breathingDisturbances;
  @override
  final DateTime computedAt;
  @override
  final num? coreSeconds;
  @override
  final num? deepSeconds;
  @override
  final num? minSpo2Pct;
  @override
  final Date nightDate;
  @override
  final String? preferredSource;
  @override
  final num? remSeconds;
  @override
  final num? sleepEfficiencyPct;
  @override
  final num? stageCoveragePct;
  @override
  final num? timeInBedSeconds;
  @override
  final num? totalSleepSeconds;
  @override
  final num? unspecifiedSeconds;

  factory _$HealthNightDetailRead(
          [void Function(HealthNightDetailReadBuilder)? updates]) =>
      (HealthNightDetailReadBuilder()..update(updates))._build();

  _$HealthNightDetailRead._(
      {this.avgRr,
      this.avgSpo2Pct,
      this.awakeSeconds,
      this.breathingDisturbances,
      required this.computedAt,
      this.coreSeconds,
      this.deepSeconds,
      this.minSpo2Pct,
      required this.nightDate,
      this.preferredSource,
      this.remSeconds,
      this.sleepEfficiencyPct,
      this.stageCoveragePct,
      this.timeInBedSeconds,
      this.totalSleepSeconds,
      this.unspecifiedSeconds})
      : super._();
  @override
  HealthNightDetailRead rebuild(
          void Function(HealthNightDetailReadBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthNightDetailReadBuilder toBuilder() =>
      HealthNightDetailReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthNightDetailRead &&
        avgRr == other.avgRr &&
        avgSpo2Pct == other.avgSpo2Pct &&
        awakeSeconds == other.awakeSeconds &&
        breathingDisturbances == other.breathingDisturbances &&
        computedAt == other.computedAt &&
        coreSeconds == other.coreSeconds &&
        deepSeconds == other.deepSeconds &&
        minSpo2Pct == other.minSpo2Pct &&
        nightDate == other.nightDate &&
        preferredSource == other.preferredSource &&
        remSeconds == other.remSeconds &&
        sleepEfficiencyPct == other.sleepEfficiencyPct &&
        stageCoveragePct == other.stageCoveragePct &&
        timeInBedSeconds == other.timeInBedSeconds &&
        totalSleepSeconds == other.totalSleepSeconds &&
        unspecifiedSeconds == other.unspecifiedSeconds;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, avgRr.hashCode);
    _$hash = $jc(_$hash, avgSpo2Pct.hashCode);
    _$hash = $jc(_$hash, awakeSeconds.hashCode);
    _$hash = $jc(_$hash, breathingDisturbances.hashCode);
    _$hash = $jc(_$hash, computedAt.hashCode);
    _$hash = $jc(_$hash, coreSeconds.hashCode);
    _$hash = $jc(_$hash, deepSeconds.hashCode);
    _$hash = $jc(_$hash, minSpo2Pct.hashCode);
    _$hash = $jc(_$hash, nightDate.hashCode);
    _$hash = $jc(_$hash, preferredSource.hashCode);
    _$hash = $jc(_$hash, remSeconds.hashCode);
    _$hash = $jc(_$hash, sleepEfficiencyPct.hashCode);
    _$hash = $jc(_$hash, stageCoveragePct.hashCode);
    _$hash = $jc(_$hash, timeInBedSeconds.hashCode);
    _$hash = $jc(_$hash, totalSleepSeconds.hashCode);
    _$hash = $jc(_$hash, unspecifiedSeconds.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthNightDetailRead')
          ..add('avgRr', avgRr)
          ..add('avgSpo2Pct', avgSpo2Pct)
          ..add('awakeSeconds', awakeSeconds)
          ..add('breathingDisturbances', breathingDisturbances)
          ..add('computedAt', computedAt)
          ..add('coreSeconds', coreSeconds)
          ..add('deepSeconds', deepSeconds)
          ..add('minSpo2Pct', minSpo2Pct)
          ..add('nightDate', nightDate)
          ..add('preferredSource', preferredSource)
          ..add('remSeconds', remSeconds)
          ..add('sleepEfficiencyPct', sleepEfficiencyPct)
          ..add('stageCoveragePct', stageCoveragePct)
          ..add('timeInBedSeconds', timeInBedSeconds)
          ..add('totalSleepSeconds', totalSleepSeconds)
          ..add('unspecifiedSeconds', unspecifiedSeconds))
        .toString();
  }
}

class HealthNightDetailReadBuilder
    implements Builder<HealthNightDetailRead, HealthNightDetailReadBuilder> {
  _$HealthNightDetailRead? _$v;

  num? _avgRr;
  num? get avgRr => _$this._avgRr;
  set avgRr(num? avgRr) => _$this._avgRr = avgRr;

  num? _avgSpo2Pct;
  num? get avgSpo2Pct => _$this._avgSpo2Pct;
  set avgSpo2Pct(num? avgSpo2Pct) => _$this._avgSpo2Pct = avgSpo2Pct;

  num? _awakeSeconds;
  num? get awakeSeconds => _$this._awakeSeconds;
  set awakeSeconds(num? awakeSeconds) => _$this._awakeSeconds = awakeSeconds;

  num? _breathingDisturbances;
  num? get breathingDisturbances => _$this._breathingDisturbances;
  set breathingDisturbances(num? breathingDisturbances) =>
      _$this._breathingDisturbances = breathingDisturbances;

  DateTime? _computedAt;
  DateTime? get computedAt => _$this._computedAt;
  set computedAt(DateTime? computedAt) => _$this._computedAt = computedAt;

  num? _coreSeconds;
  num? get coreSeconds => _$this._coreSeconds;
  set coreSeconds(num? coreSeconds) => _$this._coreSeconds = coreSeconds;

  num? _deepSeconds;
  num? get deepSeconds => _$this._deepSeconds;
  set deepSeconds(num? deepSeconds) => _$this._deepSeconds = deepSeconds;

  num? _minSpo2Pct;
  num? get minSpo2Pct => _$this._minSpo2Pct;
  set minSpo2Pct(num? minSpo2Pct) => _$this._minSpo2Pct = minSpo2Pct;

  Date? _nightDate;
  Date? get nightDate => _$this._nightDate;
  set nightDate(Date? nightDate) => _$this._nightDate = nightDate;

  String? _preferredSource;
  String? get preferredSource => _$this._preferredSource;
  set preferredSource(String? preferredSource) =>
      _$this._preferredSource = preferredSource;

  num? _remSeconds;
  num? get remSeconds => _$this._remSeconds;
  set remSeconds(num? remSeconds) => _$this._remSeconds = remSeconds;

  num? _sleepEfficiencyPct;
  num? get sleepEfficiencyPct => _$this._sleepEfficiencyPct;
  set sleepEfficiencyPct(num? sleepEfficiencyPct) =>
      _$this._sleepEfficiencyPct = sleepEfficiencyPct;

  num? _stageCoveragePct;
  num? get stageCoveragePct => _$this._stageCoveragePct;
  set stageCoveragePct(num? stageCoveragePct) =>
      _$this._stageCoveragePct = stageCoveragePct;

  num? _timeInBedSeconds;
  num? get timeInBedSeconds => _$this._timeInBedSeconds;
  set timeInBedSeconds(num? timeInBedSeconds) =>
      _$this._timeInBedSeconds = timeInBedSeconds;

  num? _totalSleepSeconds;
  num? get totalSleepSeconds => _$this._totalSleepSeconds;
  set totalSleepSeconds(num? totalSleepSeconds) =>
      _$this._totalSleepSeconds = totalSleepSeconds;

  num? _unspecifiedSeconds;
  num? get unspecifiedSeconds => _$this._unspecifiedSeconds;
  set unspecifiedSeconds(num? unspecifiedSeconds) =>
      _$this._unspecifiedSeconds = unspecifiedSeconds;

  HealthNightDetailReadBuilder() {
    HealthNightDetailRead._defaults(this);
  }

  HealthNightDetailReadBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _avgRr = $v.avgRr;
      _avgSpo2Pct = $v.avgSpo2Pct;
      _awakeSeconds = $v.awakeSeconds;
      _breathingDisturbances = $v.breathingDisturbances;
      _computedAt = $v.computedAt;
      _coreSeconds = $v.coreSeconds;
      _deepSeconds = $v.deepSeconds;
      _minSpo2Pct = $v.minSpo2Pct;
      _nightDate = $v.nightDate;
      _preferredSource = $v.preferredSource;
      _remSeconds = $v.remSeconds;
      _sleepEfficiencyPct = $v.sleepEfficiencyPct;
      _stageCoveragePct = $v.stageCoveragePct;
      _timeInBedSeconds = $v.timeInBedSeconds;
      _totalSleepSeconds = $v.totalSleepSeconds;
      _unspecifiedSeconds = $v.unspecifiedSeconds;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthNightDetailRead other) {
    _$v = other as _$HealthNightDetailRead;
  }

  @override
  void update(void Function(HealthNightDetailReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthNightDetailRead build() => _build();

  _$HealthNightDetailRead _build() {
    final _$result = _$v ??
        _$HealthNightDetailRead._(
          avgRr: avgRr,
          avgSpo2Pct: avgSpo2Pct,
          awakeSeconds: awakeSeconds,
          breathingDisturbances: breathingDisturbances,
          computedAt: BuiltValueNullFieldError.checkNotNull(
              computedAt, r'HealthNightDetailRead', 'computedAt'),
          coreSeconds: coreSeconds,
          deepSeconds: deepSeconds,
          minSpo2Pct: minSpo2Pct,
          nightDate: BuiltValueNullFieldError.checkNotNull(
              nightDate, r'HealthNightDetailRead', 'nightDate'),
          preferredSource: preferredSource,
          remSeconds: remSeconds,
          sleepEfficiencyPct: sleepEfficiencyPct,
          stageCoveragePct: stageCoveragePct,
          timeInBedSeconds: timeInBedSeconds,
          totalSleepSeconds: totalSleepSeconds,
          unspecifiedSeconds: unspecifiedSeconds,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
