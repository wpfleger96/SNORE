// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'period_statistics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PeriodStatistics extends PeriodStatistics {
  @override
  final num? avgAhi;
  @override
  final num? avgBedtimeHours;
  @override
  final num? avgCai;
  @override
  final num? avgHi;
  @override
  final num? avgHoursPerDay;
  @override
  final num? avgLeak;
  @override
  final num? avgOai;
  @override
  final num? avgPressure;
  @override
  final num? avgRera;
  @override
  final num? avgSleepEfficiencyPct;
  @override
  final num? avgSpo2;
  @override
  final num? avgTidalVolumeMl;
  @override
  final num? avgTimeInApneaMinutes;
  @override
  final num? avgTotalSleepHours;
  @override
  final num? avgUai;
  @override
  final num? avgWakeTimeHours;
  @override
  final num? compliancePct;
  @override
  final int? daysCompliant;
  @override
  final int? daysInPeriod;
  @override
  final int? daysUsed;
  @override
  final num? deviceFlg95th;
  @override
  final num? medianAhi;
  @override
  final num? minSpo2;
  @override
  final Date periodEnd;
  @override
  final Date periodStart;
  @override
  final String periodType;
  @override
  final num? snore95th;

  factory _$PeriodStatistics(
          [void Function(PeriodStatisticsBuilder)? updates]) =>
      (PeriodStatisticsBuilder()..update(updates))._build();

  _$PeriodStatistics._(
      {this.avgAhi,
      this.avgBedtimeHours,
      this.avgCai,
      this.avgHi,
      this.avgHoursPerDay,
      this.avgLeak,
      this.avgOai,
      this.avgPressure,
      this.avgRera,
      this.avgSleepEfficiencyPct,
      this.avgSpo2,
      this.avgTidalVolumeMl,
      this.avgTimeInApneaMinutes,
      this.avgTotalSleepHours,
      this.avgUai,
      this.avgWakeTimeHours,
      this.compliancePct,
      this.daysCompliant,
      this.daysInPeriod,
      this.daysUsed,
      this.deviceFlg95th,
      this.medianAhi,
      this.minSpo2,
      required this.periodEnd,
      required this.periodStart,
      required this.periodType,
      this.snore95th})
      : super._();
  @override
  PeriodStatistics rebuild(void Function(PeriodStatisticsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PeriodStatisticsBuilder toBuilder() =>
      PeriodStatisticsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PeriodStatistics &&
        avgAhi == other.avgAhi &&
        avgBedtimeHours == other.avgBedtimeHours &&
        avgCai == other.avgCai &&
        avgHi == other.avgHi &&
        avgHoursPerDay == other.avgHoursPerDay &&
        avgLeak == other.avgLeak &&
        avgOai == other.avgOai &&
        avgPressure == other.avgPressure &&
        avgRera == other.avgRera &&
        avgSleepEfficiencyPct == other.avgSleepEfficiencyPct &&
        avgSpo2 == other.avgSpo2 &&
        avgTidalVolumeMl == other.avgTidalVolumeMl &&
        avgTimeInApneaMinutes == other.avgTimeInApneaMinutes &&
        avgTotalSleepHours == other.avgTotalSleepHours &&
        avgUai == other.avgUai &&
        avgWakeTimeHours == other.avgWakeTimeHours &&
        compliancePct == other.compliancePct &&
        daysCompliant == other.daysCompliant &&
        daysInPeriod == other.daysInPeriod &&
        daysUsed == other.daysUsed &&
        deviceFlg95th == other.deviceFlg95th &&
        medianAhi == other.medianAhi &&
        minSpo2 == other.minSpo2 &&
        periodEnd == other.periodEnd &&
        periodStart == other.periodStart &&
        periodType == other.periodType &&
        snore95th == other.snore95th;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, avgAhi.hashCode);
    _$hash = $jc(_$hash, avgBedtimeHours.hashCode);
    _$hash = $jc(_$hash, avgCai.hashCode);
    _$hash = $jc(_$hash, avgHi.hashCode);
    _$hash = $jc(_$hash, avgHoursPerDay.hashCode);
    _$hash = $jc(_$hash, avgLeak.hashCode);
    _$hash = $jc(_$hash, avgOai.hashCode);
    _$hash = $jc(_$hash, avgPressure.hashCode);
    _$hash = $jc(_$hash, avgRera.hashCode);
    _$hash = $jc(_$hash, avgSleepEfficiencyPct.hashCode);
    _$hash = $jc(_$hash, avgSpo2.hashCode);
    _$hash = $jc(_$hash, avgTidalVolumeMl.hashCode);
    _$hash = $jc(_$hash, avgTimeInApneaMinutes.hashCode);
    _$hash = $jc(_$hash, avgTotalSleepHours.hashCode);
    _$hash = $jc(_$hash, avgUai.hashCode);
    _$hash = $jc(_$hash, avgWakeTimeHours.hashCode);
    _$hash = $jc(_$hash, compliancePct.hashCode);
    _$hash = $jc(_$hash, daysCompliant.hashCode);
    _$hash = $jc(_$hash, daysInPeriod.hashCode);
    _$hash = $jc(_$hash, daysUsed.hashCode);
    _$hash = $jc(_$hash, deviceFlg95th.hashCode);
    _$hash = $jc(_$hash, medianAhi.hashCode);
    _$hash = $jc(_$hash, minSpo2.hashCode);
    _$hash = $jc(_$hash, periodEnd.hashCode);
    _$hash = $jc(_$hash, periodStart.hashCode);
    _$hash = $jc(_$hash, periodType.hashCode);
    _$hash = $jc(_$hash, snore95th.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PeriodStatistics')
          ..add('avgAhi', avgAhi)
          ..add('avgBedtimeHours', avgBedtimeHours)
          ..add('avgCai', avgCai)
          ..add('avgHi', avgHi)
          ..add('avgHoursPerDay', avgHoursPerDay)
          ..add('avgLeak', avgLeak)
          ..add('avgOai', avgOai)
          ..add('avgPressure', avgPressure)
          ..add('avgRera', avgRera)
          ..add('avgSleepEfficiencyPct', avgSleepEfficiencyPct)
          ..add('avgSpo2', avgSpo2)
          ..add('avgTidalVolumeMl', avgTidalVolumeMl)
          ..add('avgTimeInApneaMinutes', avgTimeInApneaMinutes)
          ..add('avgTotalSleepHours', avgTotalSleepHours)
          ..add('avgUai', avgUai)
          ..add('avgWakeTimeHours', avgWakeTimeHours)
          ..add('compliancePct', compliancePct)
          ..add('daysCompliant', daysCompliant)
          ..add('daysInPeriod', daysInPeriod)
          ..add('daysUsed', daysUsed)
          ..add('deviceFlg95th', deviceFlg95th)
          ..add('medianAhi', medianAhi)
          ..add('minSpo2', minSpo2)
          ..add('periodEnd', periodEnd)
          ..add('periodStart', periodStart)
          ..add('periodType', periodType)
          ..add('snore95th', snore95th))
        .toString();
  }
}

class PeriodStatisticsBuilder
    implements Builder<PeriodStatistics, PeriodStatisticsBuilder> {
  _$PeriodStatistics? _$v;

  num? _avgAhi;
  num? get avgAhi => _$this._avgAhi;
  set avgAhi(num? avgAhi) => _$this._avgAhi = avgAhi;

  num? _avgBedtimeHours;
  num? get avgBedtimeHours => _$this._avgBedtimeHours;
  set avgBedtimeHours(num? avgBedtimeHours) =>
      _$this._avgBedtimeHours = avgBedtimeHours;

  num? _avgCai;
  num? get avgCai => _$this._avgCai;
  set avgCai(num? avgCai) => _$this._avgCai = avgCai;

  num? _avgHi;
  num? get avgHi => _$this._avgHi;
  set avgHi(num? avgHi) => _$this._avgHi = avgHi;

  num? _avgHoursPerDay;
  num? get avgHoursPerDay => _$this._avgHoursPerDay;
  set avgHoursPerDay(num? avgHoursPerDay) =>
      _$this._avgHoursPerDay = avgHoursPerDay;

  num? _avgLeak;
  num? get avgLeak => _$this._avgLeak;
  set avgLeak(num? avgLeak) => _$this._avgLeak = avgLeak;

  num? _avgOai;
  num? get avgOai => _$this._avgOai;
  set avgOai(num? avgOai) => _$this._avgOai = avgOai;

  num? _avgPressure;
  num? get avgPressure => _$this._avgPressure;
  set avgPressure(num? avgPressure) => _$this._avgPressure = avgPressure;

  num? _avgRera;
  num? get avgRera => _$this._avgRera;
  set avgRera(num? avgRera) => _$this._avgRera = avgRera;

  num? _avgSleepEfficiencyPct;
  num? get avgSleepEfficiencyPct => _$this._avgSleepEfficiencyPct;
  set avgSleepEfficiencyPct(num? avgSleepEfficiencyPct) =>
      _$this._avgSleepEfficiencyPct = avgSleepEfficiencyPct;

  num? _avgSpo2;
  num? get avgSpo2 => _$this._avgSpo2;
  set avgSpo2(num? avgSpo2) => _$this._avgSpo2 = avgSpo2;

  num? _avgTidalVolumeMl;
  num? get avgTidalVolumeMl => _$this._avgTidalVolumeMl;
  set avgTidalVolumeMl(num? avgTidalVolumeMl) =>
      _$this._avgTidalVolumeMl = avgTidalVolumeMl;

  num? _avgTimeInApneaMinutes;
  num? get avgTimeInApneaMinutes => _$this._avgTimeInApneaMinutes;
  set avgTimeInApneaMinutes(num? avgTimeInApneaMinutes) =>
      _$this._avgTimeInApneaMinutes = avgTimeInApneaMinutes;

  num? _avgTotalSleepHours;
  num? get avgTotalSleepHours => _$this._avgTotalSleepHours;
  set avgTotalSleepHours(num? avgTotalSleepHours) =>
      _$this._avgTotalSleepHours = avgTotalSleepHours;

  num? _avgUai;
  num? get avgUai => _$this._avgUai;
  set avgUai(num? avgUai) => _$this._avgUai = avgUai;

  num? _avgWakeTimeHours;
  num? get avgWakeTimeHours => _$this._avgWakeTimeHours;
  set avgWakeTimeHours(num? avgWakeTimeHours) =>
      _$this._avgWakeTimeHours = avgWakeTimeHours;

  num? _compliancePct;
  num? get compliancePct => _$this._compliancePct;
  set compliancePct(num? compliancePct) =>
      _$this._compliancePct = compliancePct;

  int? _daysCompliant;
  int? get daysCompliant => _$this._daysCompliant;
  set daysCompliant(int? daysCompliant) =>
      _$this._daysCompliant = daysCompliant;

  int? _daysInPeriod;
  int? get daysInPeriod => _$this._daysInPeriod;
  set daysInPeriod(int? daysInPeriod) => _$this._daysInPeriod = daysInPeriod;

  int? _daysUsed;
  int? get daysUsed => _$this._daysUsed;
  set daysUsed(int? daysUsed) => _$this._daysUsed = daysUsed;

  num? _deviceFlg95th;
  num? get deviceFlg95th => _$this._deviceFlg95th;
  set deviceFlg95th(num? deviceFlg95th) =>
      _$this._deviceFlg95th = deviceFlg95th;

  num? _medianAhi;
  num? get medianAhi => _$this._medianAhi;
  set medianAhi(num? medianAhi) => _$this._medianAhi = medianAhi;

  num? _minSpo2;
  num? get minSpo2 => _$this._minSpo2;
  set minSpo2(num? minSpo2) => _$this._minSpo2 = minSpo2;

  Date? _periodEnd;
  Date? get periodEnd => _$this._periodEnd;
  set periodEnd(Date? periodEnd) => _$this._periodEnd = periodEnd;

  Date? _periodStart;
  Date? get periodStart => _$this._periodStart;
  set periodStart(Date? periodStart) => _$this._periodStart = periodStart;

  String? _periodType;
  String? get periodType => _$this._periodType;
  set periodType(String? periodType) => _$this._periodType = periodType;

  num? _snore95th;
  num? get snore95th => _$this._snore95th;
  set snore95th(num? snore95th) => _$this._snore95th = snore95th;

  PeriodStatisticsBuilder() {
    PeriodStatistics._defaults(this);
  }

  PeriodStatisticsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _avgAhi = $v.avgAhi;
      _avgBedtimeHours = $v.avgBedtimeHours;
      _avgCai = $v.avgCai;
      _avgHi = $v.avgHi;
      _avgHoursPerDay = $v.avgHoursPerDay;
      _avgLeak = $v.avgLeak;
      _avgOai = $v.avgOai;
      _avgPressure = $v.avgPressure;
      _avgRera = $v.avgRera;
      _avgSleepEfficiencyPct = $v.avgSleepEfficiencyPct;
      _avgSpo2 = $v.avgSpo2;
      _avgTidalVolumeMl = $v.avgTidalVolumeMl;
      _avgTimeInApneaMinutes = $v.avgTimeInApneaMinutes;
      _avgTotalSleepHours = $v.avgTotalSleepHours;
      _avgUai = $v.avgUai;
      _avgWakeTimeHours = $v.avgWakeTimeHours;
      _compliancePct = $v.compliancePct;
      _daysCompliant = $v.daysCompliant;
      _daysInPeriod = $v.daysInPeriod;
      _daysUsed = $v.daysUsed;
      _deviceFlg95th = $v.deviceFlg95th;
      _medianAhi = $v.medianAhi;
      _minSpo2 = $v.minSpo2;
      _periodEnd = $v.periodEnd;
      _periodStart = $v.periodStart;
      _periodType = $v.periodType;
      _snore95th = $v.snore95th;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PeriodStatistics other) {
    _$v = other as _$PeriodStatistics;
  }

  @override
  void update(void Function(PeriodStatisticsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PeriodStatistics build() => _build();

  _$PeriodStatistics _build() {
    final _$result = _$v ??
        _$PeriodStatistics._(
          avgAhi: avgAhi,
          avgBedtimeHours: avgBedtimeHours,
          avgCai: avgCai,
          avgHi: avgHi,
          avgHoursPerDay: avgHoursPerDay,
          avgLeak: avgLeak,
          avgOai: avgOai,
          avgPressure: avgPressure,
          avgRera: avgRera,
          avgSleepEfficiencyPct: avgSleepEfficiencyPct,
          avgSpo2: avgSpo2,
          avgTidalVolumeMl: avgTidalVolumeMl,
          avgTimeInApneaMinutes: avgTimeInApneaMinutes,
          avgTotalSleepHours: avgTotalSleepHours,
          avgUai: avgUai,
          avgWakeTimeHours: avgWakeTimeHours,
          compliancePct: compliancePct,
          daysCompliant: daysCompliant,
          daysInPeriod: daysInPeriod,
          daysUsed: daysUsed,
          deviceFlg95th: deviceFlg95th,
          medianAhi: medianAhi,
          minSpo2: minSpo2,
          periodEnd: BuiltValueNullFieldError.checkNotNull(
              periodEnd, r'PeriodStatistics', 'periodEnd'),
          periodStart: BuiltValueNullFieldError.checkNotNull(
              periodStart, r'PeriodStatistics', 'periodStart'),
          periodType: BuiltValueNullFieldError.checkNotNull(
              periodType, r'PeriodStatistics', 'periodType'),
          snore95th: snore95th,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
