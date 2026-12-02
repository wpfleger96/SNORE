// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'therapy_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TherapySummary extends TherapySummary {
  @override
  final num? avgAhi;
  @override
  final num? avgEpap;
  @override
  final num avgHours;
  @override
  final num? avgLeak;
  @override
  final num? avgMinuteVentilation;
  @override
  final num? avgPressure;
  @override
  final num? avgPulse;
  @override
  final num? avgRei;
  @override
  final num? avgRespiratoryRate;
  @override
  final num? avgSpo2;
  @override
  final num? avgTidalVolume;
  @override
  final num? compliancePct;
  @override
  final int? daysCompliant;
  @override
  final int daysSinceLast;
  @override
  final int daysWithData;
  @override
  final BuiltList<EventTypeCount>? eventCounts;
  @override
  final Date firstDate;
  @override
  final Date lastDate;
  @override
  final num? maxPressure;
  @override
  final num? minPressure;
  @override
  final num? minSpo2;
  @override
  final num totalHours;
  @override
  final int? totalSpo2TimeBelow90;

  factory _$TherapySummary([void Function(TherapySummaryBuilder)? updates]) =>
      (TherapySummaryBuilder()..update(updates))._build();

  _$TherapySummary._(
      {this.avgAhi,
      this.avgEpap,
      required this.avgHours,
      this.avgLeak,
      this.avgMinuteVentilation,
      this.avgPressure,
      this.avgPulse,
      this.avgRei,
      this.avgRespiratoryRate,
      this.avgSpo2,
      this.avgTidalVolume,
      this.compliancePct,
      this.daysCompliant,
      required this.daysSinceLast,
      required this.daysWithData,
      this.eventCounts,
      required this.firstDate,
      required this.lastDate,
      this.maxPressure,
      this.minPressure,
      this.minSpo2,
      required this.totalHours,
      this.totalSpo2TimeBelow90})
      : super._();
  @override
  TherapySummary rebuild(void Function(TherapySummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TherapySummaryBuilder toBuilder() => TherapySummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TherapySummary &&
        avgAhi == other.avgAhi &&
        avgEpap == other.avgEpap &&
        avgHours == other.avgHours &&
        avgLeak == other.avgLeak &&
        avgMinuteVentilation == other.avgMinuteVentilation &&
        avgPressure == other.avgPressure &&
        avgPulse == other.avgPulse &&
        avgRei == other.avgRei &&
        avgRespiratoryRate == other.avgRespiratoryRate &&
        avgSpo2 == other.avgSpo2 &&
        avgTidalVolume == other.avgTidalVolume &&
        compliancePct == other.compliancePct &&
        daysCompliant == other.daysCompliant &&
        daysSinceLast == other.daysSinceLast &&
        daysWithData == other.daysWithData &&
        eventCounts == other.eventCounts &&
        firstDate == other.firstDate &&
        lastDate == other.lastDate &&
        maxPressure == other.maxPressure &&
        minPressure == other.minPressure &&
        minSpo2 == other.minSpo2 &&
        totalHours == other.totalHours &&
        totalSpo2TimeBelow90 == other.totalSpo2TimeBelow90;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, avgAhi.hashCode);
    _$hash = $jc(_$hash, avgEpap.hashCode);
    _$hash = $jc(_$hash, avgHours.hashCode);
    _$hash = $jc(_$hash, avgLeak.hashCode);
    _$hash = $jc(_$hash, avgMinuteVentilation.hashCode);
    _$hash = $jc(_$hash, avgPressure.hashCode);
    _$hash = $jc(_$hash, avgPulse.hashCode);
    _$hash = $jc(_$hash, avgRei.hashCode);
    _$hash = $jc(_$hash, avgRespiratoryRate.hashCode);
    _$hash = $jc(_$hash, avgSpo2.hashCode);
    _$hash = $jc(_$hash, avgTidalVolume.hashCode);
    _$hash = $jc(_$hash, compliancePct.hashCode);
    _$hash = $jc(_$hash, daysCompliant.hashCode);
    _$hash = $jc(_$hash, daysSinceLast.hashCode);
    _$hash = $jc(_$hash, daysWithData.hashCode);
    _$hash = $jc(_$hash, eventCounts.hashCode);
    _$hash = $jc(_$hash, firstDate.hashCode);
    _$hash = $jc(_$hash, lastDate.hashCode);
    _$hash = $jc(_$hash, maxPressure.hashCode);
    _$hash = $jc(_$hash, minPressure.hashCode);
    _$hash = $jc(_$hash, minSpo2.hashCode);
    _$hash = $jc(_$hash, totalHours.hashCode);
    _$hash = $jc(_$hash, totalSpo2TimeBelow90.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TherapySummary')
          ..add('avgAhi', avgAhi)
          ..add('avgEpap', avgEpap)
          ..add('avgHours', avgHours)
          ..add('avgLeak', avgLeak)
          ..add('avgMinuteVentilation', avgMinuteVentilation)
          ..add('avgPressure', avgPressure)
          ..add('avgPulse', avgPulse)
          ..add('avgRei', avgRei)
          ..add('avgRespiratoryRate', avgRespiratoryRate)
          ..add('avgSpo2', avgSpo2)
          ..add('avgTidalVolume', avgTidalVolume)
          ..add('compliancePct', compliancePct)
          ..add('daysCompliant', daysCompliant)
          ..add('daysSinceLast', daysSinceLast)
          ..add('daysWithData', daysWithData)
          ..add('eventCounts', eventCounts)
          ..add('firstDate', firstDate)
          ..add('lastDate', lastDate)
          ..add('maxPressure', maxPressure)
          ..add('minPressure', minPressure)
          ..add('minSpo2', minSpo2)
          ..add('totalHours', totalHours)
          ..add('totalSpo2TimeBelow90', totalSpo2TimeBelow90))
        .toString();
  }
}

class TherapySummaryBuilder
    implements Builder<TherapySummary, TherapySummaryBuilder> {
  _$TherapySummary? _$v;

  num? _avgAhi;
  num? get avgAhi => _$this._avgAhi;
  set avgAhi(num? avgAhi) => _$this._avgAhi = avgAhi;

  num? _avgEpap;
  num? get avgEpap => _$this._avgEpap;
  set avgEpap(num? avgEpap) => _$this._avgEpap = avgEpap;

  num? _avgHours;
  num? get avgHours => _$this._avgHours;
  set avgHours(num? avgHours) => _$this._avgHours = avgHours;

  num? _avgLeak;
  num? get avgLeak => _$this._avgLeak;
  set avgLeak(num? avgLeak) => _$this._avgLeak = avgLeak;

  num? _avgMinuteVentilation;
  num? get avgMinuteVentilation => _$this._avgMinuteVentilation;
  set avgMinuteVentilation(num? avgMinuteVentilation) =>
      _$this._avgMinuteVentilation = avgMinuteVentilation;

  num? _avgPressure;
  num? get avgPressure => _$this._avgPressure;
  set avgPressure(num? avgPressure) => _$this._avgPressure = avgPressure;

  num? _avgPulse;
  num? get avgPulse => _$this._avgPulse;
  set avgPulse(num? avgPulse) => _$this._avgPulse = avgPulse;

  num? _avgRei;
  num? get avgRei => _$this._avgRei;
  set avgRei(num? avgRei) => _$this._avgRei = avgRei;

  num? _avgRespiratoryRate;
  num? get avgRespiratoryRate => _$this._avgRespiratoryRate;
  set avgRespiratoryRate(num? avgRespiratoryRate) =>
      _$this._avgRespiratoryRate = avgRespiratoryRate;

  num? _avgSpo2;
  num? get avgSpo2 => _$this._avgSpo2;
  set avgSpo2(num? avgSpo2) => _$this._avgSpo2 = avgSpo2;

  num? _avgTidalVolume;
  num? get avgTidalVolume => _$this._avgTidalVolume;
  set avgTidalVolume(num? avgTidalVolume) =>
      _$this._avgTidalVolume = avgTidalVolume;

  num? _compliancePct;
  num? get compliancePct => _$this._compliancePct;
  set compliancePct(num? compliancePct) =>
      _$this._compliancePct = compliancePct;

  int? _daysCompliant;
  int? get daysCompliant => _$this._daysCompliant;
  set daysCompliant(int? daysCompliant) =>
      _$this._daysCompliant = daysCompliant;

  int? _daysSinceLast;
  int? get daysSinceLast => _$this._daysSinceLast;
  set daysSinceLast(int? daysSinceLast) =>
      _$this._daysSinceLast = daysSinceLast;

  int? _daysWithData;
  int? get daysWithData => _$this._daysWithData;
  set daysWithData(int? daysWithData) => _$this._daysWithData = daysWithData;

  ListBuilder<EventTypeCount>? _eventCounts;
  ListBuilder<EventTypeCount> get eventCounts =>
      _$this._eventCounts ??= ListBuilder<EventTypeCount>();
  set eventCounts(ListBuilder<EventTypeCount>? eventCounts) =>
      _$this._eventCounts = eventCounts;

  Date? _firstDate;
  Date? get firstDate => _$this._firstDate;
  set firstDate(Date? firstDate) => _$this._firstDate = firstDate;

  Date? _lastDate;
  Date? get lastDate => _$this._lastDate;
  set lastDate(Date? lastDate) => _$this._lastDate = lastDate;

  num? _maxPressure;
  num? get maxPressure => _$this._maxPressure;
  set maxPressure(num? maxPressure) => _$this._maxPressure = maxPressure;

  num? _minPressure;
  num? get minPressure => _$this._minPressure;
  set minPressure(num? minPressure) => _$this._minPressure = minPressure;

  num? _minSpo2;
  num? get minSpo2 => _$this._minSpo2;
  set minSpo2(num? minSpo2) => _$this._minSpo2 = minSpo2;

  num? _totalHours;
  num? get totalHours => _$this._totalHours;
  set totalHours(num? totalHours) => _$this._totalHours = totalHours;

  int? _totalSpo2TimeBelow90;
  int? get totalSpo2TimeBelow90 => _$this._totalSpo2TimeBelow90;
  set totalSpo2TimeBelow90(int? totalSpo2TimeBelow90) =>
      _$this._totalSpo2TimeBelow90 = totalSpo2TimeBelow90;

  TherapySummaryBuilder() {
    TherapySummary._defaults(this);
  }

  TherapySummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _avgAhi = $v.avgAhi;
      _avgEpap = $v.avgEpap;
      _avgHours = $v.avgHours;
      _avgLeak = $v.avgLeak;
      _avgMinuteVentilation = $v.avgMinuteVentilation;
      _avgPressure = $v.avgPressure;
      _avgPulse = $v.avgPulse;
      _avgRei = $v.avgRei;
      _avgRespiratoryRate = $v.avgRespiratoryRate;
      _avgSpo2 = $v.avgSpo2;
      _avgTidalVolume = $v.avgTidalVolume;
      _compliancePct = $v.compliancePct;
      _daysCompliant = $v.daysCompliant;
      _daysSinceLast = $v.daysSinceLast;
      _daysWithData = $v.daysWithData;
      _eventCounts = $v.eventCounts?.toBuilder();
      _firstDate = $v.firstDate;
      _lastDate = $v.lastDate;
      _maxPressure = $v.maxPressure;
      _minPressure = $v.minPressure;
      _minSpo2 = $v.minSpo2;
      _totalHours = $v.totalHours;
      _totalSpo2TimeBelow90 = $v.totalSpo2TimeBelow90;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TherapySummary other) {
    _$v = other as _$TherapySummary;
  }

  @override
  void update(void Function(TherapySummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TherapySummary build() => _build();

  _$TherapySummary _build() {
    _$TherapySummary _$result;
    try {
      _$result = _$v ??
          _$TherapySummary._(
            avgAhi: avgAhi,
            avgEpap: avgEpap,
            avgHours: BuiltValueNullFieldError.checkNotNull(
                avgHours, r'TherapySummary', 'avgHours'),
            avgLeak: avgLeak,
            avgMinuteVentilation: avgMinuteVentilation,
            avgPressure: avgPressure,
            avgPulse: avgPulse,
            avgRei: avgRei,
            avgRespiratoryRate: avgRespiratoryRate,
            avgSpo2: avgSpo2,
            avgTidalVolume: avgTidalVolume,
            compliancePct: compliancePct,
            daysCompliant: daysCompliant,
            daysSinceLast: BuiltValueNullFieldError.checkNotNull(
                daysSinceLast, r'TherapySummary', 'daysSinceLast'),
            daysWithData: BuiltValueNullFieldError.checkNotNull(
                daysWithData, r'TherapySummary', 'daysWithData'),
            eventCounts: _eventCounts?.build(),
            firstDate: BuiltValueNullFieldError.checkNotNull(
                firstDate, r'TherapySummary', 'firstDate'),
            lastDate: BuiltValueNullFieldError.checkNotNull(
                lastDate, r'TherapySummary', 'lastDate'),
            maxPressure: maxPressure,
            minPressure: minPressure,
            minSpo2: minSpo2,
            totalHours: BuiltValueNullFieldError.checkNotNull(
                totalHours, r'TherapySummary', 'totalHours'),
            totalSpo2TimeBelow90: totalSpo2TimeBelow90,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'eventCounts';
        _eventCounts?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'TherapySummary', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
