// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_night_summary_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthNightSummaryRead extends HealthNightSummaryRead {
  @override
  final num? awakeSeconds;
  @override
  final DateTime computedAt;
  @override
  final num? coreSeconds;
  @override
  final num? deepSeconds;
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

  factory _$HealthNightSummaryRead(
          [void Function(HealthNightSummaryReadBuilder)? updates]) =>
      (HealthNightSummaryReadBuilder()..update(updates))._build();

  _$HealthNightSummaryRead._(
      {this.awakeSeconds,
      required this.computedAt,
      this.coreSeconds,
      this.deepSeconds,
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
  HealthNightSummaryRead rebuild(
          void Function(HealthNightSummaryReadBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthNightSummaryReadBuilder toBuilder() =>
      HealthNightSummaryReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthNightSummaryRead &&
        awakeSeconds == other.awakeSeconds &&
        computedAt == other.computedAt &&
        coreSeconds == other.coreSeconds &&
        deepSeconds == other.deepSeconds &&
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
    _$hash = $jc(_$hash, awakeSeconds.hashCode);
    _$hash = $jc(_$hash, computedAt.hashCode);
    _$hash = $jc(_$hash, coreSeconds.hashCode);
    _$hash = $jc(_$hash, deepSeconds.hashCode);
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
    return (newBuiltValueToStringHelper(r'HealthNightSummaryRead')
          ..add('awakeSeconds', awakeSeconds)
          ..add('computedAt', computedAt)
          ..add('coreSeconds', coreSeconds)
          ..add('deepSeconds', deepSeconds)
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

class HealthNightSummaryReadBuilder
    implements Builder<HealthNightSummaryRead, HealthNightSummaryReadBuilder> {
  _$HealthNightSummaryRead? _$v;

  num? _awakeSeconds;
  num? get awakeSeconds => _$this._awakeSeconds;
  set awakeSeconds(num? awakeSeconds) => _$this._awakeSeconds = awakeSeconds;

  DateTime? _computedAt;
  DateTime? get computedAt => _$this._computedAt;
  set computedAt(DateTime? computedAt) => _$this._computedAt = computedAt;

  num? _coreSeconds;
  num? get coreSeconds => _$this._coreSeconds;
  set coreSeconds(num? coreSeconds) => _$this._coreSeconds = coreSeconds;

  num? _deepSeconds;
  num? get deepSeconds => _$this._deepSeconds;
  set deepSeconds(num? deepSeconds) => _$this._deepSeconds = deepSeconds;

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

  HealthNightSummaryReadBuilder() {
    HealthNightSummaryRead._defaults(this);
  }

  HealthNightSummaryReadBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _awakeSeconds = $v.awakeSeconds;
      _computedAt = $v.computedAt;
      _coreSeconds = $v.coreSeconds;
      _deepSeconds = $v.deepSeconds;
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
  void replace(HealthNightSummaryRead other) {
    _$v = other as _$HealthNightSummaryRead;
  }

  @override
  void update(void Function(HealthNightSummaryReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthNightSummaryRead build() => _build();

  _$HealthNightSummaryRead _build() {
    final _$result = _$v ??
        _$HealthNightSummaryRead._(
          awakeSeconds: awakeSeconds,
          computedAt: BuiltValueNullFieldError.checkNotNull(
              computedAt, r'HealthNightSummaryRead', 'computedAt'),
          coreSeconds: coreSeconds,
          deepSeconds: deepSeconds,
          nightDate: BuiltValueNullFieldError.checkNotNull(
              nightDate, r'HealthNightSummaryRead', 'nightDate'),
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
