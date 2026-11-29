// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'day_experimental_metrics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DayExperimentalMetrics extends DayExperimentalMetrics {
  @override
  final Date date;
  @override
  final num? flClassGe4Pct;
  @override
  final String? flClassGe4PctReason;
  @override
  final int? reraCount;
  @override
  final String? reraCountReason;
  @override
  final num? reraIndex;
  @override
  final String? reraIndexReason;

  factory _$DayExperimentalMetrics(
          [void Function(DayExperimentalMetricsBuilder)? updates]) =>
      (DayExperimentalMetricsBuilder()..update(updates))._build();

  _$DayExperimentalMetrics._(
      {required this.date,
      this.flClassGe4Pct,
      this.flClassGe4PctReason,
      this.reraCount,
      this.reraCountReason,
      this.reraIndex,
      this.reraIndexReason})
      : super._();
  @override
  DayExperimentalMetrics rebuild(
          void Function(DayExperimentalMetricsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DayExperimentalMetricsBuilder toBuilder() =>
      DayExperimentalMetricsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DayExperimentalMetrics &&
        date == other.date &&
        flClassGe4Pct == other.flClassGe4Pct &&
        flClassGe4PctReason == other.flClassGe4PctReason &&
        reraCount == other.reraCount &&
        reraCountReason == other.reraCountReason &&
        reraIndex == other.reraIndex &&
        reraIndexReason == other.reraIndexReason;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, flClassGe4Pct.hashCode);
    _$hash = $jc(_$hash, flClassGe4PctReason.hashCode);
    _$hash = $jc(_$hash, reraCount.hashCode);
    _$hash = $jc(_$hash, reraCountReason.hashCode);
    _$hash = $jc(_$hash, reraIndex.hashCode);
    _$hash = $jc(_$hash, reraIndexReason.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DayExperimentalMetrics')
          ..add('date', date)
          ..add('flClassGe4Pct', flClassGe4Pct)
          ..add('flClassGe4PctReason', flClassGe4PctReason)
          ..add('reraCount', reraCount)
          ..add('reraCountReason', reraCountReason)
          ..add('reraIndex', reraIndex)
          ..add('reraIndexReason', reraIndexReason))
        .toString();
  }
}

class DayExperimentalMetricsBuilder
    implements Builder<DayExperimentalMetrics, DayExperimentalMetricsBuilder> {
  _$DayExperimentalMetrics? _$v;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  num? _flClassGe4Pct;
  num? get flClassGe4Pct => _$this._flClassGe4Pct;
  set flClassGe4Pct(num? flClassGe4Pct) =>
      _$this._flClassGe4Pct = flClassGe4Pct;

  String? _flClassGe4PctReason;
  String? get flClassGe4PctReason => _$this._flClassGe4PctReason;
  set flClassGe4PctReason(String? flClassGe4PctReason) =>
      _$this._flClassGe4PctReason = flClassGe4PctReason;

  int? _reraCount;
  int? get reraCount => _$this._reraCount;
  set reraCount(int? reraCount) => _$this._reraCount = reraCount;

  String? _reraCountReason;
  String? get reraCountReason => _$this._reraCountReason;
  set reraCountReason(String? reraCountReason) =>
      _$this._reraCountReason = reraCountReason;

  num? _reraIndex;
  num? get reraIndex => _$this._reraIndex;
  set reraIndex(num? reraIndex) => _$this._reraIndex = reraIndex;

  String? _reraIndexReason;
  String? get reraIndexReason => _$this._reraIndexReason;
  set reraIndexReason(String? reraIndexReason) =>
      _$this._reraIndexReason = reraIndexReason;

  DayExperimentalMetricsBuilder() {
    DayExperimentalMetrics._defaults(this);
  }

  DayExperimentalMetricsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _date = $v.date;
      _flClassGe4Pct = $v.flClassGe4Pct;
      _flClassGe4PctReason = $v.flClassGe4PctReason;
      _reraCount = $v.reraCount;
      _reraCountReason = $v.reraCountReason;
      _reraIndex = $v.reraIndex;
      _reraIndexReason = $v.reraIndexReason;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DayExperimentalMetrics other) {
    _$v = other as _$DayExperimentalMetrics;
  }

  @override
  void update(void Function(DayExperimentalMetricsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DayExperimentalMetrics build() => _build();

  _$DayExperimentalMetrics _build() {
    final _$result = _$v ??
        _$DayExperimentalMetrics._(
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'DayExperimentalMetrics', 'date'),
          flClassGe4Pct: flClassGe4Pct,
          flClassGe4PctReason: flClassGe4PctReason,
          reraCount: reraCount,
          reraCountReason: reraCountReason,
          reraIndex: reraIndex,
          reraIndexReason: reraIndexReason,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
