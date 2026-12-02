// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'fl_aggregate_metrics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$FlAggregateMetrics extends FlAggregateMetrics {
  @override
  final num? crossNightSpearmanP;
  @override
  final num? crossNightSpearmanR;
  @override
  final num? meanAucClassT25;
  @override
  final num? meanAucClassT50;
  @override
  final num? meanAucT25;
  @override
  final num? meanAucT50;
  @override
  final num? meanSpearmanClassWeightR;
  @override
  final num? meanSpearmanFlatnessR;
  @override
  final num? meanSpearmanFlatteningR;
  @override
  final int sessionsCompared;
  @override
  final int sessionsSkippedNoAnalysis;
  @override
  final int sessionsSkippedNoFlg;
  @override
  final int sessionsSkippedNoValidBreaths;
  @override
  final int totalSessions;

  factory _$FlAggregateMetrics(
          [void Function(FlAggregateMetricsBuilder)? updates]) =>
      (FlAggregateMetricsBuilder()..update(updates))._build();

  _$FlAggregateMetrics._(
      {this.crossNightSpearmanP,
      this.crossNightSpearmanR,
      this.meanAucClassT25,
      this.meanAucClassT50,
      this.meanAucT25,
      this.meanAucT50,
      this.meanSpearmanClassWeightR,
      this.meanSpearmanFlatnessR,
      this.meanSpearmanFlatteningR,
      required this.sessionsCompared,
      required this.sessionsSkippedNoAnalysis,
      required this.sessionsSkippedNoFlg,
      required this.sessionsSkippedNoValidBreaths,
      required this.totalSessions})
      : super._();
  @override
  FlAggregateMetrics rebuild(
          void Function(FlAggregateMetricsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  FlAggregateMetricsBuilder toBuilder() =>
      FlAggregateMetricsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is FlAggregateMetrics &&
        crossNightSpearmanP == other.crossNightSpearmanP &&
        crossNightSpearmanR == other.crossNightSpearmanR &&
        meanAucClassT25 == other.meanAucClassT25 &&
        meanAucClassT50 == other.meanAucClassT50 &&
        meanAucT25 == other.meanAucT25 &&
        meanAucT50 == other.meanAucT50 &&
        meanSpearmanClassWeightR == other.meanSpearmanClassWeightR &&
        meanSpearmanFlatnessR == other.meanSpearmanFlatnessR &&
        meanSpearmanFlatteningR == other.meanSpearmanFlatteningR &&
        sessionsCompared == other.sessionsCompared &&
        sessionsSkippedNoAnalysis == other.sessionsSkippedNoAnalysis &&
        sessionsSkippedNoFlg == other.sessionsSkippedNoFlg &&
        sessionsSkippedNoValidBreaths == other.sessionsSkippedNoValidBreaths &&
        totalSessions == other.totalSessions;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, crossNightSpearmanP.hashCode);
    _$hash = $jc(_$hash, crossNightSpearmanR.hashCode);
    _$hash = $jc(_$hash, meanAucClassT25.hashCode);
    _$hash = $jc(_$hash, meanAucClassT50.hashCode);
    _$hash = $jc(_$hash, meanAucT25.hashCode);
    _$hash = $jc(_$hash, meanAucT50.hashCode);
    _$hash = $jc(_$hash, meanSpearmanClassWeightR.hashCode);
    _$hash = $jc(_$hash, meanSpearmanFlatnessR.hashCode);
    _$hash = $jc(_$hash, meanSpearmanFlatteningR.hashCode);
    _$hash = $jc(_$hash, sessionsCompared.hashCode);
    _$hash = $jc(_$hash, sessionsSkippedNoAnalysis.hashCode);
    _$hash = $jc(_$hash, sessionsSkippedNoFlg.hashCode);
    _$hash = $jc(_$hash, sessionsSkippedNoValidBreaths.hashCode);
    _$hash = $jc(_$hash, totalSessions.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'FlAggregateMetrics')
          ..add('crossNightSpearmanP', crossNightSpearmanP)
          ..add('crossNightSpearmanR', crossNightSpearmanR)
          ..add('meanAucClassT25', meanAucClassT25)
          ..add('meanAucClassT50', meanAucClassT50)
          ..add('meanAucT25', meanAucT25)
          ..add('meanAucT50', meanAucT50)
          ..add('meanSpearmanClassWeightR', meanSpearmanClassWeightR)
          ..add('meanSpearmanFlatnessR', meanSpearmanFlatnessR)
          ..add('meanSpearmanFlatteningR', meanSpearmanFlatteningR)
          ..add('sessionsCompared', sessionsCompared)
          ..add('sessionsSkippedNoAnalysis', sessionsSkippedNoAnalysis)
          ..add('sessionsSkippedNoFlg', sessionsSkippedNoFlg)
          ..add('sessionsSkippedNoValidBreaths', sessionsSkippedNoValidBreaths)
          ..add('totalSessions', totalSessions))
        .toString();
  }
}

class FlAggregateMetricsBuilder
    implements Builder<FlAggregateMetrics, FlAggregateMetricsBuilder> {
  _$FlAggregateMetrics? _$v;

  num? _crossNightSpearmanP;
  num? get crossNightSpearmanP => _$this._crossNightSpearmanP;
  set crossNightSpearmanP(num? crossNightSpearmanP) =>
      _$this._crossNightSpearmanP = crossNightSpearmanP;

  num? _crossNightSpearmanR;
  num? get crossNightSpearmanR => _$this._crossNightSpearmanR;
  set crossNightSpearmanR(num? crossNightSpearmanR) =>
      _$this._crossNightSpearmanR = crossNightSpearmanR;

  num? _meanAucClassT25;
  num? get meanAucClassT25 => _$this._meanAucClassT25;
  set meanAucClassT25(num? meanAucClassT25) =>
      _$this._meanAucClassT25 = meanAucClassT25;

  num? _meanAucClassT50;
  num? get meanAucClassT50 => _$this._meanAucClassT50;
  set meanAucClassT50(num? meanAucClassT50) =>
      _$this._meanAucClassT50 = meanAucClassT50;

  num? _meanAucT25;
  num? get meanAucT25 => _$this._meanAucT25;
  set meanAucT25(num? meanAucT25) => _$this._meanAucT25 = meanAucT25;

  num? _meanAucT50;
  num? get meanAucT50 => _$this._meanAucT50;
  set meanAucT50(num? meanAucT50) => _$this._meanAucT50 = meanAucT50;

  num? _meanSpearmanClassWeightR;
  num? get meanSpearmanClassWeightR => _$this._meanSpearmanClassWeightR;
  set meanSpearmanClassWeightR(num? meanSpearmanClassWeightR) =>
      _$this._meanSpearmanClassWeightR = meanSpearmanClassWeightR;

  num? _meanSpearmanFlatnessR;
  num? get meanSpearmanFlatnessR => _$this._meanSpearmanFlatnessR;
  set meanSpearmanFlatnessR(num? meanSpearmanFlatnessR) =>
      _$this._meanSpearmanFlatnessR = meanSpearmanFlatnessR;

  num? _meanSpearmanFlatteningR;
  num? get meanSpearmanFlatteningR => _$this._meanSpearmanFlatteningR;
  set meanSpearmanFlatteningR(num? meanSpearmanFlatteningR) =>
      _$this._meanSpearmanFlatteningR = meanSpearmanFlatteningR;

  int? _sessionsCompared;
  int? get sessionsCompared => _$this._sessionsCompared;
  set sessionsCompared(int? sessionsCompared) =>
      _$this._sessionsCompared = sessionsCompared;

  int? _sessionsSkippedNoAnalysis;
  int? get sessionsSkippedNoAnalysis => _$this._sessionsSkippedNoAnalysis;
  set sessionsSkippedNoAnalysis(int? sessionsSkippedNoAnalysis) =>
      _$this._sessionsSkippedNoAnalysis = sessionsSkippedNoAnalysis;

  int? _sessionsSkippedNoFlg;
  int? get sessionsSkippedNoFlg => _$this._sessionsSkippedNoFlg;
  set sessionsSkippedNoFlg(int? sessionsSkippedNoFlg) =>
      _$this._sessionsSkippedNoFlg = sessionsSkippedNoFlg;

  int? _sessionsSkippedNoValidBreaths;
  int? get sessionsSkippedNoValidBreaths =>
      _$this._sessionsSkippedNoValidBreaths;
  set sessionsSkippedNoValidBreaths(int? sessionsSkippedNoValidBreaths) =>
      _$this._sessionsSkippedNoValidBreaths = sessionsSkippedNoValidBreaths;

  int? _totalSessions;
  int? get totalSessions => _$this._totalSessions;
  set totalSessions(int? totalSessions) =>
      _$this._totalSessions = totalSessions;

  FlAggregateMetricsBuilder() {
    FlAggregateMetrics._defaults(this);
  }

  FlAggregateMetricsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _crossNightSpearmanP = $v.crossNightSpearmanP;
      _crossNightSpearmanR = $v.crossNightSpearmanR;
      _meanAucClassT25 = $v.meanAucClassT25;
      _meanAucClassT50 = $v.meanAucClassT50;
      _meanAucT25 = $v.meanAucT25;
      _meanAucT50 = $v.meanAucT50;
      _meanSpearmanClassWeightR = $v.meanSpearmanClassWeightR;
      _meanSpearmanFlatnessR = $v.meanSpearmanFlatnessR;
      _meanSpearmanFlatteningR = $v.meanSpearmanFlatteningR;
      _sessionsCompared = $v.sessionsCompared;
      _sessionsSkippedNoAnalysis = $v.sessionsSkippedNoAnalysis;
      _sessionsSkippedNoFlg = $v.sessionsSkippedNoFlg;
      _sessionsSkippedNoValidBreaths = $v.sessionsSkippedNoValidBreaths;
      _totalSessions = $v.totalSessions;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(FlAggregateMetrics other) {
    _$v = other as _$FlAggregateMetrics;
  }

  @override
  void update(void Function(FlAggregateMetricsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  FlAggregateMetrics build() => _build();

  _$FlAggregateMetrics _build() {
    final _$result = _$v ??
        _$FlAggregateMetrics._(
          crossNightSpearmanP: crossNightSpearmanP,
          crossNightSpearmanR: crossNightSpearmanR,
          meanAucClassT25: meanAucClassT25,
          meanAucClassT50: meanAucClassT50,
          meanAucT25: meanAucT25,
          meanAucT50: meanAucT50,
          meanSpearmanClassWeightR: meanSpearmanClassWeightR,
          meanSpearmanFlatnessR: meanSpearmanFlatnessR,
          meanSpearmanFlatteningR: meanSpearmanFlatteningR,
          sessionsCompared: BuiltValueNullFieldError.checkNotNull(
              sessionsCompared, r'FlAggregateMetrics', 'sessionsCompared'),
          sessionsSkippedNoAnalysis: BuiltValueNullFieldError.checkNotNull(
              sessionsSkippedNoAnalysis,
              r'FlAggregateMetrics',
              'sessionsSkippedNoAnalysis'),
          sessionsSkippedNoFlg: BuiltValueNullFieldError.checkNotNull(
              sessionsSkippedNoFlg,
              r'FlAggregateMetrics',
              'sessionsSkippedNoFlg'),
          sessionsSkippedNoValidBreaths: BuiltValueNullFieldError.checkNotNull(
              sessionsSkippedNoValidBreaths,
              r'FlAggregateMetrics',
              'sessionsSkippedNoValidBreaths'),
          totalSessions: BuiltValueNullFieldError.checkNotNull(
              totalSessions, r'FlAggregateMetrics', 'totalSessions'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
