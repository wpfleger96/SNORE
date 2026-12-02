// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'breath_trends_aggregate_metrics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$BreathTrendsAggregateMetrics extends BreathTrendsAggregateMetrics {
  @override
  final ChannelAggregateMetrics ieRatio;
  @override
  final ChannelAggregateMetrics rr;
  @override
  final int sessionsCompared;
  @override
  final int sessionsSkippedNoAnalysis;
  @override
  final int sessionsSkippedNoValidBreaths;
  @override
  final ChannelAggregateMetrics ti;
  @override
  final int totalSessions;
  @override
  final ChannelAggregateMetrics tv;

  factory _$BreathTrendsAggregateMetrics(
          [void Function(BreathTrendsAggregateMetricsBuilder)? updates]) =>
      (BreathTrendsAggregateMetricsBuilder()..update(updates))._build();

  _$BreathTrendsAggregateMetrics._(
      {required this.ieRatio,
      required this.rr,
      required this.sessionsCompared,
      required this.sessionsSkippedNoAnalysis,
      required this.sessionsSkippedNoValidBreaths,
      required this.ti,
      required this.totalSessions,
      required this.tv})
      : super._();
  @override
  BreathTrendsAggregateMetrics rebuild(
          void Function(BreathTrendsAggregateMetricsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BreathTrendsAggregateMetricsBuilder toBuilder() =>
      BreathTrendsAggregateMetricsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BreathTrendsAggregateMetrics &&
        ieRatio == other.ieRatio &&
        rr == other.rr &&
        sessionsCompared == other.sessionsCompared &&
        sessionsSkippedNoAnalysis == other.sessionsSkippedNoAnalysis &&
        sessionsSkippedNoValidBreaths == other.sessionsSkippedNoValidBreaths &&
        ti == other.ti &&
        totalSessions == other.totalSessions &&
        tv == other.tv;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ieRatio.hashCode);
    _$hash = $jc(_$hash, rr.hashCode);
    _$hash = $jc(_$hash, sessionsCompared.hashCode);
    _$hash = $jc(_$hash, sessionsSkippedNoAnalysis.hashCode);
    _$hash = $jc(_$hash, sessionsSkippedNoValidBreaths.hashCode);
    _$hash = $jc(_$hash, ti.hashCode);
    _$hash = $jc(_$hash, totalSessions.hashCode);
    _$hash = $jc(_$hash, tv.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'BreathTrendsAggregateMetrics')
          ..add('ieRatio', ieRatio)
          ..add('rr', rr)
          ..add('sessionsCompared', sessionsCompared)
          ..add('sessionsSkippedNoAnalysis', sessionsSkippedNoAnalysis)
          ..add('sessionsSkippedNoValidBreaths', sessionsSkippedNoValidBreaths)
          ..add('ti', ti)
          ..add('totalSessions', totalSessions)
          ..add('tv', tv))
        .toString();
  }
}

class BreathTrendsAggregateMetricsBuilder
    implements
        Builder<BreathTrendsAggregateMetrics,
            BreathTrendsAggregateMetricsBuilder> {
  _$BreathTrendsAggregateMetrics? _$v;

  ChannelAggregateMetricsBuilder? _ieRatio;
  ChannelAggregateMetricsBuilder get ieRatio =>
      _$this._ieRatio ??= ChannelAggregateMetricsBuilder();
  set ieRatio(ChannelAggregateMetricsBuilder? ieRatio) =>
      _$this._ieRatio = ieRatio;

  ChannelAggregateMetricsBuilder? _rr;
  ChannelAggregateMetricsBuilder get rr =>
      _$this._rr ??= ChannelAggregateMetricsBuilder();
  set rr(ChannelAggregateMetricsBuilder? rr) => _$this._rr = rr;

  int? _sessionsCompared;
  int? get sessionsCompared => _$this._sessionsCompared;
  set sessionsCompared(int? sessionsCompared) =>
      _$this._sessionsCompared = sessionsCompared;

  int? _sessionsSkippedNoAnalysis;
  int? get sessionsSkippedNoAnalysis => _$this._sessionsSkippedNoAnalysis;
  set sessionsSkippedNoAnalysis(int? sessionsSkippedNoAnalysis) =>
      _$this._sessionsSkippedNoAnalysis = sessionsSkippedNoAnalysis;

  int? _sessionsSkippedNoValidBreaths;
  int? get sessionsSkippedNoValidBreaths =>
      _$this._sessionsSkippedNoValidBreaths;
  set sessionsSkippedNoValidBreaths(int? sessionsSkippedNoValidBreaths) =>
      _$this._sessionsSkippedNoValidBreaths = sessionsSkippedNoValidBreaths;

  ChannelAggregateMetricsBuilder? _ti;
  ChannelAggregateMetricsBuilder get ti =>
      _$this._ti ??= ChannelAggregateMetricsBuilder();
  set ti(ChannelAggregateMetricsBuilder? ti) => _$this._ti = ti;

  int? _totalSessions;
  int? get totalSessions => _$this._totalSessions;
  set totalSessions(int? totalSessions) =>
      _$this._totalSessions = totalSessions;

  ChannelAggregateMetricsBuilder? _tv;
  ChannelAggregateMetricsBuilder get tv =>
      _$this._tv ??= ChannelAggregateMetricsBuilder();
  set tv(ChannelAggregateMetricsBuilder? tv) => _$this._tv = tv;

  BreathTrendsAggregateMetricsBuilder() {
    BreathTrendsAggregateMetrics._defaults(this);
  }

  BreathTrendsAggregateMetricsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ieRatio = $v.ieRatio.toBuilder();
      _rr = $v.rr.toBuilder();
      _sessionsCompared = $v.sessionsCompared;
      _sessionsSkippedNoAnalysis = $v.sessionsSkippedNoAnalysis;
      _sessionsSkippedNoValidBreaths = $v.sessionsSkippedNoValidBreaths;
      _ti = $v.ti.toBuilder();
      _totalSessions = $v.totalSessions;
      _tv = $v.tv.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BreathTrendsAggregateMetrics other) {
    _$v = other as _$BreathTrendsAggregateMetrics;
  }

  @override
  void update(void Function(BreathTrendsAggregateMetricsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BreathTrendsAggregateMetrics build() => _build();

  _$BreathTrendsAggregateMetrics _build() {
    _$BreathTrendsAggregateMetrics _$result;
    try {
      _$result = _$v ??
          _$BreathTrendsAggregateMetrics._(
            ieRatio: ieRatio.build(),
            rr: rr.build(),
            sessionsCompared: BuiltValueNullFieldError.checkNotNull(
                sessionsCompared,
                r'BreathTrendsAggregateMetrics',
                'sessionsCompared'),
            sessionsSkippedNoAnalysis: BuiltValueNullFieldError.checkNotNull(
                sessionsSkippedNoAnalysis,
                r'BreathTrendsAggregateMetrics',
                'sessionsSkippedNoAnalysis'),
            sessionsSkippedNoValidBreaths:
                BuiltValueNullFieldError.checkNotNull(
                    sessionsSkippedNoValidBreaths,
                    r'BreathTrendsAggregateMetrics',
                    'sessionsSkippedNoValidBreaths'),
            ti: ti.build(),
            totalSessions: BuiltValueNullFieldError.checkNotNull(totalSessions,
                r'BreathTrendsAggregateMetrics', 'totalSessions'),
            tv: tv.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'ieRatio';
        ieRatio.build();
        _$failedField = 'rr';
        rr.build();

        _$failedField = 'ti';
        ti.build();

        _$failedField = 'tv';
        tv.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'BreathTrendsAggregateMetrics', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
