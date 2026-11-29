// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'channel_aggregate_metrics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ChannelAggregateMetrics extends ChannelAggregateMetrics {
  @override
  final num? meanBias;
  @override
  final num? meanMedianAbsError;
  @override
  final num? meanSpearmanR;
  @override
  final int sessionsWithData;

  factory _$ChannelAggregateMetrics(
          [void Function(ChannelAggregateMetricsBuilder)? updates]) =>
      (ChannelAggregateMetricsBuilder()..update(updates))._build();

  _$ChannelAggregateMetrics._(
      {this.meanBias,
      this.meanMedianAbsError,
      this.meanSpearmanR,
      required this.sessionsWithData})
      : super._();
  @override
  ChannelAggregateMetrics rebuild(
          void Function(ChannelAggregateMetricsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ChannelAggregateMetricsBuilder toBuilder() =>
      ChannelAggregateMetricsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ChannelAggregateMetrics &&
        meanBias == other.meanBias &&
        meanMedianAbsError == other.meanMedianAbsError &&
        meanSpearmanR == other.meanSpearmanR &&
        sessionsWithData == other.sessionsWithData;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, meanBias.hashCode);
    _$hash = $jc(_$hash, meanMedianAbsError.hashCode);
    _$hash = $jc(_$hash, meanSpearmanR.hashCode);
    _$hash = $jc(_$hash, sessionsWithData.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ChannelAggregateMetrics')
          ..add('meanBias', meanBias)
          ..add('meanMedianAbsError', meanMedianAbsError)
          ..add('meanSpearmanR', meanSpearmanR)
          ..add('sessionsWithData', sessionsWithData))
        .toString();
  }
}

class ChannelAggregateMetricsBuilder
    implements
        Builder<ChannelAggregateMetrics, ChannelAggregateMetricsBuilder> {
  _$ChannelAggregateMetrics? _$v;

  num? _meanBias;
  num? get meanBias => _$this._meanBias;
  set meanBias(num? meanBias) => _$this._meanBias = meanBias;

  num? _meanMedianAbsError;
  num? get meanMedianAbsError => _$this._meanMedianAbsError;
  set meanMedianAbsError(num? meanMedianAbsError) =>
      _$this._meanMedianAbsError = meanMedianAbsError;

  num? _meanSpearmanR;
  num? get meanSpearmanR => _$this._meanSpearmanR;
  set meanSpearmanR(num? meanSpearmanR) =>
      _$this._meanSpearmanR = meanSpearmanR;

  int? _sessionsWithData;
  int? get sessionsWithData => _$this._sessionsWithData;
  set sessionsWithData(int? sessionsWithData) =>
      _$this._sessionsWithData = sessionsWithData;

  ChannelAggregateMetricsBuilder() {
    ChannelAggregateMetrics._defaults(this);
  }

  ChannelAggregateMetricsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _meanBias = $v.meanBias;
      _meanMedianAbsError = $v.meanMedianAbsError;
      _meanSpearmanR = $v.meanSpearmanR;
      _sessionsWithData = $v.sessionsWithData;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ChannelAggregateMetrics other) {
    _$v = other as _$ChannelAggregateMetrics;
  }

  @override
  void update(void Function(ChannelAggregateMetricsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ChannelAggregateMetrics build() => _build();

  _$ChannelAggregateMetrics _build() {
    final _$result = _$v ??
        _$ChannelAggregateMetrics._(
          meanBias: meanBias,
          meanMedianAbsError: meanMedianAbsError,
          meanSpearmanR: meanSpearmanR,
          sessionsWithData: BuiltValueNullFieldError.checkNotNull(
              sessionsWithData, r'ChannelAggregateMetrics', 'sessionsWithData'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
