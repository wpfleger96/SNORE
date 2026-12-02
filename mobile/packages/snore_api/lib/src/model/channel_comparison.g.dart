// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'channel_comparison.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ChannelComparison extends ChannelComparison {
  @override
  final num? meanBias;
  @override
  final num? medianAbsError;
  @override
  final int? nPairs;
  @override
  final String? skippedReason;
  @override
  final num? spearmanP;
  @override
  final num? spearmanR;

  factory _$ChannelComparison(
          [void Function(ChannelComparisonBuilder)? updates]) =>
      (ChannelComparisonBuilder()..update(updates))._build();

  _$ChannelComparison._(
      {this.meanBias,
      this.medianAbsError,
      this.nPairs,
      this.skippedReason,
      this.spearmanP,
      this.spearmanR})
      : super._();
  @override
  ChannelComparison rebuild(void Function(ChannelComparisonBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ChannelComparisonBuilder toBuilder() =>
      ChannelComparisonBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ChannelComparison &&
        meanBias == other.meanBias &&
        medianAbsError == other.medianAbsError &&
        nPairs == other.nPairs &&
        skippedReason == other.skippedReason &&
        spearmanP == other.spearmanP &&
        spearmanR == other.spearmanR;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, meanBias.hashCode);
    _$hash = $jc(_$hash, medianAbsError.hashCode);
    _$hash = $jc(_$hash, nPairs.hashCode);
    _$hash = $jc(_$hash, skippedReason.hashCode);
    _$hash = $jc(_$hash, spearmanP.hashCode);
    _$hash = $jc(_$hash, spearmanR.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ChannelComparison')
          ..add('meanBias', meanBias)
          ..add('medianAbsError', medianAbsError)
          ..add('nPairs', nPairs)
          ..add('skippedReason', skippedReason)
          ..add('spearmanP', spearmanP)
          ..add('spearmanR', spearmanR))
        .toString();
  }
}

class ChannelComparisonBuilder
    implements Builder<ChannelComparison, ChannelComparisonBuilder> {
  _$ChannelComparison? _$v;

  num? _meanBias;
  num? get meanBias => _$this._meanBias;
  set meanBias(num? meanBias) => _$this._meanBias = meanBias;

  num? _medianAbsError;
  num? get medianAbsError => _$this._medianAbsError;
  set medianAbsError(num? medianAbsError) =>
      _$this._medianAbsError = medianAbsError;

  int? _nPairs;
  int? get nPairs => _$this._nPairs;
  set nPairs(int? nPairs) => _$this._nPairs = nPairs;

  String? _skippedReason;
  String? get skippedReason => _$this._skippedReason;
  set skippedReason(String? skippedReason) =>
      _$this._skippedReason = skippedReason;

  num? _spearmanP;
  num? get spearmanP => _$this._spearmanP;
  set spearmanP(num? spearmanP) => _$this._spearmanP = spearmanP;

  num? _spearmanR;
  num? get spearmanR => _$this._spearmanR;
  set spearmanR(num? spearmanR) => _$this._spearmanR = spearmanR;

  ChannelComparisonBuilder() {
    ChannelComparison._defaults(this);
  }

  ChannelComparisonBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _meanBias = $v.meanBias;
      _medianAbsError = $v.medianAbsError;
      _nPairs = $v.nPairs;
      _skippedReason = $v.skippedReason;
      _spearmanP = $v.spearmanP;
      _spearmanR = $v.spearmanR;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ChannelComparison other) {
    _$v = other as _$ChannelComparison;
  }

  @override
  void update(void Function(ChannelComparisonBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ChannelComparison build() => _build();

  _$ChannelComparison _build() {
    final _$result = _$v ??
        _$ChannelComparison._(
          meanBias: meanBias,
          medianAbsError: medianAbsError,
          nPairs: nPairs,
          skippedReason: skippedReason,
          spearmanP: spearmanP,
          spearmanR: spearmanR,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
