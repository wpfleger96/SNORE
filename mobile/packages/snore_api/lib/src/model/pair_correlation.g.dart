// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'pair_correlation.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PairCorrelation extends PairCorrelation {
  @override
  final int? nPairedNights;
  @override
  final num? pValue;
  @override
  final String? reason;
  @override
  final num? rho;

  factory _$PairCorrelation([void Function(PairCorrelationBuilder)? updates]) =>
      (PairCorrelationBuilder()..update(updates))._build();

  _$PairCorrelation._({this.nPairedNights, this.pValue, this.reason, this.rho})
      : super._();
  @override
  PairCorrelation rebuild(void Function(PairCorrelationBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PairCorrelationBuilder toBuilder() => PairCorrelationBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PairCorrelation &&
        nPairedNights == other.nPairedNights &&
        pValue == other.pValue &&
        reason == other.reason &&
        rho == other.rho;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, nPairedNights.hashCode);
    _$hash = $jc(_$hash, pValue.hashCode);
    _$hash = $jc(_$hash, reason.hashCode);
    _$hash = $jc(_$hash, rho.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PairCorrelation')
          ..add('nPairedNights', nPairedNights)
          ..add('pValue', pValue)
          ..add('reason', reason)
          ..add('rho', rho))
        .toString();
  }
}

class PairCorrelationBuilder
    implements Builder<PairCorrelation, PairCorrelationBuilder> {
  _$PairCorrelation? _$v;

  int? _nPairedNights;
  int? get nPairedNights => _$this._nPairedNights;
  set nPairedNights(int? nPairedNights) =>
      _$this._nPairedNights = nPairedNights;

  num? _pValue;
  num? get pValue => _$this._pValue;
  set pValue(num? pValue) => _$this._pValue = pValue;

  String? _reason;
  String? get reason => _$this._reason;
  set reason(String? reason) => _$this._reason = reason;

  num? _rho;
  num? get rho => _$this._rho;
  set rho(num? rho) => _$this._rho = rho;

  PairCorrelationBuilder() {
    PairCorrelation._defaults(this);
  }

  PairCorrelationBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _nPairedNights = $v.nPairedNights;
      _pValue = $v.pValue;
      _reason = $v.reason;
      _rho = $v.rho;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PairCorrelation other) {
    _$v = other as _$PairCorrelation;
  }

  @override
  void update(void Function(PairCorrelationBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PairCorrelation build() => _build();

  _$PairCorrelation _build() {
    final _$result = _$v ??
        _$PairCorrelation._(
          nPairedNights: nPairedNights,
          pValue: pValue,
          reason: reason,
          rho: rho,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
