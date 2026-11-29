// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'apple_cross_aggregate.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AppleCrossAggregate extends AppleCrossAggregate {
  @override
  final PairCorrelation flVsAppleBd;
  @override
  final PairCorrelation flVsSleepEfficiency;
  @override
  final int nAnalysisNotRun;
  @override
  final int nAnalysisStale;
  @override
  final int nDeviceAmbiguous;
  @override
  final int nSkippedNoAppleBd;
  @override
  final int nWithAppleBd;
  @override
  final PairCorrelation reraVsAppleBd;
  @override
  final PairCorrelation reraVsAwakeSeconds;
  @override
  final int totalNights;

  factory _$AppleCrossAggregate(
          [void Function(AppleCrossAggregateBuilder)? updates]) =>
      (AppleCrossAggregateBuilder()..update(updates))._build();

  _$AppleCrossAggregate._(
      {required this.flVsAppleBd,
      required this.flVsSleepEfficiency,
      required this.nAnalysisNotRun,
      required this.nAnalysisStale,
      required this.nDeviceAmbiguous,
      required this.nSkippedNoAppleBd,
      required this.nWithAppleBd,
      required this.reraVsAppleBd,
      required this.reraVsAwakeSeconds,
      required this.totalNights})
      : super._();
  @override
  AppleCrossAggregate rebuild(
          void Function(AppleCrossAggregateBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AppleCrossAggregateBuilder toBuilder() =>
      AppleCrossAggregateBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AppleCrossAggregate &&
        flVsAppleBd == other.flVsAppleBd &&
        flVsSleepEfficiency == other.flVsSleepEfficiency &&
        nAnalysisNotRun == other.nAnalysisNotRun &&
        nAnalysisStale == other.nAnalysisStale &&
        nDeviceAmbiguous == other.nDeviceAmbiguous &&
        nSkippedNoAppleBd == other.nSkippedNoAppleBd &&
        nWithAppleBd == other.nWithAppleBd &&
        reraVsAppleBd == other.reraVsAppleBd &&
        reraVsAwakeSeconds == other.reraVsAwakeSeconds &&
        totalNights == other.totalNights;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, flVsAppleBd.hashCode);
    _$hash = $jc(_$hash, flVsSleepEfficiency.hashCode);
    _$hash = $jc(_$hash, nAnalysisNotRun.hashCode);
    _$hash = $jc(_$hash, nAnalysisStale.hashCode);
    _$hash = $jc(_$hash, nDeviceAmbiguous.hashCode);
    _$hash = $jc(_$hash, nSkippedNoAppleBd.hashCode);
    _$hash = $jc(_$hash, nWithAppleBd.hashCode);
    _$hash = $jc(_$hash, reraVsAppleBd.hashCode);
    _$hash = $jc(_$hash, reraVsAwakeSeconds.hashCode);
    _$hash = $jc(_$hash, totalNights.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AppleCrossAggregate')
          ..add('flVsAppleBd', flVsAppleBd)
          ..add('flVsSleepEfficiency', flVsSleepEfficiency)
          ..add('nAnalysisNotRun', nAnalysisNotRun)
          ..add('nAnalysisStale', nAnalysisStale)
          ..add('nDeviceAmbiguous', nDeviceAmbiguous)
          ..add('nSkippedNoAppleBd', nSkippedNoAppleBd)
          ..add('nWithAppleBd', nWithAppleBd)
          ..add('reraVsAppleBd', reraVsAppleBd)
          ..add('reraVsAwakeSeconds', reraVsAwakeSeconds)
          ..add('totalNights', totalNights))
        .toString();
  }
}

class AppleCrossAggregateBuilder
    implements Builder<AppleCrossAggregate, AppleCrossAggregateBuilder> {
  _$AppleCrossAggregate? _$v;

  PairCorrelationBuilder? _flVsAppleBd;
  PairCorrelationBuilder get flVsAppleBd =>
      _$this._flVsAppleBd ??= PairCorrelationBuilder();
  set flVsAppleBd(PairCorrelationBuilder? flVsAppleBd) =>
      _$this._flVsAppleBd = flVsAppleBd;

  PairCorrelationBuilder? _flVsSleepEfficiency;
  PairCorrelationBuilder get flVsSleepEfficiency =>
      _$this._flVsSleepEfficiency ??= PairCorrelationBuilder();
  set flVsSleepEfficiency(PairCorrelationBuilder? flVsSleepEfficiency) =>
      _$this._flVsSleepEfficiency = flVsSleepEfficiency;

  int? _nAnalysisNotRun;
  int? get nAnalysisNotRun => _$this._nAnalysisNotRun;
  set nAnalysisNotRun(int? nAnalysisNotRun) =>
      _$this._nAnalysisNotRun = nAnalysisNotRun;

  int? _nAnalysisStale;
  int? get nAnalysisStale => _$this._nAnalysisStale;
  set nAnalysisStale(int? nAnalysisStale) =>
      _$this._nAnalysisStale = nAnalysisStale;

  int? _nDeviceAmbiguous;
  int? get nDeviceAmbiguous => _$this._nDeviceAmbiguous;
  set nDeviceAmbiguous(int? nDeviceAmbiguous) =>
      _$this._nDeviceAmbiguous = nDeviceAmbiguous;

  int? _nSkippedNoAppleBd;
  int? get nSkippedNoAppleBd => _$this._nSkippedNoAppleBd;
  set nSkippedNoAppleBd(int? nSkippedNoAppleBd) =>
      _$this._nSkippedNoAppleBd = nSkippedNoAppleBd;

  int? _nWithAppleBd;
  int? get nWithAppleBd => _$this._nWithAppleBd;
  set nWithAppleBd(int? nWithAppleBd) => _$this._nWithAppleBd = nWithAppleBd;

  PairCorrelationBuilder? _reraVsAppleBd;
  PairCorrelationBuilder get reraVsAppleBd =>
      _$this._reraVsAppleBd ??= PairCorrelationBuilder();
  set reraVsAppleBd(PairCorrelationBuilder? reraVsAppleBd) =>
      _$this._reraVsAppleBd = reraVsAppleBd;

  PairCorrelationBuilder? _reraVsAwakeSeconds;
  PairCorrelationBuilder get reraVsAwakeSeconds =>
      _$this._reraVsAwakeSeconds ??= PairCorrelationBuilder();
  set reraVsAwakeSeconds(PairCorrelationBuilder? reraVsAwakeSeconds) =>
      _$this._reraVsAwakeSeconds = reraVsAwakeSeconds;

  int? _totalNights;
  int? get totalNights => _$this._totalNights;
  set totalNights(int? totalNights) => _$this._totalNights = totalNights;

  AppleCrossAggregateBuilder() {
    AppleCrossAggregate._defaults(this);
  }

  AppleCrossAggregateBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _flVsAppleBd = $v.flVsAppleBd.toBuilder();
      _flVsSleepEfficiency = $v.flVsSleepEfficiency.toBuilder();
      _nAnalysisNotRun = $v.nAnalysisNotRun;
      _nAnalysisStale = $v.nAnalysisStale;
      _nDeviceAmbiguous = $v.nDeviceAmbiguous;
      _nSkippedNoAppleBd = $v.nSkippedNoAppleBd;
      _nWithAppleBd = $v.nWithAppleBd;
      _reraVsAppleBd = $v.reraVsAppleBd.toBuilder();
      _reraVsAwakeSeconds = $v.reraVsAwakeSeconds.toBuilder();
      _totalNights = $v.totalNights;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AppleCrossAggregate other) {
    _$v = other as _$AppleCrossAggregate;
  }

  @override
  void update(void Function(AppleCrossAggregateBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AppleCrossAggregate build() => _build();

  _$AppleCrossAggregate _build() {
    _$AppleCrossAggregate _$result;
    try {
      _$result = _$v ??
          _$AppleCrossAggregate._(
            flVsAppleBd: flVsAppleBd.build(),
            flVsSleepEfficiency: flVsSleepEfficiency.build(),
            nAnalysisNotRun: BuiltValueNullFieldError.checkNotNull(
                nAnalysisNotRun, r'AppleCrossAggregate', 'nAnalysisNotRun'),
            nAnalysisStale: BuiltValueNullFieldError.checkNotNull(
                nAnalysisStale, r'AppleCrossAggregate', 'nAnalysisStale'),
            nDeviceAmbiguous: BuiltValueNullFieldError.checkNotNull(
                nDeviceAmbiguous, r'AppleCrossAggregate', 'nDeviceAmbiguous'),
            nSkippedNoAppleBd: BuiltValueNullFieldError.checkNotNull(
                nSkippedNoAppleBd, r'AppleCrossAggregate', 'nSkippedNoAppleBd'),
            nWithAppleBd: BuiltValueNullFieldError.checkNotNull(
                nWithAppleBd, r'AppleCrossAggregate', 'nWithAppleBd'),
            reraVsAppleBd: reraVsAppleBd.build(),
            reraVsAwakeSeconds: reraVsAwakeSeconds.build(),
            totalNights: BuiltValueNullFieldError.checkNotNull(
                totalNights, r'AppleCrossAggregate', 'totalNights'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'flVsAppleBd';
        flVsAppleBd.build();
        _$failedField = 'flVsSleepEfficiency';
        flVsSleepEfficiency.build();

        _$failedField = 'reraVsAppleBd';
        reraVsAppleBd.build();
        _$failedField = 'reraVsAwakeSeconds';
        reraVsAwakeSeconds.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AppleCrossAggregate', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
