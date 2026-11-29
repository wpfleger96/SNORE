// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'leak_redline_stats.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$LeakRedlineStats extends LeakRedlineStats {
  @override
  final num? largeLeakPct;
  @override
  final int largeLeakSpanCount;
  @override
  final BuiltList<LargeLeakSpan> largeLeakSpans;
  @override
  final num leakAbove24Pct;

  factory _$LeakRedlineStats(
          [void Function(LeakRedlineStatsBuilder)? updates]) =>
      (LeakRedlineStatsBuilder()..update(updates))._build();

  _$LeakRedlineStats._(
      {this.largeLeakPct,
      required this.largeLeakSpanCount,
      required this.largeLeakSpans,
      required this.leakAbove24Pct})
      : super._();
  @override
  LeakRedlineStats rebuild(void Function(LeakRedlineStatsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  LeakRedlineStatsBuilder toBuilder() =>
      LeakRedlineStatsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is LeakRedlineStats &&
        largeLeakPct == other.largeLeakPct &&
        largeLeakSpanCount == other.largeLeakSpanCount &&
        largeLeakSpans == other.largeLeakSpans &&
        leakAbove24Pct == other.leakAbove24Pct;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, largeLeakPct.hashCode);
    _$hash = $jc(_$hash, largeLeakSpanCount.hashCode);
    _$hash = $jc(_$hash, largeLeakSpans.hashCode);
    _$hash = $jc(_$hash, leakAbove24Pct.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'LeakRedlineStats')
          ..add('largeLeakPct', largeLeakPct)
          ..add('largeLeakSpanCount', largeLeakSpanCount)
          ..add('largeLeakSpans', largeLeakSpans)
          ..add('leakAbove24Pct', leakAbove24Pct))
        .toString();
  }
}

class LeakRedlineStatsBuilder
    implements Builder<LeakRedlineStats, LeakRedlineStatsBuilder> {
  _$LeakRedlineStats? _$v;

  num? _largeLeakPct;
  num? get largeLeakPct => _$this._largeLeakPct;
  set largeLeakPct(num? largeLeakPct) => _$this._largeLeakPct = largeLeakPct;

  int? _largeLeakSpanCount;
  int? get largeLeakSpanCount => _$this._largeLeakSpanCount;
  set largeLeakSpanCount(int? largeLeakSpanCount) =>
      _$this._largeLeakSpanCount = largeLeakSpanCount;

  ListBuilder<LargeLeakSpan>? _largeLeakSpans;
  ListBuilder<LargeLeakSpan> get largeLeakSpans =>
      _$this._largeLeakSpans ??= ListBuilder<LargeLeakSpan>();
  set largeLeakSpans(ListBuilder<LargeLeakSpan>? largeLeakSpans) =>
      _$this._largeLeakSpans = largeLeakSpans;

  num? _leakAbove24Pct;
  num? get leakAbove24Pct => _$this._leakAbove24Pct;
  set leakAbove24Pct(num? leakAbove24Pct) =>
      _$this._leakAbove24Pct = leakAbove24Pct;

  LeakRedlineStatsBuilder() {
    LeakRedlineStats._defaults(this);
  }

  LeakRedlineStatsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _largeLeakPct = $v.largeLeakPct;
      _largeLeakSpanCount = $v.largeLeakSpanCount;
      _largeLeakSpans = $v.largeLeakSpans.toBuilder();
      _leakAbove24Pct = $v.leakAbove24Pct;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(LeakRedlineStats other) {
    _$v = other as _$LeakRedlineStats;
  }

  @override
  void update(void Function(LeakRedlineStatsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  LeakRedlineStats build() => _build();

  _$LeakRedlineStats _build() {
    _$LeakRedlineStats _$result;
    try {
      _$result = _$v ??
          _$LeakRedlineStats._(
            largeLeakPct: largeLeakPct,
            largeLeakSpanCount: BuiltValueNullFieldError.checkNotNull(
                largeLeakSpanCount, r'LeakRedlineStats', 'largeLeakSpanCount'),
            largeLeakSpans: largeLeakSpans.build(),
            leakAbove24Pct: BuiltValueNullFieldError.checkNotNull(
                leakAbove24Pct, r'LeakRedlineStats', 'leakAbove24Pct'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'largeLeakSpans';
        largeLeakSpans.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'LeakRedlineStats', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
