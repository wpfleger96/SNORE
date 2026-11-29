// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rx_comparison_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RxComparisonResponse extends RxComparisonResponse {
  @override
  final int? bestIndex;
  @override
  final BuiltList<RxPeriodResponse> periods;
  @override
  final int? worstIndex;

  factory _$RxComparisonResponse(
          [void Function(RxComparisonResponseBuilder)? updates]) =>
      (RxComparisonResponseBuilder()..update(updates))._build();

  _$RxComparisonResponse._(
      {this.bestIndex, required this.periods, this.worstIndex})
      : super._();
  @override
  RxComparisonResponse rebuild(
          void Function(RxComparisonResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RxComparisonResponseBuilder toBuilder() =>
      RxComparisonResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RxComparisonResponse &&
        bestIndex == other.bestIndex &&
        periods == other.periods &&
        worstIndex == other.worstIndex;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, bestIndex.hashCode);
    _$hash = $jc(_$hash, periods.hashCode);
    _$hash = $jc(_$hash, worstIndex.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RxComparisonResponse')
          ..add('bestIndex', bestIndex)
          ..add('periods', periods)
          ..add('worstIndex', worstIndex))
        .toString();
  }
}

class RxComparisonResponseBuilder
    implements Builder<RxComparisonResponse, RxComparisonResponseBuilder> {
  _$RxComparisonResponse? _$v;

  int? _bestIndex;
  int? get bestIndex => _$this._bestIndex;
  set bestIndex(int? bestIndex) => _$this._bestIndex = bestIndex;

  ListBuilder<RxPeriodResponse>? _periods;
  ListBuilder<RxPeriodResponse> get periods =>
      _$this._periods ??= ListBuilder<RxPeriodResponse>();
  set periods(ListBuilder<RxPeriodResponse>? periods) =>
      _$this._periods = periods;

  int? _worstIndex;
  int? get worstIndex => _$this._worstIndex;
  set worstIndex(int? worstIndex) => _$this._worstIndex = worstIndex;

  RxComparisonResponseBuilder() {
    RxComparisonResponse._defaults(this);
  }

  RxComparisonResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _bestIndex = $v.bestIndex;
      _periods = $v.periods.toBuilder();
      _worstIndex = $v.worstIndex;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RxComparisonResponse other) {
    _$v = other as _$RxComparisonResponse;
  }

  @override
  void update(void Function(RxComparisonResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RxComparisonResponse build() => _build();

  _$RxComparisonResponse _build() {
    _$RxComparisonResponse _$result;
    try {
      _$result = _$v ??
          _$RxComparisonResponse._(
            bestIndex: bestIndex,
            periods: periods.build(),
            worstIndex: worstIndex,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'periods';
        periods.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RxComparisonResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
