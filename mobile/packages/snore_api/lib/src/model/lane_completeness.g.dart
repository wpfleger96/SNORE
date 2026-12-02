// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'lane_completeness.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$LaneCompleteness extends LaneCompleteness {
  @override
  final bool derivedLargeLeakTruncated;
  @override
  final bool derivedLargeLeakUnavailable;

  factory _$LaneCompleteness(
          [void Function(LaneCompletenessBuilder)? updates]) =>
      (LaneCompletenessBuilder()..update(updates))._build();

  _$LaneCompleteness._(
      {required this.derivedLargeLeakTruncated,
      required this.derivedLargeLeakUnavailable})
      : super._();
  @override
  LaneCompleteness rebuild(void Function(LaneCompletenessBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  LaneCompletenessBuilder toBuilder() =>
      LaneCompletenessBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is LaneCompleteness &&
        derivedLargeLeakTruncated == other.derivedLargeLeakTruncated &&
        derivedLargeLeakUnavailable == other.derivedLargeLeakUnavailable;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, derivedLargeLeakTruncated.hashCode);
    _$hash = $jc(_$hash, derivedLargeLeakUnavailable.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'LaneCompleteness')
          ..add('derivedLargeLeakTruncated', derivedLargeLeakTruncated)
          ..add('derivedLargeLeakUnavailable', derivedLargeLeakUnavailable))
        .toString();
  }
}

class LaneCompletenessBuilder
    implements Builder<LaneCompleteness, LaneCompletenessBuilder> {
  _$LaneCompleteness? _$v;

  bool? _derivedLargeLeakTruncated;
  bool? get derivedLargeLeakTruncated => _$this._derivedLargeLeakTruncated;
  set derivedLargeLeakTruncated(bool? derivedLargeLeakTruncated) =>
      _$this._derivedLargeLeakTruncated = derivedLargeLeakTruncated;

  bool? _derivedLargeLeakUnavailable;
  bool? get derivedLargeLeakUnavailable => _$this._derivedLargeLeakUnavailable;
  set derivedLargeLeakUnavailable(bool? derivedLargeLeakUnavailable) =>
      _$this._derivedLargeLeakUnavailable = derivedLargeLeakUnavailable;

  LaneCompletenessBuilder() {
    LaneCompleteness._defaults(this);
  }

  LaneCompletenessBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _derivedLargeLeakTruncated = $v.derivedLargeLeakTruncated;
      _derivedLargeLeakUnavailable = $v.derivedLargeLeakUnavailable;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(LaneCompleteness other) {
    _$v = other as _$LaneCompleteness;
  }

  @override
  void update(void Function(LaneCompletenessBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  LaneCompleteness build() => _build();

  _$LaneCompleteness _build() {
    final _$result = _$v ??
        _$LaneCompleteness._(
          derivedLargeLeakTruncated: BuiltValueNullFieldError.checkNotNull(
              derivedLargeLeakTruncated,
              r'LaneCompleteness',
              'derivedLargeLeakTruncated'),
          derivedLargeLeakUnavailable: BuiltValueNullFieldError.checkNotNull(
              derivedLargeLeakUnavailable,
              r'LaneCompleteness',
              'derivedLargeLeakUnavailable'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
