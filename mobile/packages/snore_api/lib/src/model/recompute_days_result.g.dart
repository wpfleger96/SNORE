// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'recompute_days_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RecomputeDaysResult extends RecomputeDaysResult {
  @override
  final int daysPruned;
  @override
  final int daysRecomputed;

  factory _$RecomputeDaysResult(
          [void Function(RecomputeDaysResultBuilder)? updates]) =>
      (RecomputeDaysResultBuilder()..update(updates))._build();

  _$RecomputeDaysResult._(
      {required this.daysPruned, required this.daysRecomputed})
      : super._();
  @override
  RecomputeDaysResult rebuild(
          void Function(RecomputeDaysResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RecomputeDaysResultBuilder toBuilder() =>
      RecomputeDaysResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RecomputeDaysResult &&
        daysPruned == other.daysPruned &&
        daysRecomputed == other.daysRecomputed;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, daysPruned.hashCode);
    _$hash = $jc(_$hash, daysRecomputed.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RecomputeDaysResult')
          ..add('daysPruned', daysPruned)
          ..add('daysRecomputed', daysRecomputed))
        .toString();
  }
}

class RecomputeDaysResultBuilder
    implements Builder<RecomputeDaysResult, RecomputeDaysResultBuilder> {
  _$RecomputeDaysResult? _$v;

  int? _daysPruned;
  int? get daysPruned => _$this._daysPruned;
  set daysPruned(int? daysPruned) => _$this._daysPruned = daysPruned;

  int? _daysRecomputed;
  int? get daysRecomputed => _$this._daysRecomputed;
  set daysRecomputed(int? daysRecomputed) =>
      _$this._daysRecomputed = daysRecomputed;

  RecomputeDaysResultBuilder() {
    RecomputeDaysResult._defaults(this);
  }

  RecomputeDaysResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _daysPruned = $v.daysPruned;
      _daysRecomputed = $v.daysRecomputed;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RecomputeDaysResult other) {
    _$v = other as _$RecomputeDaysResult;
  }

  @override
  void update(void Function(RecomputeDaysResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RecomputeDaysResult build() => _build();

  _$RecomputeDaysResult _build() {
    final _$result = _$v ??
        _$RecomputeDaysResult._(
          daysPruned: BuiltValueNullFieldError.checkNotNull(
              daysPruned, r'RecomputeDaysResult', 'daysPruned'),
          daysRecomputed: BuiltValueNullFieldError.checkNotNull(
              daysRecomputed, r'RecomputeDaysResult', 'daysRecomputed'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
