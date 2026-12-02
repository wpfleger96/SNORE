// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_import_result_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthImportResultSummary extends HealthImportResultSummary {
  @override
  final int inserted;
  @override
  final int nightsRecomputed;
  @override
  final int skipped;

  factory _$HealthImportResultSummary(
          [void Function(HealthImportResultSummaryBuilder)? updates]) =>
      (HealthImportResultSummaryBuilder()..update(updates))._build();

  _$HealthImportResultSummary._(
      {required this.inserted,
      required this.nightsRecomputed,
      required this.skipped})
      : super._();
  @override
  HealthImportResultSummary rebuild(
          void Function(HealthImportResultSummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthImportResultSummaryBuilder toBuilder() =>
      HealthImportResultSummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthImportResultSummary &&
        inserted == other.inserted &&
        nightsRecomputed == other.nightsRecomputed &&
        skipped == other.skipped;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, inserted.hashCode);
    _$hash = $jc(_$hash, nightsRecomputed.hashCode);
    _$hash = $jc(_$hash, skipped.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthImportResultSummary')
          ..add('inserted', inserted)
          ..add('nightsRecomputed', nightsRecomputed)
          ..add('skipped', skipped))
        .toString();
  }
}

class HealthImportResultSummaryBuilder
    implements
        Builder<HealthImportResultSummary, HealthImportResultSummaryBuilder> {
  _$HealthImportResultSummary? _$v;

  int? _inserted;
  int? get inserted => _$this._inserted;
  set inserted(int? inserted) => _$this._inserted = inserted;

  int? _nightsRecomputed;
  int? get nightsRecomputed => _$this._nightsRecomputed;
  set nightsRecomputed(int? nightsRecomputed) =>
      _$this._nightsRecomputed = nightsRecomputed;

  int? _skipped;
  int? get skipped => _$this._skipped;
  set skipped(int? skipped) => _$this._skipped = skipped;

  HealthImportResultSummaryBuilder() {
    HealthImportResultSummary._defaults(this);
  }

  HealthImportResultSummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _inserted = $v.inserted;
      _nightsRecomputed = $v.nightsRecomputed;
      _skipped = $v.skipped;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthImportResultSummary other) {
    _$v = other as _$HealthImportResultSummary;
  }

  @override
  void update(void Function(HealthImportResultSummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthImportResultSummary build() => _build();

  _$HealthImportResultSummary _build() {
    final _$result = _$v ??
        _$HealthImportResultSummary._(
          inserted: BuiltValueNullFieldError.checkNotNull(
              inserted, r'HealthImportResultSummary', 'inserted'),
          nightsRecomputed: BuiltValueNullFieldError.checkNotNull(
              nightsRecomputed,
              r'HealthImportResultSummary',
              'nightsRecomputed'),
          skipped: BuiltValueNullFieldError.checkNotNull(
              skipped, r'HealthImportResultSummary', 'skipped'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
