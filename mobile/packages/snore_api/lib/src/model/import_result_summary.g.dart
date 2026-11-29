// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'import_result_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ImportResultSummary extends ImportResultSummary {
  @override
  final BuiltList<ImportSourceResultSummary> sources;
  @override
  final int totalFailed;
  @override
  final int totalImported;
  @override
  final int totalSkipped;
  @override
  final BuiltList<String> warnings;

  factory _$ImportResultSummary(
          [void Function(ImportResultSummaryBuilder)? updates]) =>
      (ImportResultSummaryBuilder()..update(updates))._build();

  _$ImportResultSummary._(
      {required this.sources,
      required this.totalFailed,
      required this.totalImported,
      required this.totalSkipped,
      required this.warnings})
      : super._();
  @override
  ImportResultSummary rebuild(
          void Function(ImportResultSummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ImportResultSummaryBuilder toBuilder() =>
      ImportResultSummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ImportResultSummary &&
        sources == other.sources &&
        totalFailed == other.totalFailed &&
        totalImported == other.totalImported &&
        totalSkipped == other.totalSkipped &&
        warnings == other.warnings;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, sources.hashCode);
    _$hash = $jc(_$hash, totalFailed.hashCode);
    _$hash = $jc(_$hash, totalImported.hashCode);
    _$hash = $jc(_$hash, totalSkipped.hashCode);
    _$hash = $jc(_$hash, warnings.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ImportResultSummary')
          ..add('sources', sources)
          ..add('totalFailed', totalFailed)
          ..add('totalImported', totalImported)
          ..add('totalSkipped', totalSkipped)
          ..add('warnings', warnings))
        .toString();
  }
}

class ImportResultSummaryBuilder
    implements Builder<ImportResultSummary, ImportResultSummaryBuilder> {
  _$ImportResultSummary? _$v;

  ListBuilder<ImportSourceResultSummary>? _sources;
  ListBuilder<ImportSourceResultSummary> get sources =>
      _$this._sources ??= ListBuilder<ImportSourceResultSummary>();
  set sources(ListBuilder<ImportSourceResultSummary>? sources) =>
      _$this._sources = sources;

  int? _totalFailed;
  int? get totalFailed => _$this._totalFailed;
  set totalFailed(int? totalFailed) => _$this._totalFailed = totalFailed;

  int? _totalImported;
  int? get totalImported => _$this._totalImported;
  set totalImported(int? totalImported) =>
      _$this._totalImported = totalImported;

  int? _totalSkipped;
  int? get totalSkipped => _$this._totalSkipped;
  set totalSkipped(int? totalSkipped) => _$this._totalSkipped = totalSkipped;

  ListBuilder<String>? _warnings;
  ListBuilder<String> get warnings =>
      _$this._warnings ??= ListBuilder<String>();
  set warnings(ListBuilder<String>? warnings) => _$this._warnings = warnings;

  ImportResultSummaryBuilder() {
    ImportResultSummary._defaults(this);
  }

  ImportResultSummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _sources = $v.sources.toBuilder();
      _totalFailed = $v.totalFailed;
      _totalImported = $v.totalImported;
      _totalSkipped = $v.totalSkipped;
      _warnings = $v.warnings.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ImportResultSummary other) {
    _$v = other as _$ImportResultSummary;
  }

  @override
  void update(void Function(ImportResultSummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ImportResultSummary build() => _build();

  _$ImportResultSummary _build() {
    _$ImportResultSummary _$result;
    try {
      _$result = _$v ??
          _$ImportResultSummary._(
            sources: sources.build(),
            totalFailed: BuiltValueNullFieldError.checkNotNull(
                totalFailed, r'ImportResultSummary', 'totalFailed'),
            totalImported: BuiltValueNullFieldError.checkNotNull(
                totalImported, r'ImportResultSummary', 'totalImported'),
            totalSkipped: BuiltValueNullFieldError.checkNotNull(
                totalSkipped, r'ImportResultSummary', 'totalSkipped'),
            warnings: warnings.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sources';
        sources.build();

        _$failedField = 'warnings';
        warnings.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ImportResultSummary', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
