// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'import_source_result_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ImportSourceResultSummary extends ImportSourceResultSummary {
  @override
  final int failed;
  @override
  final int imported;
  @override
  final int skipped;
  @override
  final ImportSource source_;
  @override
  final BuiltList<String> warnings;

  factory _$ImportSourceResultSummary(
          [void Function(ImportSourceResultSummaryBuilder)? updates]) =>
      (ImportSourceResultSummaryBuilder()..update(updates))._build();

  _$ImportSourceResultSummary._(
      {required this.failed,
      required this.imported,
      required this.skipped,
      required this.source_,
      required this.warnings})
      : super._();
  @override
  ImportSourceResultSummary rebuild(
          void Function(ImportSourceResultSummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ImportSourceResultSummaryBuilder toBuilder() =>
      ImportSourceResultSummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ImportSourceResultSummary &&
        failed == other.failed &&
        imported == other.imported &&
        skipped == other.skipped &&
        source_ == other.source_ &&
        warnings == other.warnings;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, failed.hashCode);
    _$hash = $jc(_$hash, imported.hashCode);
    _$hash = $jc(_$hash, skipped.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jc(_$hash, warnings.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ImportSourceResultSummary')
          ..add('failed', failed)
          ..add('imported', imported)
          ..add('skipped', skipped)
          ..add('source_', source_)
          ..add('warnings', warnings))
        .toString();
  }
}

class ImportSourceResultSummaryBuilder
    implements
        Builder<ImportSourceResultSummary, ImportSourceResultSummaryBuilder> {
  _$ImportSourceResultSummary? _$v;

  int? _failed;
  int? get failed => _$this._failed;
  set failed(int? failed) => _$this._failed = failed;

  int? _imported;
  int? get imported => _$this._imported;
  set imported(int? imported) => _$this._imported = imported;

  int? _skipped;
  int? get skipped => _$this._skipped;
  set skipped(int? skipped) => _$this._skipped = skipped;

  ImportSourceBuilder? _source_;
  ImportSourceBuilder get source_ => _$this._source_ ??= ImportSourceBuilder();
  set source_(ImportSourceBuilder? source_) => _$this._source_ = source_;

  ListBuilder<String>? _warnings;
  ListBuilder<String> get warnings =>
      _$this._warnings ??= ListBuilder<String>();
  set warnings(ListBuilder<String>? warnings) => _$this._warnings = warnings;

  ImportSourceResultSummaryBuilder() {
    ImportSourceResultSummary._defaults(this);
  }

  ImportSourceResultSummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _failed = $v.failed;
      _imported = $v.imported;
      _skipped = $v.skipped;
      _source_ = $v.source_.toBuilder();
      _warnings = $v.warnings.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ImportSourceResultSummary other) {
    _$v = other as _$ImportSourceResultSummary;
  }

  @override
  void update(void Function(ImportSourceResultSummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ImportSourceResultSummary build() => _build();

  _$ImportSourceResultSummary _build() {
    _$ImportSourceResultSummary _$result;
    try {
      _$result = _$v ??
          _$ImportSourceResultSummary._(
            failed: BuiltValueNullFieldError.checkNotNull(
                failed, r'ImportSourceResultSummary', 'failed'),
            imported: BuiltValueNullFieldError.checkNotNull(
                imported, r'ImportSourceResultSummary', 'imported'),
            skipped: BuiltValueNullFieldError.checkNotNull(
                skipped, r'ImportSourceResultSummary', 'skipped'),
            source_: source_.build(),
            warnings: warnings.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'source_';
        source_.build();
        _$failedField = 'warnings';
        warnings.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ImportSourceResultSummary', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
