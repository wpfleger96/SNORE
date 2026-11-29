// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'precheck_file_entry.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PrecheckFileEntry extends PrecheckFileEntry {
  @override
  final String path;
  @override
  final int size;

  factory _$PrecheckFileEntry(
          [void Function(PrecheckFileEntryBuilder)? updates]) =>
      (PrecheckFileEntryBuilder()..update(updates))._build();

  _$PrecheckFileEntry._({required this.path, required this.size}) : super._();
  @override
  PrecheckFileEntry rebuild(void Function(PrecheckFileEntryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PrecheckFileEntryBuilder toBuilder() =>
      PrecheckFileEntryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PrecheckFileEntry &&
        path == other.path &&
        size == other.size;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, path.hashCode);
    _$hash = $jc(_$hash, size.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PrecheckFileEntry')
          ..add('path', path)
          ..add('size', size))
        .toString();
  }
}

class PrecheckFileEntryBuilder
    implements Builder<PrecheckFileEntry, PrecheckFileEntryBuilder> {
  _$PrecheckFileEntry? _$v;

  String? _path;
  String? get path => _$this._path;
  set path(String? path) => _$this._path = path;

  int? _size;
  int? get size => _$this._size;
  set size(int? size) => _$this._size = size;

  PrecheckFileEntryBuilder() {
    PrecheckFileEntry._defaults(this);
  }

  PrecheckFileEntryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _path = $v.path;
      _size = $v.size;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PrecheckFileEntry other) {
    _$v = other as _$PrecheckFileEntry;
  }

  @override
  void update(void Function(PrecheckFileEntryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PrecheckFileEntry build() => _build();

  _$PrecheckFileEntry _build() {
    final _$result = _$v ??
        _$PrecheckFileEntry._(
          path: BuiltValueNullFieldError.checkNotNull(
              path, r'PrecheckFileEntry', 'path'),
          size: BuiltValueNullFieldError.checkNotNull(
              size, r'PrecheckFileEntry', 'size'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
