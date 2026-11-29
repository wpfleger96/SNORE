// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'import_source.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ImportSource extends ImportSource {
  @override
  final String? dataRoot;
  @override
  final String? deviceSerial;
  @override
  final String parserName;
  @override
  final String? profileName;
  @override
  final String rootPath;
  @override
  final String? structureType;

  factory _$ImportSource([void Function(ImportSourceBuilder)? updates]) =>
      (ImportSourceBuilder()..update(updates))._build();

  _$ImportSource._(
      {this.dataRoot,
      this.deviceSerial,
      required this.parserName,
      this.profileName,
      required this.rootPath,
      this.structureType})
      : super._();
  @override
  ImportSource rebuild(void Function(ImportSourceBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ImportSourceBuilder toBuilder() => ImportSourceBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ImportSource &&
        dataRoot == other.dataRoot &&
        deviceSerial == other.deviceSerial &&
        parserName == other.parserName &&
        profileName == other.profileName &&
        rootPath == other.rootPath &&
        structureType == other.structureType;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, dataRoot.hashCode);
    _$hash = $jc(_$hash, deviceSerial.hashCode);
    _$hash = $jc(_$hash, parserName.hashCode);
    _$hash = $jc(_$hash, profileName.hashCode);
    _$hash = $jc(_$hash, rootPath.hashCode);
    _$hash = $jc(_$hash, structureType.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ImportSource')
          ..add('dataRoot', dataRoot)
          ..add('deviceSerial', deviceSerial)
          ..add('parserName', parserName)
          ..add('profileName', profileName)
          ..add('rootPath', rootPath)
          ..add('structureType', structureType))
        .toString();
  }
}

class ImportSourceBuilder
    implements Builder<ImportSource, ImportSourceBuilder> {
  _$ImportSource? _$v;

  String? _dataRoot;
  String? get dataRoot => _$this._dataRoot;
  set dataRoot(String? dataRoot) => _$this._dataRoot = dataRoot;

  String? _deviceSerial;
  String? get deviceSerial => _$this._deviceSerial;
  set deviceSerial(String? deviceSerial) => _$this._deviceSerial = deviceSerial;

  String? _parserName;
  String? get parserName => _$this._parserName;
  set parserName(String? parserName) => _$this._parserName = parserName;

  String? _profileName;
  String? get profileName => _$this._profileName;
  set profileName(String? profileName) => _$this._profileName = profileName;

  String? _rootPath;
  String? get rootPath => _$this._rootPath;
  set rootPath(String? rootPath) => _$this._rootPath = rootPath;

  String? _structureType;
  String? get structureType => _$this._structureType;
  set structureType(String? structureType) =>
      _$this._structureType = structureType;

  ImportSourceBuilder() {
    ImportSource._defaults(this);
  }

  ImportSourceBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _dataRoot = $v.dataRoot;
      _deviceSerial = $v.deviceSerial;
      _parserName = $v.parserName;
      _profileName = $v.profileName;
      _rootPath = $v.rootPath;
      _structureType = $v.structureType;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ImportSource other) {
    _$v = other as _$ImportSource;
  }

  @override
  void update(void Function(ImportSourceBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ImportSource build() => _build();

  _$ImportSource _build() {
    final _$result = _$v ??
        _$ImportSource._(
          dataRoot: dataRoot,
          deviceSerial: deviceSerial,
          parserName: BuiltValueNullFieldError.checkNotNull(
              parserName, r'ImportSource', 'parserName'),
          profileName: profileName,
          rootPath: BuiltValueNullFieldError.checkNotNull(
              rootPath, r'ImportSource', 'rootPath'),
          structureType: structureType,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
