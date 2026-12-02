// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'device_info.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeviceInfo extends DeviceInfo {
  @override
  final String? firmwareVersion;
  @override
  final DateTime firstSeen;
  @override
  final String? hardwareVersion;
  @override
  final int id;
  @override
  final DateTime? lastImport;
  @override
  final String manufacturer;
  @override
  final String model;
  @override
  final String? productCode;
  @override
  final String serialNumber;

  factory _$DeviceInfo([void Function(DeviceInfoBuilder)? updates]) =>
      (DeviceInfoBuilder()..update(updates))._build();

  _$DeviceInfo._(
      {this.firmwareVersion,
      required this.firstSeen,
      this.hardwareVersion,
      required this.id,
      this.lastImport,
      required this.manufacturer,
      required this.model,
      this.productCode,
      required this.serialNumber})
      : super._();
  @override
  DeviceInfo rebuild(void Function(DeviceInfoBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeviceInfoBuilder toBuilder() => DeviceInfoBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeviceInfo &&
        firmwareVersion == other.firmwareVersion &&
        firstSeen == other.firstSeen &&
        hardwareVersion == other.hardwareVersion &&
        id == other.id &&
        lastImport == other.lastImport &&
        manufacturer == other.manufacturer &&
        model == other.model &&
        productCode == other.productCode &&
        serialNumber == other.serialNumber;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, firmwareVersion.hashCode);
    _$hash = $jc(_$hash, firstSeen.hashCode);
    _$hash = $jc(_$hash, hardwareVersion.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, lastImport.hashCode);
    _$hash = $jc(_$hash, manufacturer.hashCode);
    _$hash = $jc(_$hash, model.hashCode);
    _$hash = $jc(_$hash, productCode.hashCode);
    _$hash = $jc(_$hash, serialNumber.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeviceInfo')
          ..add('firmwareVersion', firmwareVersion)
          ..add('firstSeen', firstSeen)
          ..add('hardwareVersion', hardwareVersion)
          ..add('id', id)
          ..add('lastImport', lastImport)
          ..add('manufacturer', manufacturer)
          ..add('model', model)
          ..add('productCode', productCode)
          ..add('serialNumber', serialNumber))
        .toString();
  }
}

class DeviceInfoBuilder implements Builder<DeviceInfo, DeviceInfoBuilder> {
  _$DeviceInfo? _$v;

  String? _firmwareVersion;
  String? get firmwareVersion => _$this._firmwareVersion;
  set firmwareVersion(String? firmwareVersion) =>
      _$this._firmwareVersion = firmwareVersion;

  DateTime? _firstSeen;
  DateTime? get firstSeen => _$this._firstSeen;
  set firstSeen(DateTime? firstSeen) => _$this._firstSeen = firstSeen;

  String? _hardwareVersion;
  String? get hardwareVersion => _$this._hardwareVersion;
  set hardwareVersion(String? hardwareVersion) =>
      _$this._hardwareVersion = hardwareVersion;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  DateTime? _lastImport;
  DateTime? get lastImport => _$this._lastImport;
  set lastImport(DateTime? lastImport) => _$this._lastImport = lastImport;

  String? _manufacturer;
  String? get manufacturer => _$this._manufacturer;
  set manufacturer(String? manufacturer) => _$this._manufacturer = manufacturer;

  String? _model;
  String? get model => _$this._model;
  set model(String? model) => _$this._model = model;

  String? _productCode;
  String? get productCode => _$this._productCode;
  set productCode(String? productCode) => _$this._productCode = productCode;

  String? _serialNumber;
  String? get serialNumber => _$this._serialNumber;
  set serialNumber(String? serialNumber) => _$this._serialNumber = serialNumber;

  DeviceInfoBuilder() {
    DeviceInfo._defaults(this);
  }

  DeviceInfoBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _firmwareVersion = $v.firmwareVersion;
      _firstSeen = $v.firstSeen;
      _hardwareVersion = $v.hardwareVersion;
      _id = $v.id;
      _lastImport = $v.lastImport;
      _manufacturer = $v.manufacturer;
      _model = $v.model;
      _productCode = $v.productCode;
      _serialNumber = $v.serialNumber;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeviceInfo other) {
    _$v = other as _$DeviceInfo;
  }

  @override
  void update(void Function(DeviceInfoBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeviceInfo build() => _build();

  _$DeviceInfo _build() {
    final _$result = _$v ??
        _$DeviceInfo._(
          firmwareVersion: firmwareVersion,
          firstSeen: BuiltValueNullFieldError.checkNotNull(
              firstSeen, r'DeviceInfo', 'firstSeen'),
          hardwareVersion: hardwareVersion,
          id: BuiltValueNullFieldError.checkNotNull(id, r'DeviceInfo', 'id'),
          lastImport: lastImport,
          manufacturer: BuiltValueNullFieldError.checkNotNull(
              manufacturer, r'DeviceInfo', 'manufacturer'),
          model: BuiltValueNullFieldError.checkNotNull(
              model, r'DeviceInfo', 'model'),
          productCode: productCode,
          serialNumber: BuiltValueNullFieldError.checkNotNull(
              serialNumber, r'DeviceInfo', 'serialNumber'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
