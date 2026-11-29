// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'device_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeviceDetail extends DeviceDetail {
  @override
  final BuiltMap<String, String>? currentSettings;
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
  @override
  final BuiltList<SettingsChange> settingsHistory;
  @override
  final DeviceUsageSummary usage;

  factory _$DeviceDetail([void Function(DeviceDetailBuilder)? updates]) =>
      (DeviceDetailBuilder()..update(updates))._build();

  _$DeviceDetail._(
      {this.currentSettings,
      this.firmwareVersion,
      required this.firstSeen,
      this.hardwareVersion,
      required this.id,
      this.lastImport,
      required this.manufacturer,
      required this.model,
      this.productCode,
      required this.serialNumber,
      required this.settingsHistory,
      required this.usage})
      : super._();
  @override
  DeviceDetail rebuild(void Function(DeviceDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeviceDetailBuilder toBuilder() => DeviceDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeviceDetail &&
        currentSettings == other.currentSettings &&
        firmwareVersion == other.firmwareVersion &&
        firstSeen == other.firstSeen &&
        hardwareVersion == other.hardwareVersion &&
        id == other.id &&
        lastImport == other.lastImport &&
        manufacturer == other.manufacturer &&
        model == other.model &&
        productCode == other.productCode &&
        serialNumber == other.serialNumber &&
        settingsHistory == other.settingsHistory &&
        usage == other.usage;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, currentSettings.hashCode);
    _$hash = $jc(_$hash, firmwareVersion.hashCode);
    _$hash = $jc(_$hash, firstSeen.hashCode);
    _$hash = $jc(_$hash, hardwareVersion.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, lastImport.hashCode);
    _$hash = $jc(_$hash, manufacturer.hashCode);
    _$hash = $jc(_$hash, model.hashCode);
    _$hash = $jc(_$hash, productCode.hashCode);
    _$hash = $jc(_$hash, serialNumber.hashCode);
    _$hash = $jc(_$hash, settingsHistory.hashCode);
    _$hash = $jc(_$hash, usage.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeviceDetail')
          ..add('currentSettings', currentSettings)
          ..add('firmwareVersion', firmwareVersion)
          ..add('firstSeen', firstSeen)
          ..add('hardwareVersion', hardwareVersion)
          ..add('id', id)
          ..add('lastImport', lastImport)
          ..add('manufacturer', manufacturer)
          ..add('model', model)
          ..add('productCode', productCode)
          ..add('serialNumber', serialNumber)
          ..add('settingsHistory', settingsHistory)
          ..add('usage', usage))
        .toString();
  }
}

class DeviceDetailBuilder
    implements Builder<DeviceDetail, DeviceDetailBuilder> {
  _$DeviceDetail? _$v;

  MapBuilder<String, String>? _currentSettings;
  MapBuilder<String, String> get currentSettings =>
      _$this._currentSettings ??= MapBuilder<String, String>();
  set currentSettings(MapBuilder<String, String>? currentSettings) =>
      _$this._currentSettings = currentSettings;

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

  ListBuilder<SettingsChange>? _settingsHistory;
  ListBuilder<SettingsChange> get settingsHistory =>
      _$this._settingsHistory ??= ListBuilder<SettingsChange>();
  set settingsHistory(ListBuilder<SettingsChange>? settingsHistory) =>
      _$this._settingsHistory = settingsHistory;

  DeviceUsageSummaryBuilder? _usage;
  DeviceUsageSummaryBuilder get usage =>
      _$this._usage ??= DeviceUsageSummaryBuilder();
  set usage(DeviceUsageSummaryBuilder? usage) => _$this._usage = usage;

  DeviceDetailBuilder() {
    DeviceDetail._defaults(this);
  }

  DeviceDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _currentSettings = $v.currentSettings?.toBuilder();
      _firmwareVersion = $v.firmwareVersion;
      _firstSeen = $v.firstSeen;
      _hardwareVersion = $v.hardwareVersion;
      _id = $v.id;
      _lastImport = $v.lastImport;
      _manufacturer = $v.manufacturer;
      _model = $v.model;
      _productCode = $v.productCode;
      _serialNumber = $v.serialNumber;
      _settingsHistory = $v.settingsHistory.toBuilder();
      _usage = $v.usage.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeviceDetail other) {
    _$v = other as _$DeviceDetail;
  }

  @override
  void update(void Function(DeviceDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeviceDetail build() => _build();

  _$DeviceDetail _build() {
    _$DeviceDetail _$result;
    try {
      _$result = _$v ??
          _$DeviceDetail._(
            currentSettings: _currentSettings?.build(),
            firmwareVersion: firmwareVersion,
            firstSeen: BuiltValueNullFieldError.checkNotNull(
                firstSeen, r'DeviceDetail', 'firstSeen'),
            hardwareVersion: hardwareVersion,
            id: BuiltValueNullFieldError.checkNotNull(
                id, r'DeviceDetail', 'id'),
            lastImport: lastImport,
            manufacturer: BuiltValueNullFieldError.checkNotNull(
                manufacturer, r'DeviceDetail', 'manufacturer'),
            model: BuiltValueNullFieldError.checkNotNull(
                model, r'DeviceDetail', 'model'),
            productCode: productCode,
            serialNumber: BuiltValueNullFieldError.checkNotNull(
                serialNumber, r'DeviceDetail', 'serialNumber'),
            settingsHistory: settingsHistory.build(),
            usage: usage.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'currentSettings';
        _currentSettings?.build();

        _$failedField = 'settingsHistory';
        settingsHistory.build();
        _$failedField = 'usage';
        usage.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DeviceDetail', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
