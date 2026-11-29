// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionListItem extends SessionListItem {
  @override
  final num? ahi;
  @override
  final num durationHours;
  @override
  final bool enabled;
  @override
  final int id;
  @override
  final String manufacturer;
  @override
  final String model;
  @override
  final String serialNumber;
  @override
  final DateTime startTime;
  @override
  final Date therapyDay;

  factory _$SessionListItem([void Function(SessionListItemBuilder)? updates]) =>
      (SessionListItemBuilder()..update(updates))._build();

  _$SessionListItem._(
      {this.ahi,
      required this.durationHours,
      required this.enabled,
      required this.id,
      required this.manufacturer,
      required this.model,
      required this.serialNumber,
      required this.startTime,
      required this.therapyDay})
      : super._();
  @override
  SessionListItem rebuild(void Function(SessionListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionListItemBuilder toBuilder() => SessionListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionListItem &&
        ahi == other.ahi &&
        durationHours == other.durationHours &&
        enabled == other.enabled &&
        id == other.id &&
        manufacturer == other.manufacturer &&
        model == other.model &&
        serialNumber == other.serialNumber &&
        startTime == other.startTime &&
        therapyDay == other.therapyDay;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, enabled.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, manufacturer.hashCode);
    _$hash = $jc(_$hash, model.hashCode);
    _$hash = $jc(_$hash, serialNumber.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jc(_$hash, therapyDay.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionListItem')
          ..add('ahi', ahi)
          ..add('durationHours', durationHours)
          ..add('enabled', enabled)
          ..add('id', id)
          ..add('manufacturer', manufacturer)
          ..add('model', model)
          ..add('serialNumber', serialNumber)
          ..add('startTime', startTime)
          ..add('therapyDay', therapyDay))
        .toString();
  }
}

class SessionListItemBuilder
    implements Builder<SessionListItem, SessionListItemBuilder> {
  _$SessionListItem? _$v;

  num? _ahi;
  num? get ahi => _$this._ahi;
  set ahi(num? ahi) => _$this._ahi = ahi;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  bool? _enabled;
  bool? get enabled => _$this._enabled;
  set enabled(bool? enabled) => _$this._enabled = enabled;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _manufacturer;
  String? get manufacturer => _$this._manufacturer;
  set manufacturer(String? manufacturer) => _$this._manufacturer = manufacturer;

  String? _model;
  String? get model => _$this._model;
  set model(String? model) => _$this._model = model;

  String? _serialNumber;
  String? get serialNumber => _$this._serialNumber;
  set serialNumber(String? serialNumber) => _$this._serialNumber = serialNumber;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  Date? _therapyDay;
  Date? get therapyDay => _$this._therapyDay;
  set therapyDay(Date? therapyDay) => _$this._therapyDay = therapyDay;

  SessionListItemBuilder() {
    SessionListItem._defaults(this);
  }

  SessionListItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi;
      _durationHours = $v.durationHours;
      _enabled = $v.enabled;
      _id = $v.id;
      _manufacturer = $v.manufacturer;
      _model = $v.model;
      _serialNumber = $v.serialNumber;
      _startTime = $v.startTime;
      _therapyDay = $v.therapyDay;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionListItem other) {
    _$v = other as _$SessionListItem;
  }

  @override
  void update(void Function(SessionListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionListItem build() => _build();

  _$SessionListItem _build() {
    final _$result = _$v ??
        _$SessionListItem._(
          ahi: ahi,
          durationHours: BuiltValueNullFieldError.checkNotNull(
              durationHours, r'SessionListItem', 'durationHours'),
          enabled: BuiltValueNullFieldError.checkNotNull(
              enabled, r'SessionListItem', 'enabled'),
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'SessionListItem', 'id'),
          manufacturer: BuiltValueNullFieldError.checkNotNull(
              manufacturer, r'SessionListItem', 'manufacturer'),
          model: BuiltValueNullFieldError.checkNotNull(
              model, r'SessionListItem', 'model'),
          serialNumber: BuiltValueNullFieldError.checkNotNull(
              serialNumber, r'SessionListItem', 'serialNumber'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'SessionListItem', 'startTime'),
          therapyDay: BuiltValueNullFieldError.checkNotNull(
              therapyDay, r'SessionListItem', 'therapyDay'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
