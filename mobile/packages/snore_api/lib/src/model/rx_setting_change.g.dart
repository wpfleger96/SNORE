// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rx_setting_change.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RxSettingChange extends RxSettingChange {
  @override
  final Date date;
  @override
  final int deviceId;
  @override
  final String deviceName;
  @override
  final String key;
  @override
  final String? newValue;
  @override
  final String? oldValue;

  factory _$RxSettingChange([void Function(RxSettingChangeBuilder)? updates]) =>
      (RxSettingChangeBuilder()..update(updates))._build();

  _$RxSettingChange._(
      {required this.date,
      required this.deviceId,
      required this.deviceName,
      required this.key,
      this.newValue,
      this.oldValue})
      : super._();
  @override
  RxSettingChange rebuild(void Function(RxSettingChangeBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RxSettingChangeBuilder toBuilder() => RxSettingChangeBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RxSettingChange &&
        date == other.date &&
        deviceId == other.deviceId &&
        deviceName == other.deviceName &&
        key == other.key &&
        newValue == other.newValue &&
        oldValue == other.oldValue;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, deviceName.hashCode);
    _$hash = $jc(_$hash, key.hashCode);
    _$hash = $jc(_$hash, newValue.hashCode);
    _$hash = $jc(_$hash, oldValue.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RxSettingChange')
          ..add('date', date)
          ..add('deviceId', deviceId)
          ..add('deviceName', deviceName)
          ..add('key', key)
          ..add('newValue', newValue)
          ..add('oldValue', oldValue))
        .toString();
  }
}

class RxSettingChangeBuilder
    implements Builder<RxSettingChange, RxSettingChangeBuilder> {
  _$RxSettingChange? _$v;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  String? _deviceName;
  String? get deviceName => _$this._deviceName;
  set deviceName(String? deviceName) => _$this._deviceName = deviceName;

  String? _key;
  String? get key => _$this._key;
  set key(String? key) => _$this._key = key;

  String? _newValue;
  String? get newValue => _$this._newValue;
  set newValue(String? newValue) => _$this._newValue = newValue;

  String? _oldValue;
  String? get oldValue => _$this._oldValue;
  set oldValue(String? oldValue) => _$this._oldValue = oldValue;

  RxSettingChangeBuilder() {
    RxSettingChange._defaults(this);
  }

  RxSettingChangeBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _date = $v.date;
      _deviceId = $v.deviceId;
      _deviceName = $v.deviceName;
      _key = $v.key;
      _newValue = $v.newValue;
      _oldValue = $v.oldValue;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RxSettingChange other) {
    _$v = other as _$RxSettingChange;
  }

  @override
  void update(void Function(RxSettingChangeBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RxSettingChange build() => _build();

  _$RxSettingChange _build() {
    final _$result = _$v ??
        _$RxSettingChange._(
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'RxSettingChange', 'date'),
          deviceId: BuiltValueNullFieldError.checkNotNull(
              deviceId, r'RxSettingChange', 'deviceId'),
          deviceName: BuiltValueNullFieldError.checkNotNull(
              deviceName, r'RxSettingChange', 'deviceName'),
          key: BuiltValueNullFieldError.checkNotNull(
              key, r'RxSettingChange', 'key'),
          newValue: newValue,
          oldValue: oldValue,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
