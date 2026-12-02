// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'device_token_info.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeviceTokenInfo extends DeviceTokenInfo {
  @override
  final DateTime createdAt;
  @override
  final bool current;
  @override
  final int id;
  @override
  final DateTime? lastUsedAt;
  @override
  final String name;

  factory _$DeviceTokenInfo([void Function(DeviceTokenInfoBuilder)? updates]) =>
      (DeviceTokenInfoBuilder()..update(updates))._build();

  _$DeviceTokenInfo._(
      {required this.createdAt,
      required this.current,
      required this.id,
      this.lastUsedAt,
      required this.name})
      : super._();
  @override
  DeviceTokenInfo rebuild(void Function(DeviceTokenInfoBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeviceTokenInfoBuilder toBuilder() => DeviceTokenInfoBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeviceTokenInfo &&
        createdAt == other.createdAt &&
        current == other.current &&
        id == other.id &&
        lastUsedAt == other.lastUsedAt &&
        name == other.name;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, current.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, lastUsedAt.hashCode);
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeviceTokenInfo')
          ..add('createdAt', createdAt)
          ..add('current', current)
          ..add('id', id)
          ..add('lastUsedAt', lastUsedAt)
          ..add('name', name))
        .toString();
  }
}

class DeviceTokenInfoBuilder
    implements Builder<DeviceTokenInfo, DeviceTokenInfoBuilder> {
  _$DeviceTokenInfo? _$v;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  bool? _current;
  bool? get current => _$this._current;
  set current(bool? current) => _$this._current = current;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  DateTime? _lastUsedAt;
  DateTime? get lastUsedAt => _$this._lastUsedAt;
  set lastUsedAt(DateTime? lastUsedAt) => _$this._lastUsedAt = lastUsedAt;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  DeviceTokenInfoBuilder() {
    DeviceTokenInfo._defaults(this);
  }

  DeviceTokenInfoBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _createdAt = $v.createdAt;
      _current = $v.current;
      _id = $v.id;
      _lastUsedAt = $v.lastUsedAt;
      _name = $v.name;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeviceTokenInfo other) {
    _$v = other as _$DeviceTokenInfo;
  }

  @override
  void update(void Function(DeviceTokenInfoBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeviceTokenInfo build() => _build();

  _$DeviceTokenInfo _build() {
    final _$result = _$v ??
        _$DeviceTokenInfo._(
          createdAt: BuiltValueNullFieldError.checkNotNull(
              createdAt, r'DeviceTokenInfo', 'createdAt'),
          current: BuiltValueNullFieldError.checkNotNull(
              current, r'DeviceTokenInfo', 'current'),
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'DeviceTokenInfo', 'id'),
          lastUsedAt: lastUsedAt,
          name: BuiltValueNullFieldError.checkNotNull(
              name, r'DeviceTokenInfo', 'name'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
