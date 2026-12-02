// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_setting.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionSetting extends SessionSetting {
  @override
  final String key;
  @override
  final String? value;

  factory _$SessionSetting([void Function(SessionSettingBuilder)? updates]) =>
      (SessionSettingBuilder()..update(updates))._build();

  _$SessionSetting._({required this.key, this.value}) : super._();
  @override
  SessionSetting rebuild(void Function(SessionSettingBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionSettingBuilder toBuilder() => SessionSettingBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionSetting && key == other.key && value == other.value;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, key.hashCode);
    _$hash = $jc(_$hash, value.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionSetting')
          ..add('key', key)
          ..add('value', value))
        .toString();
  }
}

class SessionSettingBuilder
    implements Builder<SessionSetting, SessionSettingBuilder> {
  _$SessionSetting? _$v;

  String? _key;
  String? get key => _$this._key;
  set key(String? key) => _$this._key = key;

  String? _value;
  String? get value => _$this._value;
  set value(String? value) => _$this._value = value;

  SessionSettingBuilder() {
    SessionSetting._defaults(this);
  }

  SessionSettingBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _key = $v.key;
      _value = $v.value;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionSetting other) {
    _$v = other as _$SessionSetting;
  }

  @override
  void update(void Function(SessionSettingBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionSetting build() => _build();

  _$SessionSetting _build() {
    final _$result = _$v ??
        _$SessionSetting._(
          key: BuiltValueNullFieldError.checkNotNull(
              key, r'SessionSetting', 'key'),
          value: value,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
