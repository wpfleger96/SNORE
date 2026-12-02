// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'setting_change_entry.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SettingChangeEntry extends SettingChangeEntry {
  @override
  final String key;
  @override
  final String? newValue;
  @override
  final String? oldValue;

  factory _$SettingChangeEntry(
          [void Function(SettingChangeEntryBuilder)? updates]) =>
      (SettingChangeEntryBuilder()..update(updates))._build();

  _$SettingChangeEntry._({required this.key, this.newValue, this.oldValue})
      : super._();
  @override
  SettingChangeEntry rebuild(
          void Function(SettingChangeEntryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SettingChangeEntryBuilder toBuilder() =>
      SettingChangeEntryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SettingChangeEntry &&
        key == other.key &&
        newValue == other.newValue &&
        oldValue == other.oldValue;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, key.hashCode);
    _$hash = $jc(_$hash, newValue.hashCode);
    _$hash = $jc(_$hash, oldValue.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SettingChangeEntry')
          ..add('key', key)
          ..add('newValue', newValue)
          ..add('oldValue', oldValue))
        .toString();
  }
}

class SettingChangeEntryBuilder
    implements Builder<SettingChangeEntry, SettingChangeEntryBuilder> {
  _$SettingChangeEntry? _$v;

  String? _key;
  String? get key => _$this._key;
  set key(String? key) => _$this._key = key;

  String? _newValue;
  String? get newValue => _$this._newValue;
  set newValue(String? newValue) => _$this._newValue = newValue;

  String? _oldValue;
  String? get oldValue => _$this._oldValue;
  set oldValue(String? oldValue) => _$this._oldValue = oldValue;

  SettingChangeEntryBuilder() {
    SettingChangeEntry._defaults(this);
  }

  SettingChangeEntryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _key = $v.key;
      _newValue = $v.newValue;
      _oldValue = $v.oldValue;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SettingChangeEntry other) {
    _$v = other as _$SettingChangeEntry;
  }

  @override
  void update(void Function(SettingChangeEntryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SettingChangeEntry build() => _build();

  _$SettingChangeEntry _build() {
    final _$result = _$v ??
        _$SettingChangeEntry._(
          key: BuiltValueNullFieldError.checkNotNull(
              key, r'SettingChangeEntry', 'key'),
          newValue: newValue,
          oldValue: oldValue,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
