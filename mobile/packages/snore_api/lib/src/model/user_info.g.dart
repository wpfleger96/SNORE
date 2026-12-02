// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'user_info.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$UserInfo extends UserInfo {
  @override
  final String? displayName;
  @override
  final String email;
  @override
  final int id;
  @override
  final String role;
  @override
  final bool? totpEnabled;

  factory _$UserInfo([void Function(UserInfoBuilder)? updates]) =>
      (UserInfoBuilder()..update(updates))._build();

  _$UserInfo._(
      {this.displayName,
      required this.email,
      required this.id,
      required this.role,
      this.totpEnabled})
      : super._();
  @override
  UserInfo rebuild(void Function(UserInfoBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  UserInfoBuilder toBuilder() => UserInfoBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is UserInfo &&
        displayName == other.displayName &&
        email == other.email &&
        id == other.id &&
        role == other.role &&
        totpEnabled == other.totpEnabled;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jc(_$hash, totpEnabled.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'UserInfo')
          ..add('displayName', displayName)
          ..add('email', email)
          ..add('id', id)
          ..add('role', role)
          ..add('totpEnabled', totpEnabled))
        .toString();
  }
}

class UserInfoBuilder implements Builder<UserInfo, UserInfoBuilder> {
  _$UserInfo? _$v;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _role;
  String? get role => _$this._role;
  set role(String? role) => _$this._role = role;

  bool? _totpEnabled;
  bool? get totpEnabled => _$this._totpEnabled;
  set totpEnabled(bool? totpEnabled) => _$this._totpEnabled = totpEnabled;

  UserInfoBuilder() {
    UserInfo._defaults(this);
  }

  UserInfoBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _displayName = $v.displayName;
      _email = $v.email;
      _id = $v.id;
      _role = $v.role;
      _totpEnabled = $v.totpEnabled;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(UserInfo other) {
    _$v = other as _$UserInfo;
  }

  @override
  void update(void Function(UserInfoBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  UserInfo build() => _build();

  _$UserInfo _build() {
    final _$result = _$v ??
        _$UserInfo._(
          displayName: displayName,
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'UserInfo', 'email'),
          id: BuiltValueNullFieldError.checkNotNull(id, r'UserInfo', 'id'),
          role:
              BuiltValueNullFieldError.checkNotNull(role, r'UserInfo', 'role'),
          totpEnabled: totpEnabled,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
