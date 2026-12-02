// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'user_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$UserItem extends UserItem {
  @override
  final BuiltList<String> authProviders;
  @override
  final DateTime createdAt;
  @override
  final bool disabled;
  @override
  final String? displayName;
  @override
  final String email;
  @override
  final bool hasPassword;
  @override
  final int id;
  @override
  final DateTime? lastLoginAt;
  @override
  final String role;
  @override
  final bool totpEnabled;

  factory _$UserItem([void Function(UserItemBuilder)? updates]) =>
      (UserItemBuilder()..update(updates))._build();

  _$UserItem._(
      {required this.authProviders,
      required this.createdAt,
      required this.disabled,
      this.displayName,
      required this.email,
      required this.hasPassword,
      required this.id,
      this.lastLoginAt,
      required this.role,
      required this.totpEnabled})
      : super._();
  @override
  UserItem rebuild(void Function(UserItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  UserItemBuilder toBuilder() => UserItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is UserItem &&
        authProviders == other.authProviders &&
        createdAt == other.createdAt &&
        disabled == other.disabled &&
        displayName == other.displayName &&
        email == other.email &&
        hasPassword == other.hasPassword &&
        id == other.id &&
        lastLoginAt == other.lastLoginAt &&
        role == other.role &&
        totpEnabled == other.totpEnabled;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, authProviders.hashCode);
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, disabled.hashCode);
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, hasPassword.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, lastLoginAt.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jc(_$hash, totpEnabled.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'UserItem')
          ..add('authProviders', authProviders)
          ..add('createdAt', createdAt)
          ..add('disabled', disabled)
          ..add('displayName', displayName)
          ..add('email', email)
          ..add('hasPassword', hasPassword)
          ..add('id', id)
          ..add('lastLoginAt', lastLoginAt)
          ..add('role', role)
          ..add('totpEnabled', totpEnabled))
        .toString();
  }
}

class UserItemBuilder implements Builder<UserItem, UserItemBuilder> {
  _$UserItem? _$v;

  ListBuilder<String>? _authProviders;
  ListBuilder<String> get authProviders =>
      _$this._authProviders ??= ListBuilder<String>();
  set authProviders(ListBuilder<String>? authProviders) =>
      _$this._authProviders = authProviders;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  bool? _disabled;
  bool? get disabled => _$this._disabled;
  set disabled(bool? disabled) => _$this._disabled = disabled;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  bool? _hasPassword;
  bool? get hasPassword => _$this._hasPassword;
  set hasPassword(bool? hasPassword) => _$this._hasPassword = hasPassword;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  DateTime? _lastLoginAt;
  DateTime? get lastLoginAt => _$this._lastLoginAt;
  set lastLoginAt(DateTime? lastLoginAt) => _$this._lastLoginAt = lastLoginAt;

  String? _role;
  String? get role => _$this._role;
  set role(String? role) => _$this._role = role;

  bool? _totpEnabled;
  bool? get totpEnabled => _$this._totpEnabled;
  set totpEnabled(bool? totpEnabled) => _$this._totpEnabled = totpEnabled;

  UserItemBuilder() {
    UserItem._defaults(this);
  }

  UserItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _authProviders = $v.authProviders.toBuilder();
      _createdAt = $v.createdAt;
      _disabled = $v.disabled;
      _displayName = $v.displayName;
      _email = $v.email;
      _hasPassword = $v.hasPassword;
      _id = $v.id;
      _lastLoginAt = $v.lastLoginAt;
      _role = $v.role;
      _totpEnabled = $v.totpEnabled;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(UserItem other) {
    _$v = other as _$UserItem;
  }

  @override
  void update(void Function(UserItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  UserItem build() => _build();

  _$UserItem _build() {
    _$UserItem _$result;
    try {
      _$result = _$v ??
          _$UserItem._(
            authProviders: authProviders.build(),
            createdAt: BuiltValueNullFieldError.checkNotNull(
                createdAt, r'UserItem', 'createdAt'),
            disabled: BuiltValueNullFieldError.checkNotNull(
                disabled, r'UserItem', 'disabled'),
            displayName: displayName,
            email: BuiltValueNullFieldError.checkNotNull(
                email, r'UserItem', 'email'),
            hasPassword: BuiltValueNullFieldError.checkNotNull(
                hasPassword, r'UserItem', 'hasPassword'),
            id: BuiltValueNullFieldError.checkNotNull(id, r'UserItem', 'id'),
            lastLoginAt: lastLoginAt,
            role: BuiltValueNullFieldError.checkNotNull(
                role, r'UserItem', 'role'),
            totpEnabled: BuiltValueNullFieldError.checkNotNull(
                totpEnabled, r'UserItem', 'totpEnabled'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'authProviders';
        authProviders.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'UserItem', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
