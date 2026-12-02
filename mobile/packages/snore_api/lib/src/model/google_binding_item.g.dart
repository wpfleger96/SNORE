// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'google_binding_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$GoogleBindingItem extends GoogleBindingItem {
  @override
  final String? displayName;
  @override
  final String? googleEmail;
  @override
  final bool hasPassword;
  @override
  final DateTime linkedAt;
  @override
  final String userEmail;
  @override
  final int userId;

  factory _$GoogleBindingItem(
          [void Function(GoogleBindingItemBuilder)? updates]) =>
      (GoogleBindingItemBuilder()..update(updates))._build();

  _$GoogleBindingItem._(
      {this.displayName,
      this.googleEmail,
      required this.hasPassword,
      required this.linkedAt,
      required this.userEmail,
      required this.userId})
      : super._();
  @override
  GoogleBindingItem rebuild(void Function(GoogleBindingItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  GoogleBindingItemBuilder toBuilder() =>
      GoogleBindingItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is GoogleBindingItem &&
        displayName == other.displayName &&
        googleEmail == other.googleEmail &&
        hasPassword == other.hasPassword &&
        linkedAt == other.linkedAt &&
        userEmail == other.userEmail &&
        userId == other.userId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jc(_$hash, googleEmail.hashCode);
    _$hash = $jc(_$hash, hasPassword.hashCode);
    _$hash = $jc(_$hash, linkedAt.hashCode);
    _$hash = $jc(_$hash, userEmail.hashCode);
    _$hash = $jc(_$hash, userId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'GoogleBindingItem')
          ..add('displayName', displayName)
          ..add('googleEmail', googleEmail)
          ..add('hasPassword', hasPassword)
          ..add('linkedAt', linkedAt)
          ..add('userEmail', userEmail)
          ..add('userId', userId))
        .toString();
  }
}

class GoogleBindingItemBuilder
    implements Builder<GoogleBindingItem, GoogleBindingItemBuilder> {
  _$GoogleBindingItem? _$v;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  String? _googleEmail;
  String? get googleEmail => _$this._googleEmail;
  set googleEmail(String? googleEmail) => _$this._googleEmail = googleEmail;

  bool? _hasPassword;
  bool? get hasPassword => _$this._hasPassword;
  set hasPassword(bool? hasPassword) => _$this._hasPassword = hasPassword;

  DateTime? _linkedAt;
  DateTime? get linkedAt => _$this._linkedAt;
  set linkedAt(DateTime? linkedAt) => _$this._linkedAt = linkedAt;

  String? _userEmail;
  String? get userEmail => _$this._userEmail;
  set userEmail(String? userEmail) => _$this._userEmail = userEmail;

  int? _userId;
  int? get userId => _$this._userId;
  set userId(int? userId) => _$this._userId = userId;

  GoogleBindingItemBuilder() {
    GoogleBindingItem._defaults(this);
  }

  GoogleBindingItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _displayName = $v.displayName;
      _googleEmail = $v.googleEmail;
      _hasPassword = $v.hasPassword;
      _linkedAt = $v.linkedAt;
      _userEmail = $v.userEmail;
      _userId = $v.userId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(GoogleBindingItem other) {
    _$v = other as _$GoogleBindingItem;
  }

  @override
  void update(void Function(GoogleBindingItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  GoogleBindingItem build() => _build();

  _$GoogleBindingItem _build() {
    final _$result = _$v ??
        _$GoogleBindingItem._(
          displayName: displayName,
          googleEmail: googleEmail,
          hasPassword: BuiltValueNullFieldError.checkNotNull(
              hasPassword, r'GoogleBindingItem', 'hasPassword'),
          linkedAt: BuiltValueNullFieldError.checkNotNull(
              linkedAt, r'GoogleBindingItem', 'linkedAt'),
          userEmail: BuiltValueNullFieldError.checkNotNull(
              userEmail, r'GoogleBindingItem', 'userEmail'),
          userId: BuiltValueNullFieldError.checkNotNull(
              userId, r'GoogleBindingItem', 'userId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
