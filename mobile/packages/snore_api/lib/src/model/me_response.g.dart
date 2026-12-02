// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'me_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$MeResponse extends MeResponse {
  @override
  final String? displayName;
  @override
  final String email;
  @override
  final bool googleLinked;
  @override
  final bool hasPassword;
  @override
  final int id;
  @override
  final int? recoveryCodesRemaining;
  @override
  final String role;
  @override
  final bool totpEnabled;
  @override
  final bool totpEnrollmentRequired;

  factory _$MeResponse([void Function(MeResponseBuilder)? updates]) =>
      (MeResponseBuilder()..update(updates))._build();

  _$MeResponse._(
      {this.displayName,
      required this.email,
      required this.googleLinked,
      required this.hasPassword,
      required this.id,
      this.recoveryCodesRemaining,
      required this.role,
      required this.totpEnabled,
      required this.totpEnrollmentRequired})
      : super._();
  @override
  MeResponse rebuild(void Function(MeResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MeResponseBuilder toBuilder() => MeResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MeResponse &&
        displayName == other.displayName &&
        email == other.email &&
        googleLinked == other.googleLinked &&
        hasPassword == other.hasPassword &&
        id == other.id &&
        recoveryCodesRemaining == other.recoveryCodesRemaining &&
        role == other.role &&
        totpEnabled == other.totpEnabled &&
        totpEnrollmentRequired == other.totpEnrollmentRequired;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, googleLinked.hashCode);
    _$hash = $jc(_$hash, hasPassword.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, recoveryCodesRemaining.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jc(_$hash, totpEnabled.hashCode);
    _$hash = $jc(_$hash, totpEnrollmentRequired.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'MeResponse')
          ..add('displayName', displayName)
          ..add('email', email)
          ..add('googleLinked', googleLinked)
          ..add('hasPassword', hasPassword)
          ..add('id', id)
          ..add('recoveryCodesRemaining', recoveryCodesRemaining)
          ..add('role', role)
          ..add('totpEnabled', totpEnabled)
          ..add('totpEnrollmentRequired', totpEnrollmentRequired))
        .toString();
  }
}

class MeResponseBuilder implements Builder<MeResponse, MeResponseBuilder> {
  _$MeResponse? _$v;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  bool? _googleLinked;
  bool? get googleLinked => _$this._googleLinked;
  set googleLinked(bool? googleLinked) => _$this._googleLinked = googleLinked;

  bool? _hasPassword;
  bool? get hasPassword => _$this._hasPassword;
  set hasPassword(bool? hasPassword) => _$this._hasPassword = hasPassword;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  int? _recoveryCodesRemaining;
  int? get recoveryCodesRemaining => _$this._recoveryCodesRemaining;
  set recoveryCodesRemaining(int? recoveryCodesRemaining) =>
      _$this._recoveryCodesRemaining = recoveryCodesRemaining;

  String? _role;
  String? get role => _$this._role;
  set role(String? role) => _$this._role = role;

  bool? _totpEnabled;
  bool? get totpEnabled => _$this._totpEnabled;
  set totpEnabled(bool? totpEnabled) => _$this._totpEnabled = totpEnabled;

  bool? _totpEnrollmentRequired;
  bool? get totpEnrollmentRequired => _$this._totpEnrollmentRequired;
  set totpEnrollmentRequired(bool? totpEnrollmentRequired) =>
      _$this._totpEnrollmentRequired = totpEnrollmentRequired;

  MeResponseBuilder() {
    MeResponse._defaults(this);
  }

  MeResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _displayName = $v.displayName;
      _email = $v.email;
      _googleLinked = $v.googleLinked;
      _hasPassword = $v.hasPassword;
      _id = $v.id;
      _recoveryCodesRemaining = $v.recoveryCodesRemaining;
      _role = $v.role;
      _totpEnabled = $v.totpEnabled;
      _totpEnrollmentRequired = $v.totpEnrollmentRequired;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(MeResponse other) {
    _$v = other as _$MeResponse;
  }

  @override
  void update(void Function(MeResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MeResponse build() => _build();

  _$MeResponse _build() {
    final _$result = _$v ??
        _$MeResponse._(
          displayName: displayName,
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'MeResponse', 'email'),
          googleLinked: BuiltValueNullFieldError.checkNotNull(
              googleLinked, r'MeResponse', 'googleLinked'),
          hasPassword: BuiltValueNullFieldError.checkNotNull(
              hasPassword, r'MeResponse', 'hasPassword'),
          id: BuiltValueNullFieldError.checkNotNull(id, r'MeResponse', 'id'),
          recoveryCodesRemaining: recoveryCodesRemaining,
          role: BuiltValueNullFieldError.checkNotNull(
              role, r'MeResponse', 'role'),
          totpEnabled: BuiltValueNullFieldError.checkNotNull(
              totpEnabled, r'MeResponse', 'totpEnabled'),
          totpEnrollmentRequired: BuiltValueNullFieldError.checkNotNull(
              totpEnrollmentRequired, r'MeResponse', 'totpEnrollmentRequired'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
