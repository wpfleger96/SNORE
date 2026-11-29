// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'auth_status_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AuthStatusResponse extends AuthStatusResponse {
  @override
  final int? activeProfileId;
  @override
  final String authMode;
  @override
  final bool authenticated;
  @override
  final bool? demoAvailable;
  @override
  final BuiltList<ProfileInfo>? profiles;
  @override
  final bool? totpEnrollmentRequired;
  @override
  final UserInfo? user;

  factory _$AuthStatusResponse(
          [void Function(AuthStatusResponseBuilder)? updates]) =>
      (AuthStatusResponseBuilder()..update(updates))._build();

  _$AuthStatusResponse._(
      {this.activeProfileId,
      required this.authMode,
      required this.authenticated,
      this.demoAvailable,
      this.profiles,
      this.totpEnrollmentRequired,
      this.user})
      : super._();
  @override
  AuthStatusResponse rebuild(
          void Function(AuthStatusResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AuthStatusResponseBuilder toBuilder() =>
      AuthStatusResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AuthStatusResponse &&
        activeProfileId == other.activeProfileId &&
        authMode == other.authMode &&
        authenticated == other.authenticated &&
        demoAvailable == other.demoAvailable &&
        profiles == other.profiles &&
        totpEnrollmentRequired == other.totpEnrollmentRequired &&
        user == other.user;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, activeProfileId.hashCode);
    _$hash = $jc(_$hash, authMode.hashCode);
    _$hash = $jc(_$hash, authenticated.hashCode);
    _$hash = $jc(_$hash, demoAvailable.hashCode);
    _$hash = $jc(_$hash, profiles.hashCode);
    _$hash = $jc(_$hash, totpEnrollmentRequired.hashCode);
    _$hash = $jc(_$hash, user.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AuthStatusResponse')
          ..add('activeProfileId', activeProfileId)
          ..add('authMode', authMode)
          ..add('authenticated', authenticated)
          ..add('demoAvailable', demoAvailable)
          ..add('profiles', profiles)
          ..add('totpEnrollmentRequired', totpEnrollmentRequired)
          ..add('user', user))
        .toString();
  }
}

class AuthStatusResponseBuilder
    implements Builder<AuthStatusResponse, AuthStatusResponseBuilder> {
  _$AuthStatusResponse? _$v;

  int? _activeProfileId;
  int? get activeProfileId => _$this._activeProfileId;
  set activeProfileId(int? activeProfileId) =>
      _$this._activeProfileId = activeProfileId;

  String? _authMode;
  String? get authMode => _$this._authMode;
  set authMode(String? authMode) => _$this._authMode = authMode;

  bool? _authenticated;
  bool? get authenticated => _$this._authenticated;
  set authenticated(bool? authenticated) =>
      _$this._authenticated = authenticated;

  bool? _demoAvailable;
  bool? get demoAvailable => _$this._demoAvailable;
  set demoAvailable(bool? demoAvailable) =>
      _$this._demoAvailable = demoAvailable;

  ListBuilder<ProfileInfo>? _profiles;
  ListBuilder<ProfileInfo> get profiles =>
      _$this._profiles ??= ListBuilder<ProfileInfo>();
  set profiles(ListBuilder<ProfileInfo>? profiles) =>
      _$this._profiles = profiles;

  bool? _totpEnrollmentRequired;
  bool? get totpEnrollmentRequired => _$this._totpEnrollmentRequired;
  set totpEnrollmentRequired(bool? totpEnrollmentRequired) =>
      _$this._totpEnrollmentRequired = totpEnrollmentRequired;

  UserInfoBuilder? _user;
  UserInfoBuilder get user => _$this._user ??= UserInfoBuilder();
  set user(UserInfoBuilder? user) => _$this._user = user;

  AuthStatusResponseBuilder() {
    AuthStatusResponse._defaults(this);
  }

  AuthStatusResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _activeProfileId = $v.activeProfileId;
      _authMode = $v.authMode;
      _authenticated = $v.authenticated;
      _demoAvailable = $v.demoAvailable;
      _profiles = $v.profiles?.toBuilder();
      _totpEnrollmentRequired = $v.totpEnrollmentRequired;
      _user = $v.user?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AuthStatusResponse other) {
    _$v = other as _$AuthStatusResponse;
  }

  @override
  void update(void Function(AuthStatusResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AuthStatusResponse build() => _build();

  _$AuthStatusResponse _build() {
    _$AuthStatusResponse _$result;
    try {
      _$result = _$v ??
          _$AuthStatusResponse._(
            activeProfileId: activeProfileId,
            authMode: BuiltValueNullFieldError.checkNotNull(
                authMode, r'AuthStatusResponse', 'authMode'),
            authenticated: BuiltValueNullFieldError.checkNotNull(
                authenticated, r'AuthStatusResponse', 'authenticated'),
            demoAvailable: demoAvailable,
            profiles: _profiles?.build(),
            totpEnrollmentRequired: totpEnrollmentRequired,
            user: _user?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'profiles';
        _profiles?.build();

        _$failedField = 'user';
        _user?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AuthStatusResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
