// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'invite_redeem_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$InviteRedeemRequest extends InviteRedeemRequest {
  @override
  final String password;
  @override
  final String token;

  factory _$InviteRedeemRequest(
          [void Function(InviteRedeemRequestBuilder)? updates]) =>
      (InviteRedeemRequestBuilder()..update(updates))._build();

  _$InviteRedeemRequest._({required this.password, required this.token})
      : super._();
  @override
  InviteRedeemRequest rebuild(
          void Function(InviteRedeemRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  InviteRedeemRequestBuilder toBuilder() =>
      InviteRedeemRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is InviteRedeemRequest &&
        password == other.password &&
        token == other.token;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, password.hashCode);
    _$hash = $jc(_$hash, token.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'InviteRedeemRequest')
          ..add('password', password)
          ..add('token', token))
        .toString();
  }
}

class InviteRedeemRequestBuilder
    implements Builder<InviteRedeemRequest, InviteRedeemRequestBuilder> {
  _$InviteRedeemRequest? _$v;

  String? _password;
  String? get password => _$this._password;
  set password(String? password) => _$this._password = password;

  String? _token;
  String? get token => _$this._token;
  set token(String? token) => _$this._token = token;

  InviteRedeemRequestBuilder() {
    InviteRedeemRequest._defaults(this);
  }

  InviteRedeemRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _password = $v.password;
      _token = $v.token;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(InviteRedeemRequest other) {
    _$v = other as _$InviteRedeemRequest;
  }

  @override
  void update(void Function(InviteRedeemRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  InviteRedeemRequest build() => _build();

  _$InviteRedeemRequest _build() {
    final _$result = _$v ??
        _$InviteRedeemRequest._(
          password: BuiltValueNullFieldError.checkNotNull(
              password, r'InviteRedeemRequest', 'password'),
          token: BuiltValueNullFieldError.checkNotNull(
              token, r'InviteRedeemRequest', 'token'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
