// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_disable_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpDisableRequest extends TotpDisableRequest {
  @override
  final String code;
  @override
  final String password;

  factory _$TotpDisableRequest(
          [void Function(TotpDisableRequestBuilder)? updates]) =>
      (TotpDisableRequestBuilder()..update(updates))._build();

  _$TotpDisableRequest._({required this.code, required this.password})
      : super._();
  @override
  TotpDisableRequest rebuild(
          void Function(TotpDisableRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpDisableRequestBuilder toBuilder() =>
      TotpDisableRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpDisableRequest &&
        code == other.code &&
        password == other.password;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, code.hashCode);
    _$hash = $jc(_$hash, password.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TotpDisableRequest')
          ..add('code', code)
          ..add('password', password))
        .toString();
  }
}

class TotpDisableRequestBuilder
    implements Builder<TotpDisableRequest, TotpDisableRequestBuilder> {
  _$TotpDisableRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  String? _password;
  String? get password => _$this._password;
  set password(String? password) => _$this._password = password;

  TotpDisableRequestBuilder() {
    TotpDisableRequest._defaults(this);
  }

  TotpDisableRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _password = $v.password;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpDisableRequest other) {
    _$v = other as _$TotpDisableRequest;
  }

  @override
  void update(void Function(TotpDisableRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpDisableRequest build() => _build();

  _$TotpDisableRequest _build() {
    final _$result = _$v ??
        _$TotpDisableRequest._(
          code: BuiltValueNullFieldError.checkNotNull(
              code, r'TotpDisableRequest', 'code'),
          password: BuiltValueNullFieldError.checkNotNull(
              password, r'TotpDisableRequest', 'password'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
