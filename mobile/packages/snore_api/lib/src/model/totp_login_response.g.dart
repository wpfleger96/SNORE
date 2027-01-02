// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_login_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpLoginResponse extends TotpLoginResponse {
  @override
  final String? appRedirect;
  @override
  final String message;

  factory _$TotpLoginResponse(
          [void Function(TotpLoginResponseBuilder)? updates]) =>
      (TotpLoginResponseBuilder()..update(updates))._build();

  _$TotpLoginResponse._({this.appRedirect, required this.message}) : super._();
  @override
  TotpLoginResponse rebuild(void Function(TotpLoginResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpLoginResponseBuilder toBuilder() =>
      TotpLoginResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpLoginResponse &&
        appRedirect == other.appRedirect &&
        message == other.message;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, appRedirect.hashCode);
    _$hash = $jc(_$hash, message.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TotpLoginResponse')
          ..add('appRedirect', appRedirect)
          ..add('message', message))
        .toString();
  }
}

class TotpLoginResponseBuilder
    implements Builder<TotpLoginResponse, TotpLoginResponseBuilder> {
  _$TotpLoginResponse? _$v;

  String? _appRedirect;
  String? get appRedirect => _$this._appRedirect;
  set appRedirect(String? appRedirect) => _$this._appRedirect = appRedirect;

  String? _message;
  String? get message => _$this._message;
  set message(String? message) => _$this._message = message;

  TotpLoginResponseBuilder() {
    TotpLoginResponse._defaults(this);
  }

  TotpLoginResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _appRedirect = $v.appRedirect;
      _message = $v.message;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpLoginResponse other) {
    _$v = other as _$TotpLoginResponse;
  }

  @override
  void update(void Function(TotpLoginResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpLoginResponse build() => _build();

  _$TotpLoginResponse _build() {
    final _$result = _$v ??
        _$TotpLoginResponse._(
          appRedirect: appRedirect,
          message: BuiltValueNullFieldError.checkNotNull(
              message, r'TotpLoginResponse', 'message'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
