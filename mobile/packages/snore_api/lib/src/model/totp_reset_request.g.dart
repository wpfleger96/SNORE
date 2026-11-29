// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_reset_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpResetRequest extends TotpResetRequest {
  @override
  final String? code;

  factory _$TotpResetRequest(
          [void Function(TotpResetRequestBuilder)? updates]) =>
      (TotpResetRequestBuilder()..update(updates))._build();

  _$TotpResetRequest._({this.code}) : super._();
  @override
  TotpResetRequest rebuild(void Function(TotpResetRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpResetRequestBuilder toBuilder() =>
      TotpResetRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpResetRequest && code == other.code;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, code.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TotpResetRequest')..add('code', code))
        .toString();
  }
}

class TotpResetRequestBuilder
    implements Builder<TotpResetRequest, TotpResetRequestBuilder> {
  _$TotpResetRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  TotpResetRequestBuilder() {
    TotpResetRequest._defaults(this);
  }

  TotpResetRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpResetRequest other) {
    _$v = other as _$TotpResetRequest;
  }

  @override
  void update(void Function(TotpResetRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpResetRequest build() => _build();

  _$TotpResetRequest _build() {
    final _$result = _$v ??
        _$TotpResetRequest._(
          code: code,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
