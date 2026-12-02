// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_confirm_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpConfirmRequest extends TotpConfirmRequest {
  @override
  final String code;

  factory _$TotpConfirmRequest(
          [void Function(TotpConfirmRequestBuilder)? updates]) =>
      (TotpConfirmRequestBuilder()..update(updates))._build();

  _$TotpConfirmRequest._({required this.code}) : super._();
  @override
  TotpConfirmRequest rebuild(
          void Function(TotpConfirmRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpConfirmRequestBuilder toBuilder() =>
      TotpConfirmRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpConfirmRequest && code == other.code;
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
    return (newBuiltValueToStringHelper(r'TotpConfirmRequest')
          ..add('code', code))
        .toString();
  }
}

class TotpConfirmRequestBuilder
    implements Builder<TotpConfirmRequest, TotpConfirmRequestBuilder> {
  _$TotpConfirmRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  TotpConfirmRequestBuilder() {
    TotpConfirmRequest._defaults(this);
  }

  TotpConfirmRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpConfirmRequest other) {
    _$v = other as _$TotpConfirmRequest;
  }

  @override
  void update(void Function(TotpConfirmRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpConfirmRequest build() => _build();

  _$TotpConfirmRequest _build() {
    final _$result = _$v ??
        _$TotpConfirmRequest._(
          code: BuiltValueNullFieldError.checkNotNull(
              code, r'TotpConfirmRequest', 'code'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
