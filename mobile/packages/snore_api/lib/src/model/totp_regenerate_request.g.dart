// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_regenerate_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpRegenerateRequest extends TotpRegenerateRequest {
  @override
  final String code;

  factory _$TotpRegenerateRequest(
          [void Function(TotpRegenerateRequestBuilder)? updates]) =>
      (TotpRegenerateRequestBuilder()..update(updates))._build();

  _$TotpRegenerateRequest._({required this.code}) : super._();
  @override
  TotpRegenerateRequest rebuild(
          void Function(TotpRegenerateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpRegenerateRequestBuilder toBuilder() =>
      TotpRegenerateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpRegenerateRequest && code == other.code;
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
    return (newBuiltValueToStringHelper(r'TotpRegenerateRequest')
          ..add('code', code))
        .toString();
  }
}

class TotpRegenerateRequestBuilder
    implements Builder<TotpRegenerateRequest, TotpRegenerateRequestBuilder> {
  _$TotpRegenerateRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  TotpRegenerateRequestBuilder() {
    TotpRegenerateRequest._defaults(this);
  }

  TotpRegenerateRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpRegenerateRequest other) {
    _$v = other as _$TotpRegenerateRequest;
  }

  @override
  void update(void Function(TotpRegenerateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpRegenerateRequest build() => _build();

  _$TotpRegenerateRequest _build() {
    final _$result = _$v ??
        _$TotpRegenerateRequest._(
          code: BuiltValueNullFieldError.checkNotNull(
              code, r'TotpRegenerateRequest', 'code'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
