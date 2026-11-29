// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'exchange_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ExchangeRequest extends ExchangeRequest {
  @override
  final String code;
  @override
  final String codeVerifier;
  @override
  final String name;

  factory _$ExchangeRequest([void Function(ExchangeRequestBuilder)? updates]) =>
      (ExchangeRequestBuilder()..update(updates))._build();

  _$ExchangeRequest._(
      {required this.code, required this.codeVerifier, required this.name})
      : super._();
  @override
  ExchangeRequest rebuild(void Function(ExchangeRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ExchangeRequestBuilder toBuilder() => ExchangeRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ExchangeRequest &&
        code == other.code &&
        codeVerifier == other.codeVerifier &&
        name == other.name;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, code.hashCode);
    _$hash = $jc(_$hash, codeVerifier.hashCode);
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ExchangeRequest')
          ..add('code', code)
          ..add('codeVerifier', codeVerifier)
          ..add('name', name))
        .toString();
  }
}

class ExchangeRequestBuilder
    implements Builder<ExchangeRequest, ExchangeRequestBuilder> {
  _$ExchangeRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  String? _codeVerifier;
  String? get codeVerifier => _$this._codeVerifier;
  set codeVerifier(String? codeVerifier) => _$this._codeVerifier = codeVerifier;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  ExchangeRequestBuilder() {
    ExchangeRequest._defaults(this);
  }

  ExchangeRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _codeVerifier = $v.codeVerifier;
      _name = $v.name;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ExchangeRequest other) {
    _$v = other as _$ExchangeRequest;
  }

  @override
  void update(void Function(ExchangeRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ExchangeRequest build() => _build();

  _$ExchangeRequest _build() {
    final _$result = _$v ??
        _$ExchangeRequest._(
          code: BuiltValueNullFieldError.checkNotNull(
              code, r'ExchangeRequest', 'code'),
          codeVerifier: BuiltValueNullFieldError.checkNotNull(
              codeVerifier, r'ExchangeRequest', 'codeVerifier'),
          name: BuiltValueNullFieldError.checkNotNull(
              name, r'ExchangeRequest', 'name'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
