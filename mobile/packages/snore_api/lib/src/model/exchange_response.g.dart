// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'exchange_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ExchangeResponse extends ExchangeResponse {
  @override
  final int? id;
  @override
  final String? token;
  @override
  final bool? totpEnrollmentRequired;

  factory _$ExchangeResponse(
          [void Function(ExchangeResponseBuilder)? updates]) =>
      (ExchangeResponseBuilder()..update(updates))._build();

  _$ExchangeResponse._({this.id, this.token, this.totpEnrollmentRequired})
      : super._();
  @override
  ExchangeResponse rebuild(void Function(ExchangeResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ExchangeResponseBuilder toBuilder() =>
      ExchangeResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ExchangeResponse &&
        id == other.id &&
        token == other.token &&
        totpEnrollmentRequired == other.totpEnrollmentRequired;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, token.hashCode);
    _$hash = $jc(_$hash, totpEnrollmentRequired.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ExchangeResponse')
          ..add('id', id)
          ..add('token', token)
          ..add('totpEnrollmentRequired', totpEnrollmentRequired))
        .toString();
  }
}

class ExchangeResponseBuilder
    implements Builder<ExchangeResponse, ExchangeResponseBuilder> {
  _$ExchangeResponse? _$v;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _token;
  String? get token => _$this._token;
  set token(String? token) => _$this._token = token;

  bool? _totpEnrollmentRequired;
  bool? get totpEnrollmentRequired => _$this._totpEnrollmentRequired;
  set totpEnrollmentRequired(bool? totpEnrollmentRequired) =>
      _$this._totpEnrollmentRequired = totpEnrollmentRequired;

  ExchangeResponseBuilder() {
    ExchangeResponse._defaults(this);
  }

  ExchangeResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _id = $v.id;
      _token = $v.token;
      _totpEnrollmentRequired = $v.totpEnrollmentRequired;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ExchangeResponse other) {
    _$v = other as _$ExchangeResponse;
  }

  @override
  void update(void Function(ExchangeResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ExchangeResponse build() => _build();

  _$ExchangeResponse _build() {
    final _$result = _$v ??
        _$ExchangeResponse._(
          id: id,
          token: token,
          totpEnrollmentRequired: totpEnrollmentRequired,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
