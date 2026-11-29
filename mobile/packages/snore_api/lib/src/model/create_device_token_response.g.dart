// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'create_device_token_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$CreateDeviceTokenResponse extends CreateDeviceTokenResponse {
  @override
  final int id;
  @override
  final String token;

  factory _$CreateDeviceTokenResponse(
          [void Function(CreateDeviceTokenResponseBuilder)? updates]) =>
      (CreateDeviceTokenResponseBuilder()..update(updates))._build();

  _$CreateDeviceTokenResponse._({required this.id, required this.token})
      : super._();
  @override
  CreateDeviceTokenResponse rebuild(
          void Function(CreateDeviceTokenResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  CreateDeviceTokenResponseBuilder toBuilder() =>
      CreateDeviceTokenResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is CreateDeviceTokenResponse &&
        id == other.id &&
        token == other.token;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, token.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'CreateDeviceTokenResponse')
          ..add('id', id)
          ..add('token', token))
        .toString();
  }
}

class CreateDeviceTokenResponseBuilder
    implements
        Builder<CreateDeviceTokenResponse, CreateDeviceTokenResponseBuilder> {
  _$CreateDeviceTokenResponse? _$v;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _token;
  String? get token => _$this._token;
  set token(String? token) => _$this._token = token;

  CreateDeviceTokenResponseBuilder() {
    CreateDeviceTokenResponse._defaults(this);
  }

  CreateDeviceTokenResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _id = $v.id;
      _token = $v.token;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(CreateDeviceTokenResponse other) {
    _$v = other as _$CreateDeviceTokenResponse;
  }

  @override
  void update(void Function(CreateDeviceTokenResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  CreateDeviceTokenResponse build() => _build();

  _$CreateDeviceTokenResponse _build() {
    final _$result = _$v ??
        _$CreateDeviceTokenResponse._(
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'CreateDeviceTokenResponse', 'id'),
          token: BuiltValueNullFieldError.checkNotNull(
              token, r'CreateDeviceTokenResponse', 'token'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
