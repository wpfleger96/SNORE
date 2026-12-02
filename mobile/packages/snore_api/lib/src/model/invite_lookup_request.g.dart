// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'invite_lookup_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$InviteLookupRequest extends InviteLookupRequest {
  @override
  final String token;

  factory _$InviteLookupRequest(
          [void Function(InviteLookupRequestBuilder)? updates]) =>
      (InviteLookupRequestBuilder()..update(updates))._build();

  _$InviteLookupRequest._({required this.token}) : super._();
  @override
  InviteLookupRequest rebuild(
          void Function(InviteLookupRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  InviteLookupRequestBuilder toBuilder() =>
      InviteLookupRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is InviteLookupRequest && token == other.token;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, token.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'InviteLookupRequest')
          ..add('token', token))
        .toString();
  }
}

class InviteLookupRequestBuilder
    implements Builder<InviteLookupRequest, InviteLookupRequestBuilder> {
  _$InviteLookupRequest? _$v;

  String? _token;
  String? get token => _$this._token;
  set token(String? token) => _$this._token = token;

  InviteLookupRequestBuilder() {
    InviteLookupRequest._defaults(this);
  }

  InviteLookupRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _token = $v.token;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(InviteLookupRequest other) {
    _$v = other as _$InviteLookupRequest;
  }

  @override
  void update(void Function(InviteLookupRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  InviteLookupRequest build() => _build();

  _$InviteLookupRequest _build() {
    final _$result = _$v ??
        _$InviteLookupRequest._(
          token: BuiltValueNullFieldError.checkNotNull(
              token, r'InviteLookupRequest', 'token'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
