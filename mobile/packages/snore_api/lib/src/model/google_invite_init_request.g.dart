// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'google_invite_init_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$GoogleInviteInitRequest extends GoogleInviteInitRequest {
  @override
  final String token;

  factory _$GoogleInviteInitRequest(
          [void Function(GoogleInviteInitRequestBuilder)? updates]) =>
      (GoogleInviteInitRequestBuilder()..update(updates))._build();

  _$GoogleInviteInitRequest._({required this.token}) : super._();
  @override
  GoogleInviteInitRequest rebuild(
          void Function(GoogleInviteInitRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  GoogleInviteInitRequestBuilder toBuilder() =>
      GoogleInviteInitRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is GoogleInviteInitRequest && token == other.token;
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
    return (newBuiltValueToStringHelper(r'GoogleInviteInitRequest')
          ..add('token', token))
        .toString();
  }
}

class GoogleInviteInitRequestBuilder
    implements
        Builder<GoogleInviteInitRequest, GoogleInviteInitRequestBuilder> {
  _$GoogleInviteInitRequest? _$v;

  String? _token;
  String? get token => _$this._token;
  set token(String? token) => _$this._token = token;

  GoogleInviteInitRequestBuilder() {
    GoogleInviteInitRequest._defaults(this);
  }

  GoogleInviteInitRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _token = $v.token;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(GoogleInviteInitRequest other) {
    _$v = other as _$GoogleInviteInitRequest;
  }

  @override
  void update(void Function(GoogleInviteInitRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  GoogleInviteInitRequest build() => _build();

  _$GoogleInviteInitRequest _build() {
    final _$result = _$v ??
        _$GoogleInviteInitRequest._(
          token: BuiltValueNullFieldError.checkNotNull(
              token, r'GoogleInviteInitRequest', 'token'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
