// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'invite_info_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$InviteInfoResponse extends InviteInfoResponse {
  @override
  final String email;
  @override
  final bool valid;

  factory _$InviteInfoResponse(
          [void Function(InviteInfoResponseBuilder)? updates]) =>
      (InviteInfoResponseBuilder()..update(updates))._build();

  _$InviteInfoResponse._({required this.email, required this.valid})
      : super._();
  @override
  InviteInfoResponse rebuild(
          void Function(InviteInfoResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  InviteInfoResponseBuilder toBuilder() =>
      InviteInfoResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is InviteInfoResponse &&
        email == other.email &&
        valid == other.valid;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, valid.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'InviteInfoResponse')
          ..add('email', email)
          ..add('valid', valid))
        .toString();
  }
}

class InviteInfoResponseBuilder
    implements Builder<InviteInfoResponse, InviteInfoResponseBuilder> {
  _$InviteInfoResponse? _$v;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  bool? _valid;
  bool? get valid => _$this._valid;
  set valid(bool? valid) => _$this._valid = valid;

  InviteInfoResponseBuilder() {
    InviteInfoResponse._defaults(this);
  }

  InviteInfoResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _email = $v.email;
      _valid = $v.valid;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(InviteInfoResponse other) {
    _$v = other as _$InviteInfoResponse;
  }

  @override
  void update(void Function(InviteInfoResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  InviteInfoResponse build() => _build();

  _$InviteInfoResponse _build() {
    final _$result = _$v ??
        _$InviteInfoResponse._(
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'InviteInfoResponse', 'email'),
          valid: BuiltValueNullFieldError.checkNotNull(
              valid, r'InviteInfoResponse', 'valid'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
