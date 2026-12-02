// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'invite_created_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$InviteCreatedResponse extends InviteCreatedResponse {
  @override
  final String email;
  @override
  final DateTime expiresAt;
  @override
  final int id;
  @override
  final String inviteUrl;
  @override
  final String role;

  factory _$InviteCreatedResponse(
          [void Function(InviteCreatedResponseBuilder)? updates]) =>
      (InviteCreatedResponseBuilder()..update(updates))._build();

  _$InviteCreatedResponse._(
      {required this.email,
      required this.expiresAt,
      required this.id,
      required this.inviteUrl,
      required this.role})
      : super._();
  @override
  InviteCreatedResponse rebuild(
          void Function(InviteCreatedResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  InviteCreatedResponseBuilder toBuilder() =>
      InviteCreatedResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is InviteCreatedResponse &&
        email == other.email &&
        expiresAt == other.expiresAt &&
        id == other.id &&
        inviteUrl == other.inviteUrl &&
        role == other.role;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, expiresAt.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, inviteUrl.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'InviteCreatedResponse')
          ..add('email', email)
          ..add('expiresAt', expiresAt)
          ..add('id', id)
          ..add('inviteUrl', inviteUrl)
          ..add('role', role))
        .toString();
  }
}

class InviteCreatedResponseBuilder
    implements Builder<InviteCreatedResponse, InviteCreatedResponseBuilder> {
  _$InviteCreatedResponse? _$v;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  DateTime? _expiresAt;
  DateTime? get expiresAt => _$this._expiresAt;
  set expiresAt(DateTime? expiresAt) => _$this._expiresAt = expiresAt;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _inviteUrl;
  String? get inviteUrl => _$this._inviteUrl;
  set inviteUrl(String? inviteUrl) => _$this._inviteUrl = inviteUrl;

  String? _role;
  String? get role => _$this._role;
  set role(String? role) => _$this._role = role;

  InviteCreatedResponseBuilder() {
    InviteCreatedResponse._defaults(this);
  }

  InviteCreatedResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _email = $v.email;
      _expiresAt = $v.expiresAt;
      _id = $v.id;
      _inviteUrl = $v.inviteUrl;
      _role = $v.role;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(InviteCreatedResponse other) {
    _$v = other as _$InviteCreatedResponse;
  }

  @override
  void update(void Function(InviteCreatedResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  InviteCreatedResponse build() => _build();

  _$InviteCreatedResponse _build() {
    final _$result = _$v ??
        _$InviteCreatedResponse._(
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'InviteCreatedResponse', 'email'),
          expiresAt: BuiltValueNullFieldError.checkNotNull(
              expiresAt, r'InviteCreatedResponse', 'expiresAt'),
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'InviteCreatedResponse', 'id'),
          inviteUrl: BuiltValueNullFieldError.checkNotNull(
              inviteUrl, r'InviteCreatedResponse', 'inviteUrl'),
          role: BuiltValueNullFieldError.checkNotNull(
              role, r'InviteCreatedResponse', 'role'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
