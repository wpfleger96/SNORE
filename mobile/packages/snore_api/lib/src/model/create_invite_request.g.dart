// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'create_invite_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const CreateInviteRequestRoleEnum _$createInviteRequestRoleEnum_admin =
    const CreateInviteRequestRoleEnum._('admin');
const CreateInviteRequestRoleEnum _$createInviteRequestRoleEnum_member =
    const CreateInviteRequestRoleEnum._('member');

CreateInviteRequestRoleEnum _$createInviteRequestRoleEnumValueOf(String name) {
  switch (name) {
    case 'admin':
      return _$createInviteRequestRoleEnum_admin;
    case 'member':
      return _$createInviteRequestRoleEnum_member;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<CreateInviteRequestRoleEnum>
    _$createInviteRequestRoleEnumValues =
    BuiltSet<CreateInviteRequestRoleEnum>(const <CreateInviteRequestRoleEnum>[
  _$createInviteRequestRoleEnum_admin,
  _$createInviteRequestRoleEnum_member,
]);

Serializer<CreateInviteRequestRoleEnum>
    _$createInviteRequestRoleEnumSerializer =
    _$CreateInviteRequestRoleEnumSerializer();

class _$CreateInviteRequestRoleEnumSerializer
    implements PrimitiveSerializer<CreateInviteRequestRoleEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'admin': 'admin',
    'member': 'member',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'admin': 'admin',
    'member': 'member',
  };

  @override
  final Iterable<Type> types = const <Type>[CreateInviteRequestRoleEnum];
  @override
  final String wireName = 'CreateInviteRequestRoleEnum';

  @override
  Object serialize(Serializers serializers, CreateInviteRequestRoleEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  CreateInviteRequestRoleEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      CreateInviteRequestRoleEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$CreateInviteRequest extends CreateInviteRequest {
  @override
  final String email;
  @override
  final CreateInviteRequestRoleEnum? role;
  @override
  final int? ttlDays;

  factory _$CreateInviteRequest(
          [void Function(CreateInviteRequestBuilder)? updates]) =>
      (CreateInviteRequestBuilder()..update(updates))._build();

  _$CreateInviteRequest._({required this.email, this.role, this.ttlDays})
      : super._();
  @override
  CreateInviteRequest rebuild(
          void Function(CreateInviteRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  CreateInviteRequestBuilder toBuilder() =>
      CreateInviteRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is CreateInviteRequest &&
        email == other.email &&
        role == other.role &&
        ttlDays == other.ttlDays;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jc(_$hash, ttlDays.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'CreateInviteRequest')
          ..add('email', email)
          ..add('role', role)
          ..add('ttlDays', ttlDays))
        .toString();
  }
}

class CreateInviteRequestBuilder
    implements Builder<CreateInviteRequest, CreateInviteRequestBuilder> {
  _$CreateInviteRequest? _$v;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  CreateInviteRequestRoleEnum? _role;
  CreateInviteRequestRoleEnum? get role => _$this._role;
  set role(CreateInviteRequestRoleEnum? role) => _$this._role = role;

  int? _ttlDays;
  int? get ttlDays => _$this._ttlDays;
  set ttlDays(int? ttlDays) => _$this._ttlDays = ttlDays;

  CreateInviteRequestBuilder() {
    CreateInviteRequest._defaults(this);
  }

  CreateInviteRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _email = $v.email;
      _role = $v.role;
      _ttlDays = $v.ttlDays;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(CreateInviteRequest other) {
    _$v = other as _$CreateInviteRequest;
  }

  @override
  void update(void Function(CreateInviteRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  CreateInviteRequest build() => _build();

  _$CreateInviteRequest _build() {
    final _$result = _$v ??
        _$CreateInviteRequest._(
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'CreateInviteRequest', 'email'),
          role: role,
          ttlDays: ttlDays,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
