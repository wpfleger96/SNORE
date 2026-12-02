// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'patch_user_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const PatchUserRequestRoleEnum _$patchUserRequestRoleEnum_admin =
    const PatchUserRequestRoleEnum._('admin');
const PatchUserRequestRoleEnum _$patchUserRequestRoleEnum_member =
    const PatchUserRequestRoleEnum._('member');
const PatchUserRequestRoleEnum _$patchUserRequestRoleEnum_demo =
    const PatchUserRequestRoleEnum._('demo');

PatchUserRequestRoleEnum _$patchUserRequestRoleEnumValueOf(String name) {
  switch (name) {
    case 'admin':
      return _$patchUserRequestRoleEnum_admin;
    case 'member':
      return _$patchUserRequestRoleEnum_member;
    case 'demo':
      return _$patchUserRequestRoleEnum_demo;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<PatchUserRequestRoleEnum> _$patchUserRequestRoleEnumValues =
    BuiltSet<PatchUserRequestRoleEnum>(const <PatchUserRequestRoleEnum>[
  _$patchUserRequestRoleEnum_admin,
  _$patchUserRequestRoleEnum_member,
  _$patchUserRequestRoleEnum_demo,
]);

Serializer<PatchUserRequestRoleEnum> _$patchUserRequestRoleEnumSerializer =
    _$PatchUserRequestRoleEnumSerializer();

class _$PatchUserRequestRoleEnumSerializer
    implements PrimitiveSerializer<PatchUserRequestRoleEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'admin': 'admin',
    'member': 'member',
    'demo': 'demo',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'admin': 'admin',
    'member': 'member',
    'demo': 'demo',
  };

  @override
  final Iterable<Type> types = const <Type>[PatchUserRequestRoleEnum];
  @override
  final String wireName = 'PatchUserRequestRoleEnum';

  @override
  Object serialize(Serializers serializers, PatchUserRequestRoleEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  PatchUserRequestRoleEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      PatchUserRequestRoleEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$PatchUserRequest extends PatchUserRequest {
  @override
  final String? displayName;
  @override
  final PatchUserRequestRoleEnum? role;

  factory _$PatchUserRequest(
          [void Function(PatchUserRequestBuilder)? updates]) =>
      (PatchUserRequestBuilder()..update(updates))._build();

  _$PatchUserRequest._({this.displayName, this.role}) : super._();
  @override
  PatchUserRequest rebuild(void Function(PatchUserRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PatchUserRequestBuilder toBuilder() =>
      PatchUserRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PatchUserRequest &&
        displayName == other.displayName &&
        role == other.role;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PatchUserRequest')
          ..add('displayName', displayName)
          ..add('role', role))
        .toString();
  }
}

class PatchUserRequestBuilder
    implements Builder<PatchUserRequest, PatchUserRequestBuilder> {
  _$PatchUserRequest? _$v;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  PatchUserRequestRoleEnum? _role;
  PatchUserRequestRoleEnum? get role => _$this._role;
  set role(PatchUserRequestRoleEnum? role) => _$this._role = role;

  PatchUserRequestBuilder() {
    PatchUserRequest._defaults(this);
  }

  PatchUserRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _displayName = $v.displayName;
      _role = $v.role;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PatchUserRequest other) {
    _$v = other as _$PatchUserRequest;
  }

  @override
  void update(void Function(PatchUserRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PatchUserRequest build() => _build();

  _$PatchUserRequest _build() {
    final _$result = _$v ??
        _$PatchUserRequest._(
          displayName: displayName,
          role: role,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
