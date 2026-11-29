// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'invite_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$InviteItem extends InviteItem {
  @override
  final DateTime createdAt;
  @override
  final int? createdById;
  @override
  final String email;
  @override
  final DateTime expiresAt;
  @override
  final int id;
  @override
  final String role;

  factory _$InviteItem([void Function(InviteItemBuilder)? updates]) =>
      (InviteItemBuilder()..update(updates))._build();

  _$InviteItem._(
      {required this.createdAt,
      this.createdById,
      required this.email,
      required this.expiresAt,
      required this.id,
      required this.role})
      : super._();
  @override
  InviteItem rebuild(void Function(InviteItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  InviteItemBuilder toBuilder() => InviteItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is InviteItem &&
        createdAt == other.createdAt &&
        createdById == other.createdById &&
        email == other.email &&
        expiresAt == other.expiresAt &&
        id == other.id &&
        role == other.role;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, createdById.hashCode);
    _$hash = $jc(_$hash, email.hashCode);
    _$hash = $jc(_$hash, expiresAt.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, role.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'InviteItem')
          ..add('createdAt', createdAt)
          ..add('createdById', createdById)
          ..add('email', email)
          ..add('expiresAt', expiresAt)
          ..add('id', id)
          ..add('role', role))
        .toString();
  }
}

class InviteItemBuilder implements Builder<InviteItem, InviteItemBuilder> {
  _$InviteItem? _$v;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  int? _createdById;
  int? get createdById => _$this._createdById;
  set createdById(int? createdById) => _$this._createdById = createdById;

  String? _email;
  String? get email => _$this._email;
  set email(String? email) => _$this._email = email;

  DateTime? _expiresAt;
  DateTime? get expiresAt => _$this._expiresAt;
  set expiresAt(DateTime? expiresAt) => _$this._expiresAt = expiresAt;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _role;
  String? get role => _$this._role;
  set role(String? role) => _$this._role = role;

  InviteItemBuilder() {
    InviteItem._defaults(this);
  }

  InviteItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _createdAt = $v.createdAt;
      _createdById = $v.createdById;
      _email = $v.email;
      _expiresAt = $v.expiresAt;
      _id = $v.id;
      _role = $v.role;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(InviteItem other) {
    _$v = other as _$InviteItem;
  }

  @override
  void update(void Function(InviteItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  InviteItem build() => _build();

  _$InviteItem _build() {
    final _$result = _$v ??
        _$InviteItem._(
          createdAt: BuiltValueNullFieldError.checkNotNull(
              createdAt, r'InviteItem', 'createdAt'),
          createdById: createdById,
          email: BuiltValueNullFieldError.checkNotNull(
              email, r'InviteItem', 'email'),
          expiresAt: BuiltValueNullFieldError.checkNotNull(
              expiresAt, r'InviteItem', 'expiresAt'),
          id: BuiltValueNullFieldError.checkNotNull(id, r'InviteItem', 'id'),
          role: BuiltValueNullFieldError.checkNotNull(
              role, r'InviteItem', 'role'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
