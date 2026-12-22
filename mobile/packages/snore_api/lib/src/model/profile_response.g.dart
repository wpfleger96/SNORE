// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'profile_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ProfileResponse extends ProfileResponse {
  @override
  final DateTime createdAt;
  @override
  final ProfileHeight? height;
  @override
  final num? heightCm;
  @override
  final int id;
  @override
  final bool isDefault;
  @override
  final String name;
  @override
  final String? timezone;
  @override
  final int userId;
  @override
  final JournalWeight? weight;

  factory _$ProfileResponse([void Function(ProfileResponseBuilder)? updates]) =>
      (ProfileResponseBuilder()..update(updates))._build();

  _$ProfileResponse._(
      {required this.createdAt,
      this.height,
      this.heightCm,
      required this.id,
      required this.isDefault,
      required this.name,
      this.timezone,
      required this.userId,
      this.weight})
      : super._();
  @override
  ProfileResponse rebuild(void Function(ProfileResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ProfileResponseBuilder toBuilder() => ProfileResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ProfileResponse &&
        createdAt == other.createdAt &&
        height == other.height &&
        heightCm == other.heightCm &&
        id == other.id &&
        isDefault == other.isDefault &&
        name == other.name &&
        timezone == other.timezone &&
        userId == other.userId &&
        weight == other.weight;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, height.hashCode);
    _$hash = $jc(_$hash, heightCm.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, isDefault.hashCode);
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jc(_$hash, timezone.hashCode);
    _$hash = $jc(_$hash, userId.hashCode);
    _$hash = $jc(_$hash, weight.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ProfileResponse')
          ..add('createdAt', createdAt)
          ..add('height', height)
          ..add('heightCm', heightCm)
          ..add('id', id)
          ..add('isDefault', isDefault)
          ..add('name', name)
          ..add('timezone', timezone)
          ..add('userId', userId)
          ..add('weight', weight))
        .toString();
  }
}

class ProfileResponseBuilder
    implements Builder<ProfileResponse, ProfileResponseBuilder> {
  _$ProfileResponse? _$v;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  ProfileHeightBuilder? _height;
  ProfileHeightBuilder get height => _$this._height ??= ProfileHeightBuilder();
  set height(ProfileHeightBuilder? height) => _$this._height = height;

  num? _heightCm;
  num? get heightCm => _$this._heightCm;
  set heightCm(num? heightCm) => _$this._heightCm = heightCm;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  bool? _isDefault;
  bool? get isDefault => _$this._isDefault;
  set isDefault(bool? isDefault) => _$this._isDefault = isDefault;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  String? _timezone;
  String? get timezone => _$this._timezone;
  set timezone(String? timezone) => _$this._timezone = timezone;

  int? _userId;
  int? get userId => _$this._userId;
  set userId(int? userId) => _$this._userId = userId;

  JournalWeightBuilder? _weight;
  JournalWeightBuilder get weight => _$this._weight ??= JournalWeightBuilder();
  set weight(JournalWeightBuilder? weight) => _$this._weight = weight;

  ProfileResponseBuilder() {
    ProfileResponse._defaults(this);
  }

  ProfileResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _createdAt = $v.createdAt;
      _height = $v.height?.toBuilder();
      _heightCm = $v.heightCm;
      _id = $v.id;
      _isDefault = $v.isDefault;
      _name = $v.name;
      _timezone = $v.timezone;
      _userId = $v.userId;
      _weight = $v.weight?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ProfileResponse other) {
    _$v = other as _$ProfileResponse;
  }

  @override
  void update(void Function(ProfileResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ProfileResponse build() => _build();

  _$ProfileResponse _build() {
    _$ProfileResponse _$result;
    try {
      _$result = _$v ??
          _$ProfileResponse._(
            createdAt: BuiltValueNullFieldError.checkNotNull(
                createdAt, r'ProfileResponse', 'createdAt'),
            height: _height?.build(),
            heightCm: heightCm,
            id: BuiltValueNullFieldError.checkNotNull(
                id, r'ProfileResponse', 'id'),
            isDefault: BuiltValueNullFieldError.checkNotNull(
                isDefault, r'ProfileResponse', 'isDefault'),
            name: BuiltValueNullFieldError.checkNotNull(
                name, r'ProfileResponse', 'name'),
            timezone: timezone,
            userId: BuiltValueNullFieldError.checkNotNull(
                userId, r'ProfileResponse', 'userId'),
            weight: _weight?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'height';
        _height?.build();

        _$failedField = 'weight';
        _weight?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ProfileResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
