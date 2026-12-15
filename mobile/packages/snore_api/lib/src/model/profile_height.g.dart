// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'profile_height.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ProfileHeightSource_Enum _$profileHeightSourceEnum_manual =
    const ProfileHeightSource_Enum._('manual');
const ProfileHeightSource_Enum _$profileHeightSourceEnum_appleHealth =
    const ProfileHeightSource_Enum._('appleHealth');

ProfileHeightSource_Enum _$profileHeightSourceEnumValueOf(String name) {
  switch (name) {
    case 'manual':
      return _$profileHeightSourceEnum_manual;
    case 'appleHealth':
      return _$profileHeightSourceEnum_appleHealth;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ProfileHeightSource_Enum> _$profileHeightSourceEnumValues =
    BuiltSet<ProfileHeightSource_Enum>(const <ProfileHeightSource_Enum>[
  _$profileHeightSourceEnum_manual,
  _$profileHeightSourceEnum_appleHealth,
]);

Serializer<ProfileHeightSource_Enum> _$profileHeightSourceEnumSerializer =
    _$ProfileHeightSource_EnumSerializer();

class _$ProfileHeightSource_EnumSerializer
    implements PrimitiveSerializer<ProfileHeightSource_Enum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'manual': 'manual',
    'appleHealth': 'apple_health',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'manual': 'manual',
    'apple_health': 'appleHealth',
  };

  @override
  final Iterable<Type> types = const <Type>[ProfileHeightSource_Enum];
  @override
  final String wireName = 'ProfileHeightSource_Enum';

  @override
  Object serialize(Serializers serializers, ProfileHeightSource_Enum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ProfileHeightSource_Enum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ProfileHeightSource_Enum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ProfileHeight extends ProfileHeight {
  @override
  final num cm;
  @override
  final ProfileHeightSource_Enum source_;

  factory _$ProfileHeight([void Function(ProfileHeightBuilder)? updates]) =>
      (ProfileHeightBuilder()..update(updates))._build();

  _$ProfileHeight._({required this.cm, required this.source_}) : super._();
  @override
  ProfileHeight rebuild(void Function(ProfileHeightBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ProfileHeightBuilder toBuilder() => ProfileHeightBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ProfileHeight && cm == other.cm && source_ == other.source_;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, cm.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ProfileHeight')
          ..add('cm', cm)
          ..add('source_', source_))
        .toString();
  }
}

class ProfileHeightBuilder
    implements Builder<ProfileHeight, ProfileHeightBuilder> {
  _$ProfileHeight? _$v;

  num? _cm;
  num? get cm => _$this._cm;
  set cm(num? cm) => _$this._cm = cm;

  ProfileHeightSource_Enum? _source_;
  ProfileHeightSource_Enum? get source_ => _$this._source_;
  set source_(ProfileHeightSource_Enum? source_) => _$this._source_ = source_;

  ProfileHeightBuilder() {
    ProfileHeight._defaults(this);
  }

  ProfileHeightBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _cm = $v.cm;
      _source_ = $v.source_;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ProfileHeight other) {
    _$v = other as _$ProfileHeight;
  }

  @override
  void update(void Function(ProfileHeightBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ProfileHeight build() => _build();

  _$ProfileHeight _build() {
    final _$result = _$v ??
        _$ProfileHeight._(
          cm: BuiltValueNullFieldError.checkNotNull(cm, r'ProfileHeight', 'cm'),
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'ProfileHeight', 'source_'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
