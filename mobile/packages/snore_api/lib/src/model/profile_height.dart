//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'profile_height.g.dart';

/// The profile height BMI uses and where it came from.
///
/// Properties:
/// * [cm]
/// * [source_]
@BuiltValue()
abstract class ProfileHeight
    implements Built<ProfileHeight, ProfileHeightBuilder> {
  @BuiltValueField(wireName: r'cm')
  num get cm;

  @BuiltValueField(wireName: r'source')
  ProfileHeightSource_Enum get source_;
  // enum source_Enum {  manual,  apple_health,  };

  ProfileHeight._();

  factory ProfileHeight([void updates(ProfileHeightBuilder b)]) =
      _$ProfileHeight;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ProfileHeightBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ProfileHeight> get serializer =>
      _$ProfileHeightSerializer();
}

class _$ProfileHeightSerializer implements PrimitiveSerializer<ProfileHeight> {
  @override
  final Iterable<Type> types = const [ProfileHeight, _$ProfileHeight];

  @override
  final String wireName = r'ProfileHeight';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ProfileHeight object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'cm';
    yield serializers.serialize(
      object.cm,
      specifiedType: const FullType(num),
    );
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(ProfileHeightSource_Enum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ProfileHeight object, {
    FullType specifiedType = FullType.unspecified,
  }) {
    return _serializeProperties(serializers, object,
            specifiedType: specifiedType)
        .toList();
  }

  void _deserializeProperties(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
    required List<Object?> serializedList,
    required ProfileHeightBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'cm':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.cm = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ProfileHeightSource_Enum),
          ) as ProfileHeightSource_Enum;
          result.source_ = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ProfileHeight deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ProfileHeightBuilder();
    final serializedList = (serialized as Iterable<Object?>).toList();
    final unhandled = <Object?>[];
    _deserializeProperties(
      serializers,
      serialized,
      specifiedType: specifiedType,
      serializedList: serializedList,
      unhandled: unhandled,
      result: result,
    );
    return result.build();
  }
}

class ProfileHeightSource_Enum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'manual')
  static const ProfileHeightSource_Enum manual =
      _$profileHeightSourceEnum_manual;
  @BuiltValueEnumConst(wireName: r'apple_health')
  static const ProfileHeightSource_Enum appleHealth =
      _$profileHeightSourceEnum_appleHealth;

  static Serializer<ProfileHeightSource_Enum> get serializer =>
      _$profileHeightSourceEnumSerializer;

  const ProfileHeightSource_Enum._(String name) : super(name);

  static BuiltSet<ProfileHeightSource_Enum> get values =>
      _$profileHeightSourceEnumValues;
  static ProfileHeightSource_Enum valueOf(String name) =>
      _$profileHeightSourceEnumValueOf(name);
}
