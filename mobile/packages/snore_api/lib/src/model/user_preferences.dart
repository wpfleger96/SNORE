//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'user_preferences.g.dart';

/// UserPreferences
///
/// Properties:
/// * [dateFormat]
/// * [heightUnit]
/// * [landingPage]
/// * [weightUnit]
@BuiltValue()
abstract class UserPreferences
    implements Built<UserPreferences, UserPreferencesBuilder> {
  @BuiltValueField(wireName: r'date_format')
  UserPreferencesDateFormatEnum? get dateFormat;
  // enum dateFormatEnum {  iso,  locale,  short,  };

  @BuiltValueField(wireName: r'height_unit')
  UserPreferencesHeightUnitEnum? get heightUnit;
  // enum heightUnitEnum {  cm,  in,  };

  @BuiltValueField(wireName: r'landing_page')
  UserPreferencesLandingPageEnum? get landingPage;
  // enum landingPageEnum {  dashboard,  sessions,  stats,  };

  @BuiltValueField(wireName: r'weight_unit')
  UserPreferencesWeightUnitEnum? get weightUnit;
  // enum weightUnitEnum {  kg,  lb,  };

  UserPreferences._();

  factory UserPreferences([void updates(UserPreferencesBuilder b)]) =
      _$UserPreferences;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(UserPreferencesBuilder b) => b
    ..dateFormat = UserPreferencesDateFormatEnum.valueOf('iso')
    ..heightUnit = UserPreferencesHeightUnitEnum.valueOf('cm')
    ..landingPage = UserPreferencesLandingPageEnum.valueOf('dashboard')
    ..weightUnit = UserPreferencesWeightUnitEnum.valueOf('kg');

  @BuiltValueSerializer(custom: true)
  static Serializer<UserPreferences> get serializer =>
      _$UserPreferencesSerializer();
}

class _$UserPreferencesSerializer
    implements PrimitiveSerializer<UserPreferences> {
  @override
  final Iterable<Type> types = const [UserPreferences, _$UserPreferences];

  @override
  final String wireName = r'UserPreferences';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    UserPreferences object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.dateFormat != null) {
      yield r'date_format';
      yield serializers.serialize(
        object.dateFormat,
        specifiedType: const FullType(UserPreferencesDateFormatEnum),
      );
    }
    if (object.heightUnit != null) {
      yield r'height_unit';
      yield serializers.serialize(
        object.heightUnit,
        specifiedType: const FullType(UserPreferencesHeightUnitEnum),
      );
    }
    if (object.landingPage != null) {
      yield r'landing_page';
      yield serializers.serialize(
        object.landingPage,
        specifiedType: const FullType(UserPreferencesLandingPageEnum),
      );
    }
    if (object.weightUnit != null) {
      yield r'weight_unit';
      yield serializers.serialize(
        object.weightUnit,
        specifiedType: const FullType(UserPreferencesWeightUnitEnum),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    UserPreferences object, {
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
    required UserPreferencesBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'date_format':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(UserPreferencesDateFormatEnum),
          ) as UserPreferencesDateFormatEnum;
          result.dateFormat = valueDes;
          break;
        case r'height_unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(UserPreferencesHeightUnitEnum),
          ) as UserPreferencesHeightUnitEnum;
          result.heightUnit = valueDes;
          break;
        case r'landing_page':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(UserPreferencesLandingPageEnum),
          ) as UserPreferencesLandingPageEnum;
          result.landingPage = valueDes;
          break;
        case r'weight_unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(UserPreferencesWeightUnitEnum),
          ) as UserPreferencesWeightUnitEnum;
          result.weightUnit = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  UserPreferences deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = UserPreferencesBuilder();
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

class UserPreferencesDateFormatEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'iso')
  static const UserPreferencesDateFormatEnum iso =
      _$userPreferencesDateFormatEnum_iso;
  @BuiltValueEnumConst(wireName: r'locale')
  static const UserPreferencesDateFormatEnum locale =
      _$userPreferencesDateFormatEnum_locale;
  @BuiltValueEnumConst(wireName: r'short')
  static const UserPreferencesDateFormatEnum short =
      _$userPreferencesDateFormatEnum_short;

  static Serializer<UserPreferencesDateFormatEnum> get serializer =>
      _$userPreferencesDateFormatEnumSerializer;

  const UserPreferencesDateFormatEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesDateFormatEnum> get values =>
      _$userPreferencesDateFormatEnumValues;
  static UserPreferencesDateFormatEnum valueOf(String name) =>
      _$userPreferencesDateFormatEnumValueOf(name);
}

class UserPreferencesHeightUnitEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'cm')
  static const UserPreferencesHeightUnitEnum cm =
      _$userPreferencesHeightUnitEnum_cm;
  @BuiltValueEnumConst(wireName: r'in')
  static const UserPreferencesHeightUnitEnum in_ =
      _$userPreferencesHeightUnitEnum_in_;

  static Serializer<UserPreferencesHeightUnitEnum> get serializer =>
      _$userPreferencesHeightUnitEnumSerializer;

  const UserPreferencesHeightUnitEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesHeightUnitEnum> get values =>
      _$userPreferencesHeightUnitEnumValues;
  static UserPreferencesHeightUnitEnum valueOf(String name) =>
      _$userPreferencesHeightUnitEnumValueOf(name);
}

class UserPreferencesLandingPageEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'dashboard')
  static const UserPreferencesLandingPageEnum dashboard =
      _$userPreferencesLandingPageEnum_dashboard;
  @BuiltValueEnumConst(wireName: r'sessions')
  static const UserPreferencesLandingPageEnum sessions =
      _$userPreferencesLandingPageEnum_sessions;
  @BuiltValueEnumConst(wireName: r'stats')
  static const UserPreferencesLandingPageEnum stats =
      _$userPreferencesLandingPageEnum_stats;

  static Serializer<UserPreferencesLandingPageEnum> get serializer =>
      _$userPreferencesLandingPageEnumSerializer;

  const UserPreferencesLandingPageEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesLandingPageEnum> get values =>
      _$userPreferencesLandingPageEnumValues;
  static UserPreferencesLandingPageEnum valueOf(String name) =>
      _$userPreferencesLandingPageEnumValueOf(name);
}

class UserPreferencesWeightUnitEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'kg')
  static const UserPreferencesWeightUnitEnum kg =
      _$userPreferencesWeightUnitEnum_kg;
  @BuiltValueEnumConst(wireName: r'lb')
  static const UserPreferencesWeightUnitEnum lb =
      _$userPreferencesWeightUnitEnum_lb;

  static Serializer<UserPreferencesWeightUnitEnum> get serializer =>
      _$userPreferencesWeightUnitEnumSerializer;

  const UserPreferencesWeightUnitEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesWeightUnitEnum> get values =>
      _$userPreferencesWeightUnitEnumValues;
  static UserPreferencesWeightUnitEnum valueOf(String name) =>
      _$userPreferencesWeightUnitEnumValueOf(name);
}
