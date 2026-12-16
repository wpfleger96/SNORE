//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'user_preferences_update.g.dart';

/// UserPreferencesUpdate
///
/// Properties:
/// * [dateFormat]
/// * [heightUnit]
/// * [landingPage]
/// * [weightUnit]
@BuiltValue()
abstract class UserPreferencesUpdate
    implements Built<UserPreferencesUpdate, UserPreferencesUpdateBuilder> {
  @BuiltValueField(wireName: r'date_format')
  UserPreferencesUpdateDateFormatEnum? get dateFormat;
  // enum dateFormatEnum {  iso,  locale,  short,  };

  @BuiltValueField(wireName: r'height_unit')
  UserPreferencesUpdateHeightUnitEnum? get heightUnit;
  // enum heightUnitEnum {  cm,  in,  };

  @BuiltValueField(wireName: r'landing_page')
  UserPreferencesUpdateLandingPageEnum? get landingPage;
  // enum landingPageEnum {  dashboard,  sessions,  stats,  };

  @BuiltValueField(wireName: r'weight_unit')
  UserPreferencesUpdateWeightUnitEnum? get weightUnit;
  // enum weightUnitEnum {  kg,  lb,  };

  UserPreferencesUpdate._();

  factory UserPreferencesUpdate(
      [void updates(UserPreferencesUpdateBuilder b)]) = _$UserPreferencesUpdate;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(UserPreferencesUpdateBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<UserPreferencesUpdate> get serializer =>
      _$UserPreferencesUpdateSerializer();
}

class _$UserPreferencesUpdateSerializer
    implements PrimitiveSerializer<UserPreferencesUpdate> {
  @override
  final Iterable<Type> types = const [
    UserPreferencesUpdate,
    _$UserPreferencesUpdate
  ];

  @override
  final String wireName = r'UserPreferencesUpdate';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    UserPreferencesUpdate object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.dateFormat != null) {
      yield r'date_format';
      yield serializers.serialize(
        object.dateFormat,
        specifiedType:
            const FullType.nullable(UserPreferencesUpdateDateFormatEnum),
      );
    }
    if (object.heightUnit != null) {
      yield r'height_unit';
      yield serializers.serialize(
        object.heightUnit,
        specifiedType:
            const FullType.nullable(UserPreferencesUpdateHeightUnitEnum),
      );
    }
    if (object.landingPage != null) {
      yield r'landing_page';
      yield serializers.serialize(
        object.landingPage,
        specifiedType:
            const FullType.nullable(UserPreferencesUpdateLandingPageEnum),
      );
    }
    if (object.weightUnit != null) {
      yield r'weight_unit';
      yield serializers.serialize(
        object.weightUnit,
        specifiedType:
            const FullType.nullable(UserPreferencesUpdateWeightUnitEnum),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    UserPreferencesUpdate object, {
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
    required UserPreferencesUpdateBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'date_format':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(UserPreferencesUpdateDateFormatEnum),
          ) as UserPreferencesUpdateDateFormatEnum?;
          if (valueDes == null) continue;
          result.dateFormat = valueDes;
          break;
        case r'height_unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(UserPreferencesUpdateHeightUnitEnum),
          ) as UserPreferencesUpdateHeightUnitEnum?;
          if (valueDes == null) continue;
          result.heightUnit = valueDes;
          break;
        case r'landing_page':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(UserPreferencesUpdateLandingPageEnum),
          ) as UserPreferencesUpdateLandingPageEnum?;
          if (valueDes == null) continue;
          result.landingPage = valueDes;
          break;
        case r'weight_unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(UserPreferencesUpdateWeightUnitEnum),
          ) as UserPreferencesUpdateWeightUnitEnum?;
          if (valueDes == null) continue;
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
  UserPreferencesUpdate deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = UserPreferencesUpdateBuilder();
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

class UserPreferencesUpdateDateFormatEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'iso')
  static const UserPreferencesUpdateDateFormatEnum iso =
      _$userPreferencesUpdateDateFormatEnum_iso;
  @BuiltValueEnumConst(wireName: r'locale')
  static const UserPreferencesUpdateDateFormatEnum locale =
      _$userPreferencesUpdateDateFormatEnum_locale;
  @BuiltValueEnumConst(wireName: r'short')
  static const UserPreferencesUpdateDateFormatEnum short =
      _$userPreferencesUpdateDateFormatEnum_short;

  static Serializer<UserPreferencesUpdateDateFormatEnum> get serializer =>
      _$userPreferencesUpdateDateFormatEnumSerializer;

  const UserPreferencesUpdateDateFormatEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesUpdateDateFormatEnum> get values =>
      _$userPreferencesUpdateDateFormatEnumValues;
  static UserPreferencesUpdateDateFormatEnum valueOf(String name) =>
      _$userPreferencesUpdateDateFormatEnumValueOf(name);
}

class UserPreferencesUpdateHeightUnitEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'cm')
  static const UserPreferencesUpdateHeightUnitEnum cm =
      _$userPreferencesUpdateHeightUnitEnum_cm;
  @BuiltValueEnumConst(wireName: r'in')
  static const UserPreferencesUpdateHeightUnitEnum in_ =
      _$userPreferencesUpdateHeightUnitEnum_in_;

  static Serializer<UserPreferencesUpdateHeightUnitEnum> get serializer =>
      _$userPreferencesUpdateHeightUnitEnumSerializer;

  const UserPreferencesUpdateHeightUnitEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesUpdateHeightUnitEnum> get values =>
      _$userPreferencesUpdateHeightUnitEnumValues;
  static UserPreferencesUpdateHeightUnitEnum valueOf(String name) =>
      _$userPreferencesUpdateHeightUnitEnumValueOf(name);
}

class UserPreferencesUpdateLandingPageEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'dashboard')
  static const UserPreferencesUpdateLandingPageEnum dashboard =
      _$userPreferencesUpdateLandingPageEnum_dashboard;
  @BuiltValueEnumConst(wireName: r'sessions')
  static const UserPreferencesUpdateLandingPageEnum sessions =
      _$userPreferencesUpdateLandingPageEnum_sessions;
  @BuiltValueEnumConst(wireName: r'stats')
  static const UserPreferencesUpdateLandingPageEnum stats =
      _$userPreferencesUpdateLandingPageEnum_stats;

  static Serializer<UserPreferencesUpdateLandingPageEnum> get serializer =>
      _$userPreferencesUpdateLandingPageEnumSerializer;

  const UserPreferencesUpdateLandingPageEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesUpdateLandingPageEnum> get values =>
      _$userPreferencesUpdateLandingPageEnumValues;
  static UserPreferencesUpdateLandingPageEnum valueOf(String name) =>
      _$userPreferencesUpdateLandingPageEnumValueOf(name);
}

class UserPreferencesUpdateWeightUnitEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'kg')
  static const UserPreferencesUpdateWeightUnitEnum kg =
      _$userPreferencesUpdateWeightUnitEnum_kg;
  @BuiltValueEnumConst(wireName: r'lb')
  static const UserPreferencesUpdateWeightUnitEnum lb =
      _$userPreferencesUpdateWeightUnitEnum_lb;

  static Serializer<UserPreferencesUpdateWeightUnitEnum> get serializer =>
      _$userPreferencesUpdateWeightUnitEnumSerializer;

  const UserPreferencesUpdateWeightUnitEnum._(String name) : super(name);

  static BuiltSet<UserPreferencesUpdateWeightUnitEnum> get values =>
      _$userPreferencesUpdateWeightUnitEnumValues;
  static UserPreferencesUpdateWeightUnitEnum valueOf(String name) =>
      _$userPreferencesUpdateWeightUnitEnumValueOf(name);
}
