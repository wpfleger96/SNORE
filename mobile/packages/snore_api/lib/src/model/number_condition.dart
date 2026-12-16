//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'number_condition.g.dart';

/// A device or journal number compared with a value (metric units).
///
/// Properties:
/// * [field]
/// * [op]
/// * [value]
@BuiltValue()
abstract class NumberCondition
    implements Built<NumberCondition, NumberConditionBuilder> {
  @BuiltValueField(wireName: r'field')
  NumberConditionFieldEnum get field;
  // enum fieldEnum {  ahi,  hours_used,  leak_95th,  leak_median,  feeling,  weight_kg,  bmi,  };

  @BuiltValueField(wireName: r'op')
  NumberConditionOpEnum get op;
  // enum opEnum {  <,  <=,  >,  >=,  =,  !=,  };

  @BuiltValueField(wireName: r'value')
  num get value;

  NumberCondition._();

  factory NumberCondition([void updates(NumberConditionBuilder b)]) =
      _$NumberCondition;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NumberConditionBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NumberCondition> get serializer =>
      _$NumberConditionSerializer();
}

class _$NumberConditionSerializer
    implements PrimitiveSerializer<NumberCondition> {
  @override
  final Iterable<Type> types = const [NumberCondition, _$NumberCondition];

  @override
  final String wireName = r'NumberCondition';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NumberCondition object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'field';
    yield serializers.serialize(
      object.field,
      specifiedType: const FullType(NumberConditionFieldEnum),
    );
    yield r'op';
    yield serializers.serialize(
      object.op,
      specifiedType: const FullType(NumberConditionOpEnum),
    );
    yield r'value';
    yield serializers.serialize(
      object.value,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NumberCondition object, {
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
    required NumberConditionBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'field':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(NumberConditionFieldEnum),
          ) as NumberConditionFieldEnum;
          result.field = valueDes;
          break;
        case r'op':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(NumberConditionOpEnum),
          ) as NumberConditionOpEnum;
          result.op = valueDes;
          break;
        case r'value':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.value = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NumberCondition deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NumberConditionBuilder();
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

class NumberConditionFieldEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'ahi')
  static const NumberConditionFieldEnum ahi = _$numberConditionFieldEnum_ahi;
  @BuiltValueEnumConst(wireName: r'hours_used')
  static const NumberConditionFieldEnum hoursUsed =
      _$numberConditionFieldEnum_hoursUsed;
  @BuiltValueEnumConst(wireName: r'leak_95th')
  static const NumberConditionFieldEnum leak95th =
      _$numberConditionFieldEnum_leak95th;
  @BuiltValueEnumConst(wireName: r'leak_median')
  static const NumberConditionFieldEnum leakMedian =
      _$numberConditionFieldEnum_leakMedian;
  @BuiltValueEnumConst(wireName: r'feeling')
  static const NumberConditionFieldEnum feeling =
      _$numberConditionFieldEnum_feeling;
  @BuiltValueEnumConst(wireName: r'weight_kg')
  static const NumberConditionFieldEnum weightKg =
      _$numberConditionFieldEnum_weightKg;
  @BuiltValueEnumConst(wireName: r'bmi')
  static const NumberConditionFieldEnum bmi = _$numberConditionFieldEnum_bmi;

  static Serializer<NumberConditionFieldEnum> get serializer =>
      _$numberConditionFieldEnumSerializer;

  const NumberConditionFieldEnum._(String name) : super(name);

  static BuiltSet<NumberConditionFieldEnum> get values =>
      _$numberConditionFieldEnumValues;
  static NumberConditionFieldEnum valueOf(String name) =>
      _$numberConditionFieldEnumValueOf(name);
}

class NumberConditionOpEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'<')
  static const NumberConditionOpEnum lessThan =
      _$numberConditionOpEnum_lessThan;
  @BuiltValueEnumConst(wireName: r'<=')
  static const NumberConditionOpEnum lessThanEqual =
      _$numberConditionOpEnum_lessThanEqual;
  @BuiltValueEnumConst(wireName: r'>')
  static const NumberConditionOpEnum greaterThan =
      _$numberConditionOpEnum_greaterThan;
  @BuiltValueEnumConst(wireName: r'>=')
  static const NumberConditionOpEnum greaterThanEqual =
      _$numberConditionOpEnum_greaterThanEqual;
  @BuiltValueEnumConst(wireName: r'=')
  static const NumberConditionOpEnum equal = _$numberConditionOpEnum_equal;
  @BuiltValueEnumConst(wireName: r'!=')
  static const NumberConditionOpEnum exclamationEqual =
      _$numberConditionOpEnum_exclamationEqual;

  static Serializer<NumberConditionOpEnum> get serializer =>
      _$numberConditionOpEnumSerializer;

  const NumberConditionOpEnum._(String name) : super(name);

  static BuiltSet<NumberConditionOpEnum> get values =>
      _$numberConditionOpEnumValues;
  static NumberConditionOpEnum valueOf(String name) =>
      _$numberConditionOpEnumValueOf(name);
}
