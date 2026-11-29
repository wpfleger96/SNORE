//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'validation_run_request.g.dart';

/// ValidationRunRequest
///
/// Properties:
/// * [force]
/// * [fromDate]
/// * [params]
/// * [toDate]
/// * [validatorType]
@BuiltValue()
abstract class ValidationRunRequest
    implements Built<ValidationRunRequest, ValidationRunRequestBuilder> {
  @BuiltValueField(wireName: r'force')
  bool? get force;

  @BuiltValueField(wireName: r'from_date')
  Date get fromDate;

  @BuiltValueField(wireName: r'params')
  JsonObject? get params;

  @BuiltValueField(wireName: r'to_date')
  Date get toDate;

  @BuiltValueField(wireName: r'validator_type')
  ValidationRunRequestValidatorTypeEnum get validatorType;
  // enum validatorTypeEnum {  events,  fl,  breaths,  rera,  apple,  };

  ValidationRunRequest._();

  factory ValidationRunRequest([void updates(ValidationRunRequestBuilder b)]) =
      _$ValidationRunRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ValidationRunRequestBuilder b) => b..force = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<ValidationRunRequest> get serializer =>
      _$ValidationRunRequestSerializer();
}

class _$ValidationRunRequestSerializer
    implements PrimitiveSerializer<ValidationRunRequest> {
  @override
  final Iterable<Type> types = const [
    ValidationRunRequest,
    _$ValidationRunRequest
  ];

  @override
  final String wireName = r'ValidationRunRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ValidationRunRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.force != null) {
      yield r'force';
      yield serializers.serialize(
        object.force,
        specifiedType: const FullType(bool),
      );
    }
    yield r'from_date';
    yield serializers.serialize(
      object.fromDate,
      specifiedType: const FullType(Date),
    );
    if (object.params != null) {
      yield r'params';
      yield serializers.serialize(
        object.params,
        specifiedType: const FullType.nullable(JsonObject),
      );
    }
    yield r'to_date';
    yield serializers.serialize(
      object.toDate,
      specifiedType: const FullType(Date),
    );
    yield r'validator_type';
    yield serializers.serialize(
      object.validatorType,
      specifiedType: const FullType(ValidationRunRequestValidatorTypeEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ValidationRunRequest object, {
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
    required ValidationRunRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'force':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.force = valueDes;
          break;
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.fromDate = valueDes;
          break;
        case r'params':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(JsonObject),
          ) as JsonObject?;
          if (valueDes == null) continue;
          result.params = valueDes;
          break;
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.toDate = valueDes;
          break;
        case r'validator_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(ValidationRunRequestValidatorTypeEnum),
          ) as ValidationRunRequestValidatorTypeEnum;
          result.validatorType = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ValidationRunRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ValidationRunRequestBuilder();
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

class ValidationRunRequestValidatorTypeEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'events')
  static const ValidationRunRequestValidatorTypeEnum events =
      _$validationRunRequestValidatorTypeEnum_events;
  @BuiltValueEnumConst(wireName: r'fl')
  static const ValidationRunRequestValidatorTypeEnum fl =
      _$validationRunRequestValidatorTypeEnum_fl;
  @BuiltValueEnumConst(wireName: r'breaths')
  static const ValidationRunRequestValidatorTypeEnum breaths =
      _$validationRunRequestValidatorTypeEnum_breaths;
  @BuiltValueEnumConst(wireName: r'rera')
  static const ValidationRunRequestValidatorTypeEnum rera =
      _$validationRunRequestValidatorTypeEnum_rera;
  @BuiltValueEnumConst(wireName: r'apple')
  static const ValidationRunRequestValidatorTypeEnum apple =
      _$validationRunRequestValidatorTypeEnum_apple;

  static Serializer<ValidationRunRequestValidatorTypeEnum> get serializer =>
      _$validationRunRequestValidatorTypeEnumSerializer;

  const ValidationRunRequestValidatorTypeEnum._(String name) : super(name);

  static BuiltSet<ValidationRunRequestValidatorTypeEnum> get values =>
      _$validationRunRequestValidatorTypeEnumValues;
  static ValidationRunRequestValidatorTypeEnum valueOf(String name) =>
      _$validationRunRequestValidatorTypeEnumValueOf(name);
}
