//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'validation_request.g.dart';

/// ValidationRequest
///
/// Properties:
/// * [fromDate]
/// * [mode]
/// * [toDate]
@BuiltValue()
abstract class ValidationRequest
    implements Built<ValidationRequest, ValidationRequestBuilder> {
  @BuiltValueField(wireName: r'from_date')
  Date get fromDate;

  @BuiltValueField(wireName: r'mode')
  ValidationRequestModeEnum? get mode;
  // enum modeEnum {  aasm,  aasm_relaxed,  resmed,  };

  @BuiltValueField(wireName: r'to_date')
  Date get toDate;

  ValidationRequest._();

  factory ValidationRequest([void updates(ValidationRequestBuilder b)]) =
      _$ValidationRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ValidationRequestBuilder b) =>
      b..mode = ValidationRequestModeEnum.valueOf('aasm');

  @BuiltValueSerializer(custom: true)
  static Serializer<ValidationRequest> get serializer =>
      _$ValidationRequestSerializer();
}

class _$ValidationRequestSerializer
    implements PrimitiveSerializer<ValidationRequest> {
  @override
  final Iterable<Type> types = const [ValidationRequest, _$ValidationRequest];

  @override
  final String wireName = r'ValidationRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ValidationRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'from_date';
    yield serializers.serialize(
      object.fromDate,
      specifiedType: const FullType(Date),
    );
    if (object.mode != null) {
      yield r'mode';
      yield serializers.serialize(
        object.mode,
        specifiedType: const FullType(ValidationRequestModeEnum),
      );
    }
    yield r'to_date';
    yield serializers.serialize(
      object.toDate,
      specifiedType: const FullType(Date),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ValidationRequest object, {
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
    required ValidationRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.fromDate = valueDes;
          break;
        case r'mode':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ValidationRequestModeEnum),
          ) as ValidationRequestModeEnum;
          result.mode = valueDes;
          break;
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.toDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ValidationRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ValidationRequestBuilder();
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

class ValidationRequestModeEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'aasm')
  static const ValidationRequestModeEnum aasm =
      _$validationRequestModeEnum_aasm;
  @BuiltValueEnumConst(wireName: r'aasm_relaxed')
  static const ValidationRequestModeEnum aasmRelaxed =
      _$validationRequestModeEnum_aasmRelaxed;
  @BuiltValueEnumConst(wireName: r'resmed')
  static const ValidationRequestModeEnum resmed =
      _$validationRequestModeEnum_resmed;

  static Serializer<ValidationRequestModeEnum> get serializer =>
      _$validationRequestModeEnumSerializer;

  const ValidationRequestModeEnum._(String name) : super(name);

  static BuiltSet<ValidationRequestModeEnum> get values =>
      _$validationRequestModeEnumValues;
  static ValidationRequestModeEnum valueOf(String name) =>
      _$validationRequestModeEnumValueOf(name);
}
