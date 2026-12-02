//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apple_cross_validation_request.g.dart';

/// AppleCrossValidationRequest
///
/// Properties:
/// * [deviceId]
/// * [fromDate]
/// * [toDate]
@BuiltValue()
abstract class AppleCrossValidationRequest
    implements
        Built<AppleCrossValidationRequest, AppleCrossValidationRequestBuilder> {
  @BuiltValueField(wireName: r'device_id')
  int? get deviceId;

  @BuiltValueField(wireName: r'from_date')
  Date get fromDate;

  @BuiltValueField(wireName: r'to_date')
  Date get toDate;

  AppleCrossValidationRequest._();

  factory AppleCrossValidationRequest(
          [void updates(AppleCrossValidationRequestBuilder b)]) =
      _$AppleCrossValidationRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AppleCrossValidationRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AppleCrossValidationRequest> get serializer =>
      _$AppleCrossValidationRequestSerializer();
}

class _$AppleCrossValidationRequestSerializer
    implements PrimitiveSerializer<AppleCrossValidationRequest> {
  @override
  final Iterable<Type> types = const [
    AppleCrossValidationRequest,
    _$AppleCrossValidationRequest
  ];

  @override
  final String wireName = r'AppleCrossValidationRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AppleCrossValidationRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.deviceId != null) {
      yield r'device_id';
      yield serializers.serialize(
        object.deviceId,
        specifiedType: const FullType.nullable(int),
      );
    }
    yield r'from_date';
    yield serializers.serialize(
      object.fromDate,
      specifiedType: const FullType(Date),
    );
    yield r'to_date';
    yield serializers.serialize(
      object.toDate,
      specifiedType: const FullType(Date),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AppleCrossValidationRequest object, {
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
    required AppleCrossValidationRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.deviceId = valueDes;
          break;
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.fromDate = valueDes;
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
  AppleCrossValidationRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AppleCrossValidationRequestBuilder();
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
