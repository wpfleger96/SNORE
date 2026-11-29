//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'fl_validation_request.g.dart';

/// FlValidationRequest
///
/// Properties:
/// * [fromDate]
/// * [toDate]
@BuiltValue()
abstract class FlValidationRequest
    implements Built<FlValidationRequest, FlValidationRequestBuilder> {
  @BuiltValueField(wireName: r'from_date')
  Date get fromDate;

  @BuiltValueField(wireName: r'to_date')
  Date get toDate;

  FlValidationRequest._();

  factory FlValidationRequest([void updates(FlValidationRequestBuilder b)]) =
      _$FlValidationRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(FlValidationRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<FlValidationRequest> get serializer =>
      _$FlValidationRequestSerializer();
}

class _$FlValidationRequestSerializer
    implements PrimitiveSerializer<FlValidationRequest> {
  @override
  final Iterable<Type> types = const [
    FlValidationRequest,
    _$FlValidationRequest
  ];

  @override
  final String wireName = r'FlValidationRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    FlValidationRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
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
    FlValidationRequest object, {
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
    required FlValidationRequestBuilder result,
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
  FlValidationRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = FlValidationRequestBuilder();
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
