//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'weigh_in_request.g.dart';

/// WeighInRequest
///
/// Properties:
/// * [measuredAt] - The user's local wall-clock time; before noon counts as last night
/// * [weightKg]
@BuiltValue()
abstract class WeighInRequest
    implements Built<WeighInRequest, WeighInRequestBuilder> {
  /// The user's local wall-clock time; before noon counts as last night
  @BuiltValueField(wireName: r'measured_at')
  DateTime get measuredAt;

  @BuiltValueField(wireName: r'weight_kg')
  num get weightKg;

  WeighInRequest._();

  factory WeighInRequest([void updates(WeighInRequestBuilder b)]) =
      _$WeighInRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(WeighInRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<WeighInRequest> get serializer =>
      _$WeighInRequestSerializer();
}

class _$WeighInRequestSerializer
    implements PrimitiveSerializer<WeighInRequest> {
  @override
  final Iterable<Type> types = const [WeighInRequest, _$WeighInRequest];

  @override
  final String wireName = r'WeighInRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    WeighInRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'measured_at';
    yield serializers.serialize(
      object.measuredAt,
      specifiedType: const FullType(DateTime),
    );
    yield r'weight_kg';
    yield serializers.serialize(
      object.weightKg,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    WeighInRequest object, {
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
    required WeighInRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'measured_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.measuredAt = valueDes;
          break;
        case r'weight_kg':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.weightKg = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  WeighInRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = WeighInRequestBuilder();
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
