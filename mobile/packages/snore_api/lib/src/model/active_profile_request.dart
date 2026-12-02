//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'active_profile_request.g.dart';

/// ActiveProfileRequest
///
/// Properties:
/// * [profileId]
@BuiltValue()
abstract class ActiveProfileRequest
    implements Built<ActiveProfileRequest, ActiveProfileRequestBuilder> {
  @BuiltValueField(wireName: r'profile_id')
  int get profileId;

  ActiveProfileRequest._();

  factory ActiveProfileRequest([void updates(ActiveProfileRequestBuilder b)]) =
      _$ActiveProfileRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ActiveProfileRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ActiveProfileRequest> get serializer =>
      _$ActiveProfileRequestSerializer();
}

class _$ActiveProfileRequestSerializer
    implements PrimitiveSerializer<ActiveProfileRequest> {
  @override
  final Iterable<Type> types = const [
    ActiveProfileRequest,
    _$ActiveProfileRequest
  ];

  @override
  final String wireName = r'ActiveProfileRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ActiveProfileRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'profile_id';
    yield serializers.serialize(
      object.profileId,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ActiveProfileRequest object, {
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
    required ActiveProfileRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.profileId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ActiveProfileRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ActiveProfileRequestBuilder();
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
