//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_delete_request.g.dart';

/// SessionDeleteRequest
///
/// Properties:
/// * [sessionIds]
@BuiltValue()
abstract class SessionDeleteRequest
    implements Built<SessionDeleteRequest, SessionDeleteRequestBuilder> {
  @BuiltValueField(wireName: r'session_ids')
  BuiltList<int> get sessionIds;

  SessionDeleteRequest._();

  factory SessionDeleteRequest([void updates(SessionDeleteRequestBuilder b)]) =
      _$SessionDeleteRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionDeleteRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionDeleteRequest> get serializer =>
      _$SessionDeleteRequestSerializer();
}

class _$SessionDeleteRequestSerializer
    implements PrimitiveSerializer<SessionDeleteRequest> {
  @override
  final Iterable<Type> types = const [
    SessionDeleteRequest,
    _$SessionDeleteRequest
  ];

  @override
  final String wireName = r'SessionDeleteRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionDeleteRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'session_ids';
    yield serializers.serialize(
      object.sessionIds,
      specifiedType: const FullType(BuiltList, [FullType(int)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionDeleteRequest object, {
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
    required SessionDeleteRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'session_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.sessionIds.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionDeleteRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionDeleteRequestBuilder();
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
