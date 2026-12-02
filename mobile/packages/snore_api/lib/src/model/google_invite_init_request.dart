//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'google_invite_init_request.g.dart';

/// GoogleInviteInitRequest
///
/// Properties:
/// * [token]
@BuiltValue()
abstract class GoogleInviteInitRequest
    implements Built<GoogleInviteInitRequest, GoogleInviteInitRequestBuilder> {
  @BuiltValueField(wireName: r'token')
  String get token;

  GoogleInviteInitRequest._();

  factory GoogleInviteInitRequest(
          [void updates(GoogleInviteInitRequestBuilder b)]) =
      _$GoogleInviteInitRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(GoogleInviteInitRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<GoogleInviteInitRequest> get serializer =>
      _$GoogleInviteInitRequestSerializer();
}

class _$GoogleInviteInitRequestSerializer
    implements PrimitiveSerializer<GoogleInviteInitRequest> {
  @override
  final Iterable<Type> types = const [
    GoogleInviteInitRequest,
    _$GoogleInviteInitRequest
  ];

  @override
  final String wireName = r'GoogleInviteInitRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    GoogleInviteInitRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'token';
    yield serializers.serialize(
      object.token,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    GoogleInviteInitRequest object, {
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
    required GoogleInviteInitRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'token':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.token = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  GoogleInviteInitRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = GoogleInviteInitRequestBuilder();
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
