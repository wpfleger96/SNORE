//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'create_device_token_response.g.dart';

/// CreateDeviceTokenResponse
///
/// Properties:
/// * [id]
/// * [token]
@BuiltValue()
abstract class CreateDeviceTokenResponse
    implements
        Built<CreateDeviceTokenResponse, CreateDeviceTokenResponseBuilder> {
  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'token')
  String get token;

  CreateDeviceTokenResponse._();

  factory CreateDeviceTokenResponse(
          [void updates(CreateDeviceTokenResponseBuilder b)]) =
      _$CreateDeviceTokenResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(CreateDeviceTokenResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<CreateDeviceTokenResponse> get serializer =>
      _$CreateDeviceTokenResponseSerializer();
}

class _$CreateDeviceTokenResponseSerializer
    implements PrimitiveSerializer<CreateDeviceTokenResponse> {
  @override
  final Iterable<Type> types = const [
    CreateDeviceTokenResponse,
    _$CreateDeviceTokenResponse
  ];

  @override
  final String wireName = r'CreateDeviceTokenResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    CreateDeviceTokenResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'token';
    yield serializers.serialize(
      object.token,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    CreateDeviceTokenResponse object, {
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
    required CreateDeviceTokenResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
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
  CreateDeviceTokenResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = CreateDeviceTokenResponseBuilder();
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
