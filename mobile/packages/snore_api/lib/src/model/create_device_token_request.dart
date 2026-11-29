//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'create_device_token_request.g.dart';

/// CreateDeviceTokenRequest
///
/// Properties:
/// * [name]
/// * [syncProfileId]
@BuiltValue()
abstract class CreateDeviceTokenRequest
    implements
        Built<CreateDeviceTokenRequest, CreateDeviceTokenRequestBuilder> {
  @BuiltValueField(wireName: r'name')
  String get name;

  @BuiltValueField(wireName: r'sync_profile_id')
  int? get syncProfileId;

  CreateDeviceTokenRequest._();

  factory CreateDeviceTokenRequest(
          [void updates(CreateDeviceTokenRequestBuilder b)]) =
      _$CreateDeviceTokenRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(CreateDeviceTokenRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<CreateDeviceTokenRequest> get serializer =>
      _$CreateDeviceTokenRequestSerializer();
}

class _$CreateDeviceTokenRequestSerializer
    implements PrimitiveSerializer<CreateDeviceTokenRequest> {
  @override
  final Iterable<Type> types = const [
    CreateDeviceTokenRequest,
    _$CreateDeviceTokenRequest
  ];

  @override
  final String wireName = r'CreateDeviceTokenRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    CreateDeviceTokenRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'name';
    yield serializers.serialize(
      object.name,
      specifiedType: const FullType(String),
    );
    if (object.syncProfileId != null) {
      yield r'sync_profile_id';
      yield serializers.serialize(
        object.syncProfileId,
        specifiedType: const FullType.nullable(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    CreateDeviceTokenRequest object, {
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
    required CreateDeviceTokenRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.name = valueDes;
          break;
        case r'sync_profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.syncProfileId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  CreateDeviceTokenRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = CreateDeviceTokenRequestBuilder();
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
