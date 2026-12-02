//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'invite_info_response.g.dart';

/// InviteInfoResponse
///
/// Properties:
/// * [email]
/// * [valid]
@BuiltValue()
abstract class InviteInfoResponse
    implements Built<InviteInfoResponse, InviteInfoResponseBuilder> {
  @BuiltValueField(wireName: r'email')
  String get email;

  @BuiltValueField(wireName: r'valid')
  bool get valid;

  InviteInfoResponse._();

  factory InviteInfoResponse([void updates(InviteInfoResponseBuilder b)]) =
      _$InviteInfoResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(InviteInfoResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<InviteInfoResponse> get serializer =>
      _$InviteInfoResponseSerializer();
}

class _$InviteInfoResponseSerializer
    implements PrimitiveSerializer<InviteInfoResponse> {
  @override
  final Iterable<Type> types = const [InviteInfoResponse, _$InviteInfoResponse];

  @override
  final String wireName = r'InviteInfoResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    InviteInfoResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'email';
    yield serializers.serialize(
      object.email,
      specifiedType: const FullType(String),
    );
    yield r'valid';
    yield serializers.serialize(
      object.valid,
      specifiedType: const FullType(bool),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    InviteInfoResponse object, {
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
    required InviteInfoResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'email':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.email = valueDes;
          break;
        case r'valid':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.valid = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  InviteInfoResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = InviteInfoResponseBuilder();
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
