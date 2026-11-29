//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'invite_redeem_request.g.dart';

/// Invite redemption — both token and password in request body.
///
/// Properties:
/// * [password]
/// * [token]
@BuiltValue()
abstract class InviteRedeemRequest
    implements Built<InviteRedeemRequest, InviteRedeemRequestBuilder> {
  @BuiltValueField(wireName: r'password')
  String get password;

  @BuiltValueField(wireName: r'token')
  String get token;

  InviteRedeemRequest._();

  factory InviteRedeemRequest([void updates(InviteRedeemRequestBuilder b)]) =
      _$InviteRedeemRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(InviteRedeemRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<InviteRedeemRequest> get serializer =>
      _$InviteRedeemRequestSerializer();
}

class _$InviteRedeemRequestSerializer
    implements PrimitiveSerializer<InviteRedeemRequest> {
  @override
  final Iterable<Type> types = const [
    InviteRedeemRequest,
    _$InviteRedeemRequest
  ];

  @override
  final String wireName = r'InviteRedeemRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    InviteRedeemRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'password';
    yield serializers.serialize(
      object.password,
      specifiedType: const FullType(String),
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
    InviteRedeemRequest object, {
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
    required InviteRedeemRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'password':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.password = valueDes;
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
  InviteRedeemRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = InviteRedeemRequestBuilder();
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
