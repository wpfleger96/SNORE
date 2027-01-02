//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_challenge_request.g.dart';

/// TotpChallengeRequest
///
/// Properties:
/// * [code]
/// * [pendingToken]
@BuiltValue()
abstract class TotpChallengeRequest
    implements Built<TotpChallengeRequest, TotpChallengeRequestBuilder> {
  @BuiltValueField(wireName: r'code')
  String get code;

  @BuiltValueField(wireName: r'pending_token')
  String? get pendingToken;

  TotpChallengeRequest._();

  factory TotpChallengeRequest([void updates(TotpChallengeRequestBuilder b)]) =
      _$TotpChallengeRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpChallengeRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpChallengeRequest> get serializer =>
      _$TotpChallengeRequestSerializer();
}

class _$TotpChallengeRequestSerializer
    implements PrimitiveSerializer<TotpChallengeRequest> {
  @override
  final Iterable<Type> types = const [
    TotpChallengeRequest,
    _$TotpChallengeRequest
  ];

  @override
  final String wireName = r'TotpChallengeRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpChallengeRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'code';
    yield serializers.serialize(
      object.code,
      specifiedType: const FullType(String),
    );
    if (object.pendingToken != null) {
      yield r'pending_token';
      yield serializers.serialize(
        object.pendingToken,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TotpChallengeRequest object, {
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
    required TotpChallengeRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'code':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.code = valueDes;
          break;
        case r'pending_token':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.pendingToken = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TotpChallengeRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpChallengeRequestBuilder();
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
