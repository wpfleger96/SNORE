//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'exchange_response.g.dart';

/// Either a device token, or (enrollment pending) a login cookie is set instead.
///
/// Properties:
/// * [id]
/// * [token]
/// * [totpEnrollmentRequired]
@BuiltValue()
abstract class ExchangeResponse
    implements Built<ExchangeResponse, ExchangeResponseBuilder> {
  @BuiltValueField(wireName: r'id')
  int? get id;

  @BuiltValueField(wireName: r'token')
  String? get token;

  @BuiltValueField(wireName: r'totp_enrollment_required')
  bool? get totpEnrollmentRequired;

  ExchangeResponse._();

  factory ExchangeResponse([void updates(ExchangeResponseBuilder b)]) =
      _$ExchangeResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ExchangeResponseBuilder b) =>
      b..totpEnrollmentRequired = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<ExchangeResponse> get serializer =>
      _$ExchangeResponseSerializer();
}

class _$ExchangeResponseSerializer
    implements PrimitiveSerializer<ExchangeResponse> {
  @override
  final Iterable<Type> types = const [ExchangeResponse, _$ExchangeResponse];

  @override
  final String wireName = r'ExchangeResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ExchangeResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.id != null) {
      yield r'id';
      yield serializers.serialize(
        object.id,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.token != null) {
      yield r'token';
      yield serializers.serialize(
        object.token,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.totpEnrollmentRequired != null) {
      yield r'totp_enrollment_required';
      yield serializers.serialize(
        object.totpEnrollmentRequired,
        specifiedType: const FullType(bool),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    ExchangeResponse object, {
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
    required ExchangeResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.id = valueDes;
          break;
        case r'token':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.token = valueDes;
          break;
        case r'totp_enrollment_required':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.totpEnrollmentRequired = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ExchangeResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ExchangeResponseBuilder();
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
