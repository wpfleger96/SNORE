//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_reset_request.g.dart';

/// Optional request body for POST /users/{user_id}/totp/reset.  When the calling admin has TOTP enabled, ``code`` is required and must be a valid 6-digit TOTP code for the admin's own second factor.
///
/// Properties:
/// * [code]
@BuiltValue()
abstract class TotpResetRequest
    implements Built<TotpResetRequest, TotpResetRequestBuilder> {
  @BuiltValueField(wireName: r'code')
  String? get code;

  TotpResetRequest._();

  factory TotpResetRequest([void updates(TotpResetRequestBuilder b)]) =
      _$TotpResetRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpResetRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpResetRequest> get serializer =>
      _$TotpResetRequestSerializer();
}

class _$TotpResetRequestSerializer
    implements PrimitiveSerializer<TotpResetRequest> {
  @override
  final Iterable<Type> types = const [TotpResetRequest, _$TotpResetRequest];

  @override
  final String wireName = r'TotpResetRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpResetRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.code != null) {
      yield r'code';
      yield serializers.serialize(
        object.code,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TotpResetRequest object, {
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
    required TotpResetRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'code':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.code = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TotpResetRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpResetRequestBuilder();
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
