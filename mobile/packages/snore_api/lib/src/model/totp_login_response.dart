//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_login_response.g.dart';

/// TotpLoginResponse
///
/// Properties:
/// * [appRedirect]
/// * [message]
@BuiltValue()
abstract class TotpLoginResponse
    implements Built<TotpLoginResponse, TotpLoginResponseBuilder> {
  @BuiltValueField(wireName: r'app_redirect')
  String? get appRedirect;

  @BuiltValueField(wireName: r'message')
  String get message;

  TotpLoginResponse._();

  factory TotpLoginResponse([void updates(TotpLoginResponseBuilder b)]) =
      _$TotpLoginResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpLoginResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpLoginResponse> get serializer =>
      _$TotpLoginResponseSerializer();
}

class _$TotpLoginResponseSerializer
    implements PrimitiveSerializer<TotpLoginResponse> {
  @override
  final Iterable<Type> types = const [TotpLoginResponse, _$TotpLoginResponse];

  @override
  final String wireName = r'TotpLoginResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpLoginResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.appRedirect != null) {
      yield r'app_redirect';
      yield serializers.serialize(
        object.appRedirect,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'message';
    yield serializers.serialize(
      object.message,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    TotpLoginResponse object, {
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
    required TotpLoginResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'app_redirect':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.appRedirect = valueDes;
          break;
        case r'message':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.message = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TotpLoginResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpLoginResponseBuilder();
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
