//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_regenerate_request.g.dart';

/// TotpRegenerateRequest
///
/// Properties:
/// * [code]
@BuiltValue()
abstract class TotpRegenerateRequest
    implements Built<TotpRegenerateRequest, TotpRegenerateRequestBuilder> {
  @BuiltValueField(wireName: r'code')
  String get code;

  TotpRegenerateRequest._();

  factory TotpRegenerateRequest(
      [void updates(TotpRegenerateRequestBuilder b)]) = _$TotpRegenerateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpRegenerateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpRegenerateRequest> get serializer =>
      _$TotpRegenerateRequestSerializer();
}

class _$TotpRegenerateRequestSerializer
    implements PrimitiveSerializer<TotpRegenerateRequest> {
  @override
  final Iterable<Type> types = const [
    TotpRegenerateRequest,
    _$TotpRegenerateRequest
  ];

  @override
  final String wireName = r'TotpRegenerateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpRegenerateRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'code';
    yield serializers.serialize(
      object.code,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    TotpRegenerateRequest object, {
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
    required TotpRegenerateRequestBuilder result,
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
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TotpRegenerateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpRegenerateRequestBuilder();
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
