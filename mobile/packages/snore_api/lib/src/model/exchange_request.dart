//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'exchange_request.g.dart';

/// ExchangeRequest
///
/// Properties:
/// * [code]
/// * [codeVerifier]
/// * [name]
@BuiltValue()
abstract class ExchangeRequest
    implements Built<ExchangeRequest, ExchangeRequestBuilder> {
  @BuiltValueField(wireName: r'code')
  String get code;

  @BuiltValueField(wireName: r'code_verifier')
  String get codeVerifier;

  @BuiltValueField(wireName: r'name')
  String get name;

  ExchangeRequest._();

  factory ExchangeRequest([void updates(ExchangeRequestBuilder b)]) =
      _$ExchangeRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ExchangeRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ExchangeRequest> get serializer =>
      _$ExchangeRequestSerializer();
}

class _$ExchangeRequestSerializer
    implements PrimitiveSerializer<ExchangeRequest> {
  @override
  final Iterable<Type> types = const [ExchangeRequest, _$ExchangeRequest];

  @override
  final String wireName = r'ExchangeRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ExchangeRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'code';
    yield serializers.serialize(
      object.code,
      specifiedType: const FullType(String),
    );
    yield r'code_verifier';
    yield serializers.serialize(
      object.codeVerifier,
      specifiedType: const FullType(String),
    );
    yield r'name';
    yield serializers.serialize(
      object.name,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ExchangeRequest object, {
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
    required ExchangeRequestBuilder result,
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
        case r'code_verifier':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.codeVerifier = valueDes;
          break;
        case r'name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.name = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ExchangeRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ExchangeRequestBuilder();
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
