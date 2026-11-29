//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_confirm_request.g.dart';

/// TotpConfirmRequest
///
/// Properties:
/// * [code]
@BuiltValue()
abstract class TotpConfirmRequest
    implements Built<TotpConfirmRequest, TotpConfirmRequestBuilder> {
  @BuiltValueField(wireName: r'code')
  String get code;

  TotpConfirmRequest._();

  factory TotpConfirmRequest([void updates(TotpConfirmRequestBuilder b)]) =
      _$TotpConfirmRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpConfirmRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpConfirmRequest> get serializer =>
      _$TotpConfirmRequestSerializer();
}

class _$TotpConfirmRequestSerializer
    implements PrimitiveSerializer<TotpConfirmRequest> {
  @override
  final Iterable<Type> types = const [TotpConfirmRequest, _$TotpConfirmRequest];

  @override
  final String wireName = r'TotpConfirmRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpConfirmRequest object, {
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
    TotpConfirmRequest object, {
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
    required TotpConfirmRequestBuilder result,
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
  TotpConfirmRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpConfirmRequestBuilder();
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
