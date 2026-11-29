//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'recovery_codes_response.g.dart';

/// RecoveryCodesResponse
///
/// Properties:
/// * [recoveryCodes]
@BuiltValue()
abstract class RecoveryCodesResponse
    implements Built<RecoveryCodesResponse, RecoveryCodesResponseBuilder> {
  @BuiltValueField(wireName: r'recovery_codes')
  BuiltList<String> get recoveryCodes;

  RecoveryCodesResponse._();

  factory RecoveryCodesResponse(
      [void updates(RecoveryCodesResponseBuilder b)]) = _$RecoveryCodesResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RecoveryCodesResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RecoveryCodesResponse> get serializer =>
      _$RecoveryCodesResponseSerializer();
}

class _$RecoveryCodesResponseSerializer
    implements PrimitiveSerializer<RecoveryCodesResponse> {
  @override
  final Iterable<Type> types = const [
    RecoveryCodesResponse,
    _$RecoveryCodesResponse
  ];

  @override
  final String wireName = r'RecoveryCodesResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RecoveryCodesResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'recovery_codes';
    yield serializers.serialize(
      object.recoveryCodes,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RecoveryCodesResponse object, {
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
    required RecoveryCodesResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'recovery_codes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.recoveryCodes.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RecoveryCodesResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RecoveryCodesResponseBuilder();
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
