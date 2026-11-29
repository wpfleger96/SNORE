//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'precheck_response.g.dart';

/// PrecheckResponse
///
/// Properties:
/// * [skippable]
@BuiltValue()
abstract class PrecheckResponse
    implements Built<PrecheckResponse, PrecheckResponseBuilder> {
  @BuiltValueField(wireName: r'skippable')
  BuiltList<String> get skippable;

  PrecheckResponse._();

  factory PrecheckResponse([void updates(PrecheckResponseBuilder b)]) =
      _$PrecheckResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PrecheckResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PrecheckResponse> get serializer =>
      _$PrecheckResponseSerializer();
}

class _$PrecheckResponseSerializer
    implements PrimitiveSerializer<PrecheckResponse> {
  @override
  final Iterable<Type> types = const [PrecheckResponse, _$PrecheckResponse];

  @override
  final String wireName = r'PrecheckResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PrecheckResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'skippable';
    yield serializers.serialize(
      object.skippable,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    PrecheckResponse object, {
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
    required PrecheckResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'skippable':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.skippable.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PrecheckResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PrecheckResponseBuilder();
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
