//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'reset_all_bindings_response.g.dart';

/// ResetAllBindingsResponse
///
/// Properties:
/// * [reset]
/// * [skipped]
@BuiltValue()
abstract class ResetAllBindingsResponse
    implements
        Built<ResetAllBindingsResponse, ResetAllBindingsResponseBuilder> {
  @BuiltValueField(wireName: r'reset')
  int get reset;

  @BuiltValueField(wireName: r'skipped')
  int get skipped;

  ResetAllBindingsResponse._();

  factory ResetAllBindingsResponse(
          [void updates(ResetAllBindingsResponseBuilder b)]) =
      _$ResetAllBindingsResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ResetAllBindingsResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ResetAllBindingsResponse> get serializer =>
      _$ResetAllBindingsResponseSerializer();
}

class _$ResetAllBindingsResponseSerializer
    implements PrimitiveSerializer<ResetAllBindingsResponse> {
  @override
  final Iterable<Type> types = const [
    ResetAllBindingsResponse,
    _$ResetAllBindingsResponse
  ];

  @override
  final String wireName = r'ResetAllBindingsResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ResetAllBindingsResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'reset';
    yield serializers.serialize(
      object.reset,
      specifiedType: const FullType(int),
    );
    yield r'skipped';
    yield serializers.serialize(
      object.skipped,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ResetAllBindingsResponse object, {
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
    required ResetAllBindingsResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'reset':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.reset = valueDes;
          break;
        case r'skipped':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.skipped = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ResetAllBindingsResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ResetAllBindingsResponseBuilder();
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
