//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'record_extremes.g.dart';

/// Top-N best and worst ``[date, value]`` days for one metric.
///
/// Properties:
/// * [best] - Best days, best first
/// * [worst] - Worst days, worst first
@BuiltValue()
abstract class RecordExtremes
    implements Built<RecordExtremes, RecordExtremesBuilder> {
  /// Best days, best first
  @BuiltValueField(wireName: r'best')
  BuiltList<BuiltList<JsonObject?>> get best;

  /// Worst days, worst first
  @BuiltValueField(wireName: r'worst')
  BuiltList<BuiltList<JsonObject?>> get worst;

  RecordExtremes._();

  factory RecordExtremes([void updates(RecordExtremesBuilder b)]) =
      _$RecordExtremes;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RecordExtremesBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RecordExtremes> get serializer =>
      _$RecordExtremesSerializer();
}

class _$RecordExtremesSerializer
    implements PrimitiveSerializer<RecordExtremes> {
  @override
  final Iterable<Type> types = const [RecordExtremes, _$RecordExtremes];

  @override
  final String wireName = r'RecordExtremes';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RecordExtremes object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'best';
    yield serializers.serialize(
      object.best,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'worst';
    yield serializers.serialize(
      object.worst,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RecordExtremes object, {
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
    required RecordExtremesBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'best':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.best.replace(valueDes);
          break;
        case r'worst':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.worst.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RecordExtremes deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RecordExtremesBuilder();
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
