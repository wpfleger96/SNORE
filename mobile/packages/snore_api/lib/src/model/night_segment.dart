//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_segment.g.dart';

/// NightSegment
///
/// Properties:
/// * [sessionId]
/// * [timestamps] - Seconds from night_start, ascending
/// * [values] - Samples; null marks a recording gap inside the session
@BuiltValue()
abstract class NightSegment
    implements Built<NightSegment, NightSegmentBuilder> {
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// Seconds from night_start, ascending
  @BuiltValueField(wireName: r'timestamps')
  BuiltList<num> get timestamps;

  /// Samples; null marks a recording gap inside the session
  @BuiltValueField(wireName: r'values')
  BuiltList<num?> get values;

  NightSegment._();

  factory NightSegment([void updates(NightSegmentBuilder b)]) = _$NightSegment;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightSegmentBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightSegment> get serializer => _$NightSegmentSerializer();
}

class _$NightSegmentSerializer implements PrimitiveSerializer<NightSegment> {
  @override
  final Iterable<Type> types = const [NightSegment, _$NightSegment];

  @override
  final String wireName = r'NightSegment';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightSegment object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
    yield r'timestamps';
    yield serializers.serialize(
      object.timestamps,
      specifiedType: const FullType(BuiltList, [FullType(num)]),
    );
    yield r'values';
    yield serializers.serialize(
      object.values,
      specifiedType: const FullType(BuiltList, [FullType.nullable(num)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightSegment object, {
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
    required NightSegmentBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        case r'timestamps':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(num)]),
          ) as BuiltList<num>;
          result.timestamps.replace(valueDes);
          break;
        case r'values':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType.nullable(num)]),
          ) as BuiltList<num?>;
          result.values.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightSegment deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightSegmentBuilder();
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
