//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'running_ahi_segment.g.dart';

/// OSCAR's running AHI over one mask-on segment.
///
/// Properties:
/// * [sessionId] - The session the segment belongs to
/// * [start] - Device wall-clock start of the segment, the time of values[0]
/// * [values] - One value per minute from start: the device-scored AHI events flagged in the segment in the 60 minutes up to that minute, as events per hour (OSCAR divides by the full hour, so the first hour reads low)
@BuiltValue()
abstract class RunningAhiSegment
    implements Built<RunningAhiSegment, RunningAhiSegmentBuilder> {
  /// The session the segment belongs to
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// Device wall-clock start of the segment, the time of values[0]
  @BuiltValueField(wireName: r'start')
  DateTime get start;

  /// One value per minute from start: the device-scored AHI events flagged in the segment in the 60 minutes up to that minute, as events per hour (OSCAR divides by the full hour, so the first hour reads low)
  @BuiltValueField(wireName: r'values')
  BuiltList<int> get values;

  RunningAhiSegment._();

  factory RunningAhiSegment([void updates(RunningAhiSegmentBuilder b)]) =
      _$RunningAhiSegment;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RunningAhiSegmentBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RunningAhiSegment> get serializer =>
      _$RunningAhiSegmentSerializer();
}

class _$RunningAhiSegmentSerializer
    implements PrimitiveSerializer<RunningAhiSegment> {
  @override
  final Iterable<Type> types = const [RunningAhiSegment, _$RunningAhiSegment];

  @override
  final String wireName = r'RunningAhiSegment';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RunningAhiSegment object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
    yield r'start';
    yield serializers.serialize(
      object.start,
      specifiedType: const FullType(DateTime),
    );
    yield r'values';
    yield serializers.serialize(
      object.values,
      specifiedType: const FullType(BuiltList, [FullType(int)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RunningAhiSegment object, {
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
    required RunningAhiSegmentBuilder result,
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
        case r'start':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.start = valueDes;
          break;
        case r'values':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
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
  RunningAhiSegment deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RunningAhiSegmentBuilder();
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
