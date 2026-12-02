//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'large_leak_span.g.dart';

/// One stretch of leak at or above the 24 L/min redline (OSCAR's Large Leak).
///
/// Properties:
/// * [durationSeconds] - Span length in seconds (end minus start)
/// * [end] - Device wall-clock time of the first sample below the redline (a sentinel or missing sample counts as below), or one sample period after the last sample when the recording ends or pauses first
/// * [offsetSeconds] - Seconds from the session's start to the span's start
/// * [sessionId]
/// * [start] - Device wall-clock time of the first sample at or above the redline
@BuiltValue()
abstract class LargeLeakSpan
    implements Built<LargeLeakSpan, LargeLeakSpanBuilder> {
  /// Span length in seconds (end minus start)
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  /// Device wall-clock time of the first sample below the redline (a sentinel or missing sample counts as below), or one sample period after the last sample when the recording ends or pauses first
  @BuiltValueField(wireName: r'end')
  DateTime get end;

  /// Seconds from the session's start to the span's start
  @BuiltValueField(wireName: r'offset_seconds')
  num get offsetSeconds;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// Device wall-clock time of the first sample at or above the redline
  @BuiltValueField(wireName: r'start')
  DateTime get start;

  LargeLeakSpan._();

  factory LargeLeakSpan([void updates(LargeLeakSpanBuilder b)]) =
      _$LargeLeakSpan;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(LargeLeakSpanBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<LargeLeakSpan> get serializer =>
      _$LargeLeakSpanSerializer();
}

class _$LargeLeakSpanSerializer implements PrimitiveSerializer<LargeLeakSpan> {
  @override
  final Iterable<Type> types = const [LargeLeakSpan, _$LargeLeakSpan];

  @override
  final String wireName = r'LargeLeakSpan';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    LargeLeakSpan object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'duration_seconds';
    yield serializers.serialize(
      object.durationSeconds,
      specifiedType: const FullType(num),
    );
    yield r'end';
    yield serializers.serialize(
      object.end,
      specifiedType: const FullType(DateTime),
    );
    yield r'offset_seconds';
    yield serializers.serialize(
      object.offsetSeconds,
      specifiedType: const FullType(num),
    );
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
  }

  @override
  Object serialize(
    Serializers serializers,
    LargeLeakSpan object, {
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
    required LargeLeakSpanBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'duration_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationSeconds = valueDes;
          break;
        case r'end':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.end = valueDes;
          break;
        case r'offset_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.offsetSeconds = valueDes;
          break;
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
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  LargeLeakSpan deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = LargeLeakSpanBuilder();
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
