//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mask_on_span.g.dart';

/// One continuous stretch of mask-on time, on the device's wall clock.
///
/// Properties:
/// * [durationSeconds] - Span length in seconds
/// * [end] - Device wall-clock end of the span
/// * [sessionId]
/// * [start] - Device wall-clock start of the span
@BuiltValue()
abstract class MaskOnSpan implements Built<MaskOnSpan, MaskOnSpanBuilder> {
  /// Span length in seconds
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  /// Device wall-clock end of the span
  @BuiltValueField(wireName: r'end')
  DateTime get end;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// Device wall-clock start of the span
  @BuiltValueField(wireName: r'start')
  DateTime get start;

  MaskOnSpan._();

  factory MaskOnSpan([void updates(MaskOnSpanBuilder b)]) = _$MaskOnSpan;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(MaskOnSpanBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<MaskOnSpan> get serializer => _$MaskOnSpanSerializer();
}

class _$MaskOnSpanSerializer implements PrimitiveSerializer<MaskOnSpan> {
  @override
  final Iterable<Type> types = const [MaskOnSpan, _$MaskOnSpan];

  @override
  final String wireName = r'MaskOnSpan';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    MaskOnSpan object, {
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
    MaskOnSpan object, {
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
    required MaskOnSpanBuilder result,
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
  MaskOnSpan deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = MaskOnSpanBuilder();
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
