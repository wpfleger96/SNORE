//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rera_event.g.dart';

/// Detected RERA (Respiratory Effort-Related Arousal) event.  Detected from flow patterns (FLOW event algorithm) without EEG. Represents sequences of flow-limited breaths ending with a recovery breath.  Attributes:     start_time: Event start timestamp (seconds)     end_time: Event end timestamp (seconds)     duration: Event duration (seconds)     obstructed_breath_count: Number of breaths showing flow limitation     recovery_amplitude_increase_pct: Recovery breath amplitude increase (% vs baseline)     confidence: Detection confidence (0-1, lower without EEG)     baseline_flow: Baseline flow before event (L/min)
///
/// Properties:
/// * [baselineFlow] - [EXPERIMENTAL] Baseline flow before event (L/min)
/// * [confidence] - [EXPERIMENTAL] Detection confidence (0-1, lower without EEG)
/// * [duration] - [EXPERIMENTAL] Event duration (seconds)
/// * [endTime] - Event end timestamp (seconds)
/// * [obstructedBreathCount] - [EXPERIMENTAL] Breaths showing flow limitation
/// * [recoveryAmplitudeIncreasePct] - [EXPERIMENTAL] Recovery breath amplitude increase (%)
/// * [startTime] - Event start timestamp (seconds)
@BuiltValue()
abstract class RERAEvent implements Built<RERAEvent, RERAEventBuilder> {
  /// [EXPERIMENTAL] Baseline flow before event (L/min)
  @BuiltValueField(wireName: r'baseline_flow')
  num get baselineFlow;

  /// [EXPERIMENTAL] Detection confidence (0-1, lower without EEG)
  @BuiltValueField(wireName: r'confidence')
  num get confidence;

  /// [EXPERIMENTAL] Event duration (seconds)
  @BuiltValueField(wireName: r'duration')
  num get duration;

  /// Event end timestamp (seconds)
  @BuiltValueField(wireName: r'end_time')
  num get endTime;

  /// [EXPERIMENTAL] Breaths showing flow limitation
  @BuiltValueField(wireName: r'obstructed_breath_count')
  int get obstructedBreathCount;

  /// [EXPERIMENTAL] Recovery breath amplitude increase (%)
  @BuiltValueField(wireName: r'recovery_amplitude_increase_pct')
  num get recoveryAmplitudeIncreasePct;

  /// Event start timestamp (seconds)
  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  RERAEvent._();

  factory RERAEvent([void updates(RERAEventBuilder b)]) = _$RERAEvent;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RERAEventBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RERAEvent> get serializer => _$RERAEventSerializer();
}

class _$RERAEventSerializer implements PrimitiveSerializer<RERAEvent> {
  @override
  final Iterable<Type> types = const [RERAEvent, _$RERAEvent];

  @override
  final String wireName = r'RERAEvent';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RERAEvent object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'baseline_flow';
    yield serializers.serialize(
      object.baselineFlow,
      specifiedType: const FullType(num),
    );
    yield r'confidence';
    yield serializers.serialize(
      object.confidence,
      specifiedType: const FullType(num),
    );
    yield r'duration';
    yield serializers.serialize(
      object.duration,
      specifiedType: const FullType(num),
    );
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(num),
    );
    yield r'obstructed_breath_count';
    yield serializers.serialize(
      object.obstructedBreathCount,
      specifiedType: const FullType(int),
    );
    yield r'recovery_amplitude_increase_pct';
    yield serializers.serialize(
      object.recoveryAmplitudeIncreasePct,
      specifiedType: const FullType(num),
    );
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RERAEvent object, {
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
    required RERAEventBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'baseline_flow':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.baselineFlow = valueDes;
          break;
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.confidence = valueDes;
          break;
        case r'duration':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.duration = valueDes;
          break;
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.endTime = valueDes;
          break;
        case r'obstructed_breath_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.obstructedBreathCount = valueDes;
          break;
        case r'recovery_amplitude_increase_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.recoveryAmplitudeIncreasePct = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.startTime = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RERAEvent deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RERAEventBuilder();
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
